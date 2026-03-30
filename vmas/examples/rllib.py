#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import os
import shutil
from typing import Dict, Optional

import numpy as np
import ray
import wandb
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.callbacks import DefaultCallbacks, make_multi_callbacks
from ray.rllib.env.base_env import BaseEnv
from ray.rllib.evaluation.rollout_worker import RolloutWorker
from ray.rllib.policy.policy import Policy
from ray.rllib.utils.typing import EpisodeType, PolicyID
from ray.tune import register_env

from vmas import make_env
from vmas.simulator.environment import Wrapper

ENV_KWARGS = {
    "balance": {"n_agents": 5, "random_package_pos_on_line": False, "max_steps": 200},
    "discovery": {"n_agents": 4, "use_agent_lidar": False, "max_steps": 200},
    "dispersion": {"n_agents": 10, "share_reward": True, "penalise_by_time": False, "max_steps": 200},
    "dropout": {"n_agents": 5, "energy_coeff": 0.02, "max_steps": 200},
    "flocking": {"n_agents": 5, "max_steps": 50, "shaping_factor": 500},
    "give_way": {"mirror_passage": False, "max_steps": 200},
    "navigation": {"n_agents": 2, "max_steps": 200, "clamp_actions": True, "pos_shaping_factor": 5},
    "passage": {"n_passages": 1, "shared_reward": True, "max_steps": 400, "shaping_factor": 400},
    "reverse_transport": {"n_agents": 5, "package_width": 0.6, "package_length": 0.6, "package_mass": 50, "max_steps": 200},
    "transport": {"n_agents": 6, "n_packages": 1, "package_width": 0.15, "package_length": 0.15, "package_mass": 50, "max_steps": 200},
    "waterfall": {"n_agents": 5, "max_steps": 200},
    "wheel": {"n_agents": 2, "line_length": 2, "desired_velocity": 0.1, "max_steps": 200},
}

# Common variables
continuous_actions = True
default_max_steps = 200
num_vectorized_envs = 300
num_workers = 5
vmas_device = "cuda"  # or cuda
env_name = "vmas_rllib_env"
training_iterations = 400
checkpoint_freq = 5
keep_checkpoints_num = 2


def env_creator(config: Dict):
    env = make_env(
        scenario=config["scenario_name"],
        num_envs=config["num_envs"],
        device=config["device"],
        continuous_actions=config["continuous_actions"],
        wrapper=Wrapper.RLLIB,
        max_steps=config["max_steps"],
        # Scenario specific variables
        **config["scenario_config"],
    )
    return env


if not ray.is_initialized():
    ray.init()
    print("Ray init!")
register_env(env_name, lambda config: env_creator(config))


class EvaluationCallbacks(DefaultCallbacks):
    def on_episode_step(
        self,
        *,
        worker: RolloutWorker,
        base_env: BaseEnv,
        episode: EpisodeType,
        **kwargs,
    ):
        info = episode.last_info_for()
        for a_key in info.keys():
            for b_key in info[a_key]:
                try:
                    episode.user_data[f"{a_key}/{b_key}"].append(info[a_key][b_key])
                except KeyError:
                    episode.user_data[f"{a_key}/{b_key}"] = [info[a_key][b_key]]

    def on_episode_end(
        self,
        *,
        worker: RolloutWorker,
        base_env: BaseEnv,
        policies: Dict[str, Policy],
        episode: EpisodeType,
        **kwargs,
    ):
        info = episode.last_info_for()
        for a_key in info.keys():
            for b_key in info[a_key]:
                metric = np.array(episode.user_data[f"{a_key}/{b_key}"])
                episode.custom_metrics[f"{a_key}/{b_key}"] = np.sum(metric).item()


class RenderingCallbacks(DefaultCallbacks):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frames = []

    def on_episode_step(
        self,
        *,
        worker: RolloutWorker,
        base_env: BaseEnv,
        policies: Optional[Dict[PolicyID, Policy]] = None,
        episode: EpisodeType,
        **kwargs,
    ) -> None:
        self.frames.append(base_env.vector_env.try_render_at(mode="rgb_array"))

    def on_episode_end(
        self,
        *,
        worker: RolloutWorker,
        base_env: BaseEnv,
        policies: Dict[PolicyID, Policy],
        episode: EpisodeType,
        **kwargs,
    ) -> None:
        vid = np.transpose(self.frames, (0, 3, 1, 2))
        episode.media["rendering"] = wandb.Video(
            vid, fps=1 / base_env.vector_env.env.world.dt, format="mp4"
        )
        self.frames = []


def train():
    RLLIB_NUM_GPUS = int(os.environ.get("RLLIB_NUM_GPUS", "0"))
    num_gpus = 0.001 if RLLIB_NUM_GPUS > 0 else 0  # Driver GPU
    num_gpus_per_worker = (
        (RLLIB_NUM_GPUS - num_gpus) / (num_workers + 1) if vmas_device == "cuda" else 0
    )

    for scenario_name, scenario_kwargs in ENV_KWARGS.items():
        scenario_config = {
            key: value
            for key, value in scenario_kwargs.items()
            if key != "max_steps"
        }
        max_steps = scenario_kwargs.get("max_steps", default_max_steps)
        env_config = {
            "device": vmas_device,
            "num_envs": num_vectorized_envs,
            "scenario_name": scenario_name,
            "continuous_actions": continuous_actions,
            "max_steps": max_steps,
            "scenario_config": scenario_config,
        }

        ppo_config = (
            PPOConfig()
            .framework("torch")
            .environment(env=env_name, env_config=env_config)
            .resources(num_gpus=num_gpus)
            .env_runners(
                num_gpus_per_env_runner=num_gpus_per_worker
            )
            .rollouts(
                num_rollout_workers=num_workers,
                num_envs_per_worker=num_vectorized_envs,
                rollout_fragment_length=125,
                batch_mode="truncate_episodes",
            )
            .training(
                kl_coeff=0.01,
                kl_target=0.01,
                lambda_=0.9,
                clip_param=0.2,
                vf_loss_coeff=1,
                vf_clip_param=float("inf"),
                entropy_coeff=0,
                train_batch_size=60000,
                sgd_minibatch_size=4096,
                num_sgd_iter=40,
                lr=5e-5,
                gamma=0.99,
                use_gae=True,
                use_critic=True,
            )
            .evaluation(
                evaluation_interval=5,
                evaluation_duration=1,
                evaluation_num_workers=1,
                evaluation_parallel_to_training=True,
                evaluation_config=PPOConfig.overrides(
                    num_envs_per_worker=1,
                    env_config={"num_envs": 1},
                    callbacks=make_multi_callbacks([RenderingCallbacks, EvaluationCallbacks]),
                ),
            )
            .callbacks(EvaluationCallbacks)
            .debugging(seed=0)
        )

        algo = ppo_config.build()
        checkpoint_dir = os.path.join("rllib_checkpoints", scenario_name)
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_paths = []

        wandb_run = wandb.init(project=scenario_name, reinit=True)
        try:
            for iteration in range(1, training_iterations + 1):
                result = algo.train()
                wandb.log(result, step=iteration)

                if iteration % checkpoint_freq == 0:
                    checkpoint_path = algo.save(checkpoint_dir)
                    checkpoint_paths.append(checkpoint_path)
                    if len(checkpoint_paths) > keep_checkpoints_num:
                        stale_checkpoint = checkpoint_paths.pop(0)
                        shutil.rmtree(stale_checkpoint, ignore_errors=True)

            final_checkpoint_path = algo.save(checkpoint_dir)
            checkpoint_paths.append(final_checkpoint_path)
            while len(checkpoint_paths) > keep_checkpoints_num:
                stale_checkpoint = checkpoint_paths.pop(0)
                shutil.rmtree(stale_checkpoint, ignore_errors=True)
        finally:
            algo.stop()
            wandb_run.finish()


if __name__ == "__main__":
    train()
