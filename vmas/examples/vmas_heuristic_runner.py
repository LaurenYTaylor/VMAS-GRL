#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
import time
import importlib
from typing import Optional, Type

import torch

from vmas import make_env, scenarios as scenario_names
from vmas.simulator.heuristic_policy import BaseHeuristicPolicy, RandomPolicy
from vmas.simulator.utils import save_video

all_heuristic_policies = []


def get_heuristic_policy_class(
    scenario_name: str,
) -> Optional[Type[BaseHeuristicPolicy]]:
    scenarios_module = importlib.import_module("vmas.scenarios")
    scenario_module = scenarios_module.load(f"{scenario_name}.py")
    heuristic_cls = getattr(scenario_module, "HeuristicPolicy", None)
    if heuristic_cls is None:
        return None
    if not issubclass(heuristic_cls, BaseHeuristicPolicy):
        raise TypeError(
            f"{scenario_name}.HeuristicPolicy must inherit from BaseHeuristicPolicy"
        )
    return heuristic_cls

def run_heuristic(
    scenario_name: str,
    heuristic: Type[BaseHeuristicPolicy] = RandomPolicy,
    n_steps: int = 200,
    n_envs: int = 32,
    env_kwargs: dict = None,
    render: bool = False,
    save_render: bool = False,
    device: str = "cpu",
    continuous_actions: bool = True,
):
    assert not (save_render and not render), "To save the video you have to render it"
    if env_kwargs is None:
        env_kwargs = {}

    # Scenario specific variables
    policy = heuristic(continuous_action=continuous_actions)

    env = make_env(
        scenario=scenario_name,
        num_envs=n_envs,
        device=device,
        continuous_actions=continuous_actions,
        wrapper=None,
        # Environment specific variables
        **env_kwargs,
    )

    frame_list = []  # For creating a gif
    init_time = time.time()
    step = 0
    obs = env.reset()
    total_reward = 0
    for _ in range(n_steps):
        step += 1
        actions = [None] * len(obs)
        for i in range(len(obs)):
            actions[i] = policy.compute_action(obs[i], u_range=env.agents[i].u_range)
            #actions[i] = env.get_random_action(env.agents[i])
        obs, rews, dones, info = env.step(actions)
        rewards = torch.stack(rews, dim=1)
        global_reward = rewards.mean(dim=1)
        mean_global_reward = global_reward.mean(dim=0)
        total_reward += mean_global_reward
        if render:
            frame_list.append(
                env.render(
                    mode="rgb_array",
                    agent_index_focus=None,
                    visualize_when_rgb=True,
                )
            )

    total_time = time.time() - init_time
    if render and save_render:
        save_video(scenario_name, frame_list, 1 / env.scenario.world.dt)

    print(
        f"It took: {total_time}s for {n_steps} steps of {n_envs} parallel environments on device {device}\n"
        f"The average total reward was {total_reward}"
    )


if __name__ == "__main__":
    for scenario_name in scenario_names:
        heuristic_cls = get_heuristic_policy_class(scenario_name)
        if heuristic_cls is None:
            continue
        #if scenario_name != "balance":
        #    continue
            
        print(f"Running heuristic for scenario: {scenario_name} with heuristic: {heuristic_cls.__name__}")
        run_heuristic(
            scenario_name=scenario_name,
            heuristic=heuristic_cls,
            n_envs=300,
            n_steps=50,
            render=False,
            save_render=False,
            #env_kwargs={"n_agents": 3, "random_package_pos_on_line": False},
            continuous_actions=True,
        )
