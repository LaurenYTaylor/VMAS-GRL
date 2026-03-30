#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
import pytest
import torch

from vmas import make_env
from vmas.scenarios.navigation import HeuristicPolicy


class TestNavigation:
    def setUp(
        self,
        n_envs,
        n_agents,
        clamp_actions,
        max_steps,
        pos_shaping_factor,
    ) -> None:
        self.continuous_actions = True
        self.setup_kwargs = {
            "n_envs": n_envs,
            "n_agents": n_agents,
            "clamp_actions": clamp_actions,
            "max_steps": max_steps,
            "pos_shaping_factor": pos_shaping_factor,
        }
        self.env = make_env(
            scenario="navigation",
            num_envs=n_envs,
            device="cpu",
            continuous_actions=self.continuous_actions,
            # Environment specific variables
            n_agents=n_agents,
            clamp_actions=clamp_actions,
            max_steps=max_steps,
            pos_shaping_factor=pos_shaping_factor,
        )
        self.env.seed(0)

    @pytest.mark.parametrize("n_agents", [1])
    def test_heuristic(
        self,
        n_agents,
        n_envs=5,
        clamp_actions=True,
        max_steps=50,
        pos_shaping_factor=5,
    ):
        self.setUp(
            n_envs=n_envs,
            n_agents=n_agents,
            clamp_actions=clamp_actions,
            max_steps=max_steps,
            pos_shaping_factor=pos_shaping_factor,
        )

        policy = HeuristicPolicy(
            continuous_action=self.continuous_actions, clf_epsilon=0.4, clf_slack=100.0
        )

        obs = self.env.reset()
        all_done = torch.zeros(n_envs, dtype=torch.bool)
        global_reward = torch.zeros(n_envs)
        total_reward = 0
        while not all_done.all():
            actions = []
            for i in range(n_agents):
                obs_agent = obs[i]
                action_agent = policy.compute_action(
                    obs_agent, self.env.agents[i].action.u_range_tensor
                )

                actions.append(action_agent)

            obs, new_rews, dones, _ = self.env.step(actions)
            rewards = torch.stack(new_rews, dim=1)
            global_reward[~all_done] += rewards.mean(dim=1)[~all_done]
            if dones.any():
                all_done |= dones

                for env_index, done in enumerate(dones):
                    if done:
                        self.env.reset_at(env_index)
        mean_global_reward = global_reward.mean(dim=0)
        total_reward += mean_global_reward.item()
        print(f"Total reward: {total_reward}, kwargs: {self.setup_kwargs}")