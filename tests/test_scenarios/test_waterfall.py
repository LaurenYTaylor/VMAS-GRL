#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import torch

from vmas import make_env


class TestWaterfall:
    def setUp(self, n_envs, n_agents, max_steps) -> None:
        self.continuous_actions = True
        self.setup_kwargs = {
            "n_envs": n_envs,
            "n_agents": n_agents,
            "max_steps": max_steps,
        }
        self.env = make_env(
            scenario="waterfall",
            num_envs=n_envs,
            device="cpu",
            continuous_actions=self.continuous_actions,
            # Environment specific variables
            n_agents=n_agents,
            max_steps=max_steps,
        )
        self.env.seed(0)

    def test_heuristic(self, n_agents=5, n_envs=4, max_steps=50):
        self.setUp(n_envs=n_envs, n_agents=n_agents, max_steps=max_steps)
        obs = self.env.reset()
        all_done = torch.zeros(n_envs, dtype=torch.bool)
        global_reward = torch.zeros(n_envs)
        total_reward = 0
        for _ in range(max_steps):
            actions = []
            for i in range(n_agents):
                obs_agent = obs[i]
                action_agent = torch.clamp(
                    obs_agent[:, -2:],
                    min=-self.env.agents[i].u_range,
                    max=self.env.agents[i].u_range,
                )
                actions.append(action_agent)
            obs, new_rews, dones, _ = self.env.step(actions)
            rewards = torch.stack(new_rews, dim=1)
            global_reward[~all_done] += rewards.mean(dim=1)[~all_done]
            all_done |= dones
        mean_global_reward = global_reward.mean(dim=0)
        total_reward += mean_global_reward
        print(f"Total reward: {total_reward}, kwargs: {self.setup_kwargs}")
