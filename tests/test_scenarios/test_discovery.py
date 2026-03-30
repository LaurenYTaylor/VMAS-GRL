#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import pytest

from vmas import make_env
from vmas.scenarios import discovery


class TestDiscovery:
    def setup_env(
        self,
        n_envs,
        **kwargs,
    ) -> None:
        self.env = make_env(
            scenario="discovery",
            num_envs=n_envs,
            device="cpu",
            # Environment specific variables
            **kwargs,
        )
        self.env.seed(0)
        return kwargs

    @pytest.mark.parametrize("n_agents", [1, 4])
    @pytest.mark.parametrize("agent_lidar", [True, False])
    def test_heuristic(self, n_agents, agent_lidar, max_steps=50, n_envs=4):
        all_kwargs = self.setup_env(
            n_agents=n_agents,
            n_envs=n_envs,
            use_agent_lidar=agent_lidar,
            max_steps=max_steps,
        )
        policy = discovery.HeuristicPolicy(True)
        import torch
        obs = self.env.reset()

        all_done = torch.zeros(n_envs, dtype=torch.bool)
        global_reward = torch.zeros(n_envs)
        total_reward=0
        for _ in range(max_steps):
            actions = []
            for i in range(n_agents):
                obs_agent = obs[i]

                action_agent = policy.compute_action(
                    obs_agent, self.env.agents[i].u_range
                )

                actions.append(action_agent)

            obs, new_rews, dones, _ = self.env.step(actions)
            rewards = torch.stack(new_rews, dim=1)
            global_reward[~all_done] += rewards.mean(dim=1)[~all_done]
            all_done |= dones
        mean_global_reward = global_reward.mean(dim=0)
        total_reward += mean_global_reward
        print(f"Total reward: {total_reward}, kwargs: {all_kwargs}")