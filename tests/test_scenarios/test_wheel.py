#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import pytest

from vmas import make_env
from vmas.scenarios import wheel


class TestWheel:
    def setup_env(
        self,
        n_envs,
        n_agents,
        **kwargs,
    ) -> None:
        self.desired_velocity = kwargs.get("desired_velocity", 0.1)

        self.continuous_actions = True
        self.env = make_env(
            scenario="wheel",
            num_envs=n_envs,
            device="cpu",
            continuous_actions=self.continuous_actions,
            # Environment specific variables
            n_agents=n_agents,
            **kwargs,
        )
        self.env.seed(0)
        kwargs["desired_velocity"] = self.desired_velocity
        return {"n_envs": n_envs, "n_agents": n_agents, **kwargs}

    @pytest.mark.parametrize("n_agents", [2, 10])
    def test_heuristic(self, n_agents, max_steps=50, n_envs=4):
        line_length = 2
        all_kwargs = self.setup_env(
            n_agents=n_agents,
            line_length=line_length,
            n_envs=n_envs,
            max_steps=max_steps,
        )
        policy = wheel.HeuristicPolicy(self.continuous_actions)
        import torch
        obs = self.env.reset()
        all_done = torch.zeros(n_envs, dtype=torch.bool)
        global_reward = torch.zeros(n_envs)
        total_reward = 0
        for _ in range(max_steps):
            actions = []

            for i in range(n_agents):
                obs_agent = obs[i]

                action_agent = policy.compute_action(
                    obs_agent, self.env.agents[i].u_range
                )
                actions.append(action_agent)

            obs, new_rews, dones, _ = self.env.step(actions)
            rewards = torch.stack(new_rews, dim=1).squeeze(-1)
            global_reward[~all_done] += rewards.mean(dim=1)[~all_done]
            all_done |= dones
        mean_global_reward = global_reward.mean(dim=0)
        total_reward += mean_global_reward.item()
        print(f"Total reward: {total_reward}, kwargs: {all_kwargs}")
