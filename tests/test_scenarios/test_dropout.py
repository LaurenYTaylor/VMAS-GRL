#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import pytest
import torch

from vmas import make_env
from vmas.scenarios.dropout import DEFAULT_ENERGY_COEFF


class TestDropout:
    def setup_env(
        self,
        n_agents: int,
        num_envs: int,
        energy_coeff: float = DEFAULT_ENERGY_COEFF,
        max_steps: int = 50,
    ) -> None:
        self.n_agents = n_agents
        self.energy_coeff = energy_coeff

        self.continuous_actions = True
        self.n_envs = num_envs
        self.env = make_env(
            scenario="dropout",
            num_envs=num_envs,
            device="cpu",
            continuous_actions=self.continuous_actions,
            # Environment specific variables
            n_agents=self.n_agents,
            energy_coeff=self.energy_coeff,
            max_steps=max_steps,
        )
        self.env.seed(0)
        return {
            "n_agents": n_agents,
            "num_envs": num_envs,
            "energy_coeff": energy_coeff,
            "max_steps": max_steps,
        }

    # Test that one agent can always reach the goal no matter the conditions
    @pytest.mark.parametrize("n_agents", [1, 5])
    def test_heuristic(self, n_agents, n_envs=4, max_steps=50):
        all_kwargs = self.setup_env(
            n_agents=n_agents,
            num_envs=n_envs,
            max_steps=max_steps,
        )

        obs = self.env.reset()
        total_rew = torch.zeros(self.env.num_envs)

        current_min = float("inf")
        best_i = None
        for i in range(n_agents):
            obs_agent = obs[i]
            if torch.linalg.vector_norm(obs_agent[:, -3:-1], dim=1)[0] < current_min:
                current_min = torch.linalg.vector_norm(obs_agent[:, -3:-1], dim=1)[0]
                best_i = i
        all_done = torch.zeros(n_envs, dtype=torch.bool)
        global_reward = torch.zeros(n_envs)
        total_reward = 0
        done = False
        while not done:
            obs_agent = obs[best_i]
            action_agent = torch.clamp(
                obs_agent[:, -3:-1],
                min=-self.env.agents[best_i].u_range,
                max=self.env.agents[best_i].u_range,
            )

            actions = []
            other_agents_action = torch.zeros(self.env.num_envs, self.env.world.dim_p)
            for j in range(self.n_agents):
                if best_i != j:
                    actions.append(other_agents_action)
                else:
                    actions.append(action_agent)

            obs, new_rews, dones, _ = self.env.step(actions)
            rewards = torch.stack(new_rews, dim=1)
            global_reward[~all_done] += rewards.mean(dim=1)[~all_done]
            all_done |= dones
            for j in range(self.n_agents):
                assert torch.equal(new_rews[0], new_rews[j])
            total_rew += new_rews[0]
            assert (total_rew[dones] > 0).all()
            done = dones.any()
        mean_global_reward = global_reward.mean(dim=0)
        total_reward += mean_global_reward
        print(f"Total reward: {total_reward}, kwargs: {all_kwargs}")

    # Test that one agent can always reach the goal no matter the conditions
    @pytest.mark.parametrize("n_agents", [1, 5])
    def test_one_random_agent_can_do_it(self, n_agents, n_steps=50, n_envs=4):
        self.setup_env(n_agents=n_agents, num_envs=n_envs)
        for i in range(self.n_agents):
            obs = self.env.reset()
            total_rew = torch.zeros(self.env.num_envs)
            for _ in range(n_steps):
                obs_agent = obs[i]
                action_agent = torch.clamp(
                    obs_agent[:, -3:-1],
                    min=-self.env.agents[i].u_range,
                    max=self.env.agents[i].u_range,
                )

                actions = []
                other_agents_action = torch.zeros(
                    self.env.num_envs, self.env.world.dim_p
                )
                for j in range(self.n_agents):
                    if i != j:
                        actions.append(other_agents_action)
                    else:
                        actions.append(action_agent)

                obs, new_rews, dones, _ = self.env.step(actions)
                for j in range(self.n_agents):
                    assert torch.equal(new_rews[0], new_rews[j])
                total_rew += new_rews[0]
                assert (total_rew[dones] > 0).all()
                for env_index, done in enumerate(dones):
                    if done:
                        self.env.reset_at(env_index)

                total_rew[dones] = 0

    @pytest.mark.parametrize("n_agents", [5, 10])
    def test_all_agents_cannot_do_it(self, n_agents):
        # Test that all agents together cannot reach the goal no matter the conditions (to be sure we do 5+ agents)
        assert self.all_agents(DEFAULT_ENERGY_COEFF, n_agents) < 0
        # Test that all agents together can reach the goal with no energy penalty
        assert self.all_agents(0, n_agents) > 0

    def all_agents(self, energy_coeff: float, n_agents: int, n_steps=100, n_envs=4):
        rewards = []
        self.setup_env(n_agents=n_agents, energy_coeff=energy_coeff, num_envs=n_envs)
        obs = self.env.reset()
        total_rew = torch.zeros(self.env.num_envs)
        for _ in range(n_steps):
            actions = []
            for i in range(self.n_agents):
                obs_i = obs[i]
                action_i = torch.clamp(
                    obs_i[:, -3:-1],
                    min=-self.env.agents[i].u_range,
                    max=self.env.agents[i].u_range,
                )
                actions.append(action_i)

            obs, new_rews, dones, _ = self.env.step(actions)
            for j in range(self.n_agents):
                assert torch.equal(new_rews[0], new_rews[j])
            total_rew += new_rews[0]
            for env_index, done in enumerate(dones):
                if done:
                    self.env.reset_at(env_index)
            if dones.any():
                rewards.append(total_rew[dones].clone())
            total_rew[dones] = 0
        return sum([rew.mean().item() for rew in rewards]) / len(rewards)
