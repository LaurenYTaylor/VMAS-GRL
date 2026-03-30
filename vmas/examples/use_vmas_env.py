#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
import random
import time
from pathlib import Path

import torch

from vmas import make_env
from vmas.simulator.core import Agent
from vmas.simulator.utils import save_video


def _get_deterministic_action(agent: Agent, continuous: bool, env):
    if continuous:
        action = -agent.action.u_range_tensor.expand(env.batch_dim, agent.action_size)
    else:
        action = (
            torch.tensor([1], device=env.device, dtype=torch.long)
            .unsqueeze(-1)
            .expand(env.batch_dim, 1)
        )
    return action.clone()


def use_vmas_env(
    render: bool = False,
    save_render: bool = False,
    num_envs: int = 32,
    n_steps: int = 100,
    random_action: bool = False,
    device: str = "cpu",
    scenario_name: str = "waterfall",
    continuous_actions: bool = True,
    visualize_render: bool = True,
    dict_spaces: bool = True,
    return_total_reward: bool = False,
    verbose: bool = True,
    video_name: str = None,
    video_dir: str = None,
    **kwargs,
):
    """Example function to use a vmas environment

    Args:
        continuous_actions (bool): Whether the agents have continuous or discrete actions
        scenario_name (str): Name of scenario
        device (str): Torch device to use
        render (bool): Whether to render the scenario
        save_render (bool):  Whether to save render of the scenario
        num_envs (int): Number of vectorized environments
        n_steps (int): Number of steps before returning done
        random_action (bool): Use random actions or have all agents perform the down action
        visualize_render (bool, optional): Whether to visualize the render. Defaults to ``True``.
        dict_spaces (bool, optional): Weather to return obs, rewards, and infos as dictionaries with agent names.
            By default, they are lists of len # of agents
        return_total_reward (bool, optional): Whether to return the cumulative mean global reward.
        verbose (bool, optional): Whether to print per-step and timing information.
        video_name (str, optional): Output video base name when saving renders.
        video_dir (str, optional): Output directory for saved videos.
        kwargs (dict, optional): Keyword arguments to pass to the scenario

    Returns:

    """
    assert not (save_render and not render), "To save the video you have to render it"

    env = make_env(
        scenario=scenario_name,
        num_envs=num_envs,
        device=device,
        continuous_actions=continuous_actions,
        dict_spaces=dict_spaces,
        wrapper=None,
        seed=None,
        # Environment specific variables
        **kwargs,
    )
    env.seed(0)
    print(kwargs)
    frame_list = []  # For creating a gif
    init_time = time.time()
    step = 0
    all_done = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
    global_reward = torch.zeros(num_envs, device=env.device)
    total_reward = 0.0

    for _ in range(n_steps):
        step += 1
        if verbose:
            print(f"Step {step}")

        # VMAS actions can be either a list of tensors (one per agent)
        # or a dict of tensors (one entry per agent with its name as key)
        # Both action inputs can be used independently of what type of space its chosen
        dict_actions = random.choice([True, False])

        actions = {} if dict_actions else []
        for agent in env.agents:
            if not random_action:
                action = _get_deterministic_action(agent, continuous_actions, env)
            else:
                action = env.get_random_action(agent)
            if dict_actions:
                actions.update({agent.name: action})
            else:
                actions.append(action)

        obs, rews, dones, info = env.step(actions)
        reward_values = list(rews.values()) if isinstance(rews, dict) else rews
        try:
            rewards = torch.stack(reward_values, dim=1)
            global_reward[~all_done] += rewards.mean(dim=1)[~all_done]
        except RuntimeError:
            rewards = torch.stack(reward_values, dim=1).squeeze(-1)
            global_reward[~all_done] += rewards.mean(dim=1)[~all_done]
        all_done |= dones

        if render:
            frame = env.render(
                mode="rgb_array",
                agent_index_focus=None,  # Can give the camera an agent index to focus on
                visualize_when_rgb=visualize_render,
            )
            if save_render:
                frame_list.append(frame)

    mean_global_reward = global_reward.mean(dim=0)
    total_reward += float(mean_global_reward.item())

    total_time = time.time() - init_time
    if verbose:
        print(
            f"It took: {total_time}s for {n_steps} steps of {num_envs} parallel environments on device {device} "
            f"for {scenario_name} scenario."
        )
        print(f"Total reward: {total_reward}")

    if render and save_render:
        output_name = video_name or scenario_name
        if video_dir is not None:
            output_path = Path(video_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            output_name = str(output_path / output_name)
        fps = max(1, int(round(1 / env.scenario.world.dt)))
        save_video(output_name, frame_list, fps=fps)

    if return_total_reward:
        return total_reward


if __name__ == "__main__":
    use_vmas_env(
        scenario_name="waterfall",
        render=True,
        save_render=False,
        random_action=False,
        continuous_actions=False,
        # Environment specific
        n_agents=4,
    )
