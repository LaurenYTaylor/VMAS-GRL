from vmas import scenarios
from vmas.examples.use_vmas_env import use_vmas_env
from vmas.simulator.utils import save_video
import argparse
from contextlib import redirect_stdout
import io
import importlib
import inspect
from pathlib import Path
import re

import matplotlib.pyplot as plt
import seaborn as sns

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


def _build_test_heuristic_call(test_method, scenario, num_envs):
    env_kwargs = ENV_KWARGS.get(scenario, {})
    signature = inspect.signature(test_method)
    args = []
    kwargs = {}
    missing_required = []

    alias_by_param = {
        "n_steps": "max_steps",
        "agent_lidar": "use_agent_lidar",
    }

    for param_name, parameter in signature.parameters.items():
        if param_name == "self":
            continue

        if param_name == "n_envs":
            value = num_envs
            has_value = True
        else:
            source_key = alias_by_param.get(param_name, param_name)
            has_value = source_key in env_kwargs
            value = env_kwargs.get(source_key)

        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            if has_value:
                args.append(value)
            elif parameter.default is inspect.Parameter.empty:
                missing_required.append(param_name)
            continue

        if parameter.kind == inspect.Parameter.KEYWORD_ONLY:
            if has_value:
                kwargs[param_name] = value
            elif parameter.default is inspect.Parameter.empty:
                missing_required.append(param_name)

    if missing_required:
        raise ValueError(
            f"Missing required args for scenario '{scenario}': {missing_required}"
        )

    return args, kwargs


def _extract_total_reward(output):
    reward_match = re.search(
        r"Total reward:\s*(?:tensor\()?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        output,
    )
    if reward_match is None:
        return None
    return float(reward_match.group(1))


class _HeuristicVideoRecorder:
    def __init__(self, test_module, scenario, video_dir):
        self.test_module = test_module
        self.scenario = scenario
        self.video_dir = Path(video_dir)
        self.frames = []
        self.env = None
        self.recording_active = True
        self._original_make_env = None

    @staticmethod
    def _has_done_signal(dones):
        if isinstance(dones, bool):
            return dones
        if hasattr(dones, "any"):
            any_result = dones.any()
            if hasattr(any_result, "item"):
                return bool(any_result.item())
            return bool(any_result)
        return bool(dones)

    def __enter__(self):
        self._original_make_env = getattr(self.test_module, "make_env", None)
        if self._original_make_env is None:
            return self

        def _wrapped_make_env(*args, **kwargs):
            env = self._original_make_env(*args, **kwargs)
            self.env = env
            original_step = env.step

            def _step_with_recording(*step_args, **step_kwargs):
                result = original_step(*step_args, **step_kwargs)
                if self.recording_active:
                    frame = env.render(
                        mode="rgb_array",
                        agent_index_focus=None,
                        visualize_when_rgb=False,
                    )
                    self.frames.append(frame)
                if len(result) > 2 and self._has_done_signal(result[2]):
                    self.recording_active = False
                return result

            env.step = _step_with_recording
            return env

        setattr(self.test_module, "make_env", _wrapped_make_env)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._original_make_env is not None:
            setattr(self.test_module, "make_env", self._original_make_env)

        if self.frames and self.env is not None:
            self.video_dir.mkdir(parents=True, exist_ok=True)
            video_name = str(self.video_dir / f"{self.scenario}_heuristic")
            fps = max(1, int(round(1 / self.env.scenario.world.dt)))
            save_video(video_name, self.frames, fps=fps)

def run_heuristic(scenario, test_module, class_name, num_envs, video_dir):
    try:
        test_class = test_module.__dict__.get(f"Test{class_name}", None)()
    except TypeError:
        print(f"Test class {class_name} for scenario '{scenario}' not found.")
        return None
    heuristic_args, heuristic_kwargs = _build_test_heuristic_call(
        test_class.test_heuristic, scenario, num_envs
    )
    test_method = (
        test_class.test_heuristic_share_reward
        if scenario == "dispersion"
        else test_class.test_heuristic
    )
    captured_output = io.StringIO()
    with _HeuristicVideoRecorder(test_module, scenario, video_dir):
        with redirect_stdout(captured_output):
            result = test_method(*heuristic_args, **heuristic_kwargs)
    output = captured_output.getvalue()
    if output:
        print(output, end="")
    if isinstance(result, (float, int)):
        return float(result)
    return _extract_total_reward(output)


def run_random_agent_scenarios(
    selected_scenarios,
    video_dir,
    num_envs=300,
    continuous_actions=True,
    device="cpu",
    dict_spaces=False,
):
    random_rewards = {}
    for scenario in selected_scenarios:

        env_kwargs = dict(ENV_KWARGS[scenario])
        n_steps = env_kwargs.get("max_steps", 200)

        print(f"Running random-agent rollout for scenario '{scenario}'...")
        random_rewards[scenario] = use_vmas_env(
            render=True,
            save_render=True,
            visualize_render=False,
            random_action=True,
            device=device,
            scenario_name=scenario,
            continuous_actions=continuous_actions,
            num_envs=num_envs,
            n_steps=n_steps,
            dict_spaces=dict_spaces,
            return_total_reward=True,
            verbose=False,
            video_name=f"{scenario}_random",
            video_dir=video_dir,
            **env_kwargs,
        )
        print(f"Total reward: {random_rewards[scenario]}")
    return random_rewards

def run_heuristic_scenarios(selected_scenarios, num_envs, video_dir):
    heuristic_rewards = {}
    for scenario in selected_scenarios:
        class_name = scenario.capitalize().replace("_", "")
        if class_name == "Giveway":
            class_name = "GiveWay"
        elif class_name == "Reversetransport":
            class_name = "ReverseTransport"
        try:
            test_module = importlib.import_module(f"test_{scenario}")
        except ModuleNotFoundError:
            print(f"Test module for scenario '{scenario}' not found.")
            continue
        print(f"Running heuristic test for scenario '{scenario}'...")
        heuristic_rewards[scenario] = run_heuristic(
            scenario, test_module, class_name, num_envs, video_dir
        )
    return heuristic_rewards


def plot_total_reward_comparisons(heuristic_rewards, random_rewards, output_dir):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    scenarios_to_plot = sorted(set(heuristic_rewards) | set(random_rewards))

    for scenario in scenarios_to_plot:
        series = []
        if heuristic_rewards.get(scenario) is not None:
            series.append(("heuristic", heuristic_rewards[scenario]))
        if random_rewards.get(scenario) is not None:
            series.append(("random", random_rewards[scenario]))
        if not series:
            continue

        fig, ax = plt.subplots(figsize=(8, 4.5))
        x_values = [0, 1]
        palette = sns.color_palette("deep", n_colors=max(len(series), 1))

        for idx, (label, reward) in enumerate(series):
            sns.lineplot(
                x=x_values,
                y=[reward, reward],
                ax=ax,
                label=label,
                color=palette[idx],
                linewidth=2.5,
            )
            ax.text(
                x_values[-1],
                reward,
                f" {label}: {reward:.3f}",
                va="center",
                ha="left",
                color=palette[idx],
            )

        ax.set_xlim(x_values[0], x_values[-1])
        ax.set_xticks([])
        ax.set_xlabel("")
        ax.set_ylabel("Total reward")
        ax.set_title(f"{scenario} total reward comparison")
        ax.legend(title="Agent type")
        fig.tight_layout()
        fig.savefig(output_path / f"{scenario}_total_reward.png", dpi=200)
        plt.close(fig)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["heuristic", "random", "both"],
        default="heuristic",
        help="Which scenario runner to execute.",
    )
    parser.add_argument(
        "--scenario",
        default="all",
        help="Scenario name to run, or 'all' to run all configured scenarios.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=300,
        help="Number of vectorized environments for random-agent rollouts.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device for random-agent rollouts.",
    )
    parser.add_argument(
        "--discrete-actions",
        action="store_true",
        help="Use discrete actions for random-agent rollouts.",
    )
    parser.add_argument(
        "--dict-actions",
        action="store_true",
        help="Use dictionary spaces instead of list spaces for random-agent rollouts.",
    )
    parser.add_argument(
        "--plot-dir",
        default="tests/test_scenarios/plots",
        help="Directory where per-scenario total reward plots are saved.",
    )
    parser.add_argument(
        "--video-dir",
        default="tests/test_scenarios/videos",
        help="Directory where rollout videos are saved.",
    )
    return parser.parse_args()


def _resolve_selected_scenarios(scenario_arg):
    configured_scenarios = [scenario for scenario in scenarios if scenario in ENV_KWARGS]
    if scenario_arg == "all":
        return configured_scenarios

    if scenario_arg not in scenarios:
        raise ValueError(
            f"Unknown scenario '{scenario_arg}'. Valid options are: all, {', '.join(configured_scenarios)}"
        )
    if scenario_arg not in ENV_KWARGS:
        raise ValueError(
            f"Scenario '{scenario_arg}' is not configured in ENV_KWARGS."
        )
    return [scenario_arg]
        
if __name__=="__main__":
    args = _parse_args()
    selected_scenarios = _resolve_selected_scenarios(args.scenario)
    heuristic_rewards = {}
    random_rewards = {}

    if args.mode in ("random", "both"):
        random_rewards = run_random_agent_scenarios(
            selected_scenarios=selected_scenarios,
            video_dir=args.video_dir,
            num_envs=args.num_envs,
            continuous_actions=not args.discrete_actions,
            device=args.device,
            dict_spaces=args.dict_actions,
        )
        
    if args.mode in ("heuristic", "both"):
        heuristic_rewards = run_heuristic_scenarios(
            selected_scenarios, num_envs=args.num_envs, video_dir=args.video_dir
        )

    if heuristic_rewards or random_rewards:
        plot_total_reward_comparisons(
            heuristic_rewards=heuristic_rewards,
            random_rewards=random_rewards,
            output_dir=args.plot_dir,
        )
       
        