"""
TD3 (Twin Delayed DDPG) training script for the multi-agent racing environment.

Usage:
    python train_td3.py
    python train_td3.py --total-timesteps 500000 --num-agents 4
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, VecMonitor

from env import make_racing_env, DEFAULT_REWARD_CONFIG

UID = "706605995"
NAME = "HO SHU HAN"
AGENT_SUFFIX = "td3"


class RacingMetricsCallback(BaseCallback):
    """Logs additional racing-specific metrics to TensorBoard."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._episode_rewards = []
        self._episode_lengths = []
        self._route_completions = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._episode_rewards.append(info["episode"]["r"])
                self._episode_lengths.append(info["episode"]["l"])
            if "route_completion" in info:
                self._route_completions.append(info["route_completion"])

        if len(self._episode_rewards) >= 10:
            self.logger.record("racing/mean_reward", np.mean(self._episode_rewards))
            self.logger.record("racing/mean_length", np.mean(self._episode_lengths))
            if self._route_completions:
                self.logger.record(
                    "racing/mean_route_completion", np.mean(self._route_completions)
                )
            self._episode_rewards.clear()
            self._episode_lengths.clear()
            self._route_completions.clear()

        return True


def parse_args():
    parser = argparse.ArgumentParser(description="Train TD3 racing agent")
    parser.add_argument("--total-timesteps", type=int, default=500_000)
    parser.add_argument("--num-train-envs", type=int, default=8)
    parser.add_argument("--num-eval-envs", type=int, default=2)
    parser.add_argument("--num-agents", type=int, default=2)
    parser.add_argument(
        "--opponent-policy",
        type=str,
        default="aggressive",
        choices=["random", "aggressive", "still"],
    )
    parser.add_argument("--save-dir", type=str, default="checkpoints_td3")
    parser.add_argument("--log-dir", type=str, default="logs_td3")
    parser.add_argument("--save-freq", type=int, default=10_000)
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--buffer-size", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--policy-delay", type=int, default=2)
    parser.add_argument("--target-policy-noise", type=float, default=0.2)
    parser.add_argument("--target-no-clip", type=float, default=0.5)
    parser.add_argument("--train-freq", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=2, help="Gradient updates per step (2-4 improves sample efficiency)")
    parser.add_argument(
        "--net-arch",
        type=int,
        nargs="+",
        default=[512, 512],
        help="Hidden layer sizes for policy network, e.g. 256 256 or 512 512",
    )
    parser.add_argument(
        "--dummy-env",
        action="store_true",
        help="Use DummyVecEnv instead of SubprocVecEnv.",
    )
    # Ablation args (aligned with run_reward_ablation Round 8)
    parser.add_argument("--reward-config", type=str, default=None,
                        help="JSON overrides for reward config, e.g. '{\"speed_coef\": 0.04}'")
    parser.add_argument("--agent-output-dir", type=str, default=None,
                        help="Override agent output dir (for ablation)")
    parser.add_argument("--no-vec-normalize", action="store_true",
                        help="Disable VecNormalize (obs normalization)")
    parser.add_argument("--small-arch", action="store_true",
                        help="Use smaller net [256, 256] (for ablation)")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    print("=" * 60)
    print("Multi-Agent Racing - TD3 Training")
    print("=" * 60)
    print(f"  Total timesteps: {args.total_timesteps:,}")
    print(f"  Train envs: {args.num_train_envs}")
    print(f"  Agents per race: {args.num_agents}")
    print(f"  Opponent: {args.opponent_policy}")
    print(f"  LR: {args.lr}, Batch: {args.batch_size}, Buffer: {args.buffer_size:,}, Net: {args.net_arch}")
    print("=" * 60)

    print("Pre-initializing MetaDrive assets...")
    result = subprocess.run(
        [sys.executable, "-m", "metadrive.pull_asset"],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    if result.returncode != 0:
        print(f"Warning: MetaDrive asset pre-pull failed: {result.stderr or result.stdout}")
    else:
        print("MetaDrive assets ready.")

    VecEnvCls = DummyVecEnv if args.dummy_env else SubprocVecEnv

    extra_config = None
    if args.reward_config:
        overrides = json.loads(args.reward_config)
        extra_config = {"reward_config": {**DEFAULT_REWARD_CONFIG, **overrides}}

    train_envs = VecEnvCls(
        [
            make_racing_env(
                rank=i,
                num_agents=args.num_agents,
                opponent_policy=args.opponent_policy,
                extra_config=extra_config or DEFAULT_REWARD_CONFIG,
            )
            for i in range(args.num_train_envs)
        ]
    )

    eval_envs = VecEnvCls(
        [
            make_racing_env(
                rank=100 + i,
                num_agents=args.num_agents,
                opponent_policy=args.opponent_policy,
                extra_config=extra_config or DEFAULT_REWARD_CONFIG,
            )
            for i in range(args.num_eval_envs)
        ]
    )

    use_vec_normalize = not args.no_vec_normalize
    eval_envs = VecMonitor(eval_envs)
    if use_vec_normalize:
        train_envs = VecNormalize(train_envs, norm_obs=True, norm_reward=False)
        eval_envs = VecNormalize(eval_envs, norm_obs=True, norm_reward=False)

    net_arch = [256, 256] if args.small_arch else args.net_arch

    callbacks = [
        CheckpointCallback(
            save_freq=max(args.save_freq // args.num_train_envs, 1),
            save_path=args.save_dir,
            name_prefix="racing_td3",
        ),
        EvalCallback(
            eval_envs,
            best_model_save_path=os.path.join(args.save_dir, "best"),
            log_path=args.log_dir,
            eval_freq=max(args.eval_freq // args.num_train_envs, 1),
            n_eval_episodes=10,
            deterministic=True,
        ),
        RacingMetricsCallback(),
    ]

    model = TD3(
        "MlpPolicy",
        train_envs,
        verbose=1,
        seed=args.seed,
        tensorboard_log=args.log_dir,
        learning_rate=args.lr,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        gamma=args.gamma,
        tau=args.tau,
        policy_delay=args.policy_delay,
        target_policy_noise=args.target_policy_noise,
        target_noise_clip=args.target_no_clip,
        train_freq=(args.train_freq, "step"),
        gradient_steps=args.gradient_steps,
        policy_kwargs=dict(net_arch=net_arch),
    )

    print(f"\nPolicy architecture: {model.policy}")
    print(f"Observation space: {train_envs.observation_space}")
    print(f"Action space: {train_envs.action_space}")
    print()

    t0 = time.time()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callbacks,
        progress_bar=False,
    )
    elapsed = time.time() - t0

    final_path = os.path.join(args.save_dir, "racing_td3_final")
    model.save(final_path)
    print(f"\nTraining complete in {elapsed:.0f}s")
    print(f"Final model saved to {final_path}")

    output_dir = args.agent_output_dir or os.path.join("agents", f"agent_{UID}_{AGENT_SUFFIX}")
    print("\nConverting to submission format...")
    convert_to_submission(model, output_dir)
    print(f"Done! Agent saved to {output_dir}/")

    train_envs.close()
    eval_envs.close()


def convert_to_submission(model, output_dir):
    """Extract TD3 actor and save as standalone agent."""
    os.makedirs(output_dir, exist_ok=True)
    actor = model.policy.actor

    obs_dim = model.observation_space.shape[0]
    action_dim = model.action_space.shape[0]

    # TD3 actor: mu is Sequential of [Linear, ReLU, ..., Linear, Tanh]
    # Extract net_arch (hidden layer sizes) from mu - exclude last Linear (output)
    net_arch = []
    for i, layer in enumerate(actor.mu):
        if isinstance(layer, torch.nn.Linear) and i < len(actor.mu) - 2:
            net_arch.append(layer.out_features)
    if not net_arch:
        net_arch = [256, 256]

    state_dict = {
        k: v.clone() for k, v in actor.state_dict().items() if k.startswith("mu.")
    }

    checkpoint = {
        "algo": "td3",
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "net_arch": net_arch,
        "state_dict": state_dict,
    }
    torch.save(checkpoint, os.path.join(output_dir, "model.pt"))

    agent_code = '''"""TD3-trained racing agent."""

import os
import numpy as np
import torch
import torch.nn as nn


class PolicyNetwork(nn.Module):
    """TD3 actor: MLP with tanh output (deterministic)."""

    def __init__(self, obs_dim, action_dim, net_arch):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in net_arch:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))
        layers.append(nn.Tanh())
        self.mu = nn.Sequential(*layers)

    def forward(self, obs):
        return self.mu(obs)


class Policy:
    CREATOR_NAME = "__CREATOR_NAME__"
    CREATOR_UID = "__CREATOR_UID__"

    def __init__(self):
        model_path = os.path.join(os.path.dirname(__file__), "model.pt")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        self.obs_dim = checkpoint["obs_dim"]
        self.action_dim = checkpoint["action_dim"]
        net_arch = checkpoint["net_arch"]

        self.model = PolicyNetwork(self.obs_dim, self.action_dim, net_arch)
        self.model.load_state_dict(checkpoint["state_dict"], strict=False)
        self.model.eval()

    def reset(self):
        pass

    @torch.no_grad()
    def __call__(self, obs):
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
        action = self.model(obs_tensor).squeeze(0).numpy()
        return np.clip(action, -1.0, 1.0)
'''
    agent_code = agent_code.replace("__CREATOR_NAME__", NAME).replace(
        "__CREATOR_UID__", UID
    )
    with open(os.path.join(output_dir, "agent.py"), "w") as f:
        f.write(agent_code)


if __name__ == "__main__":
    main()
