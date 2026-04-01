"""
Full training script for the multi-agent racing environment.

Trains a PPO agent with:
- Curriculum learning (solo phase first, then scale up opponents)
- Periodic evaluation with detailed metrics
- Self-play support (optional)
- TensorBoard logging

Usage:
    python train.py
    python train.py --total-timesteps 2000000 --curriculum
    python train.py --total-timesteps 1000000 --curriculum --num-agents 6
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback, CheckpointCallback, EvalCallback,
)
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, VecMonitor

from env import RacingEnv, make_racing_env

UID = "706605995"  # Your UID for submission
NAME = "HO SHU HAN"  # Your agent's name

# Old reward config (pre-improvement) for ablation
OLD_REWARD_CONFIG = {
    "route_completion_coef": 20.0,
    "survival_bonus": 0.01,
    "speed_coef": 0.04,
    "speed_gate_by_completion": False,
    "arrival_bonus": 50.0,
    "early_bonus_max": 5.0,
    "crash_penalty": 8.0,
}

# Curriculum phases: (num_agents, opponent_policy)
# Keep num_agents constant to avoid observation shape changes (BrokenPipe/IndexError).
# Phase 0: still (easy), Phase 1: aggressive, Phase 2: mixed
DEFAULT_CURRICULUM = [
    (2, "still"),
    (2, "aggressive"),
    (2, "mixed"),
]


class CurriculumCallback(BaseCallback):
    """Switches env config at phase boundaries (solo -> still -> aggressive -> mixed).
    Uses _on_rollout_end to avoid BrokenPipeError from switching during env.step().
    """

    def __init__(self, curriculum, total_timesteps, num_train_envs, num_eval_envs,
                 eval_callback, extra_config=None, verbose=0):
        super().__init__(verbose)
        self.curriculum = curriculum
        self.total_timesteps = total_timesteps
        self.num_train_envs = num_train_envs
        self.num_eval_envs = num_eval_envs
        self.eval_callback = eval_callback
        self.extra_config = extra_config or {}
        self._phase_steps = total_timesteps // len(curriculum)
        self._current_phase = 0

    def _on_step(self) -> bool:
        return True  # Phase switching done in _on_rollout_end

    def _on_rollout_end(self) -> None:
        """Switch phases between rollouts to avoid BrokenPipeError."""
        if self._current_phase >= len(self.curriculum) - 1:
            return
        next_phase_step = (self._current_phase + 1) * self._phase_steps
        if self.num_timesteps < next_phase_step:
            return
        self._current_phase += 1
        num_agents, opponent = self.curriculum[self._current_phase]
        if self.verbose >= 1:
            print(f"\nCurriculum: switching to phase {self._current_phase + 1}/{len(self.curriculum)} "
                  f"({num_agents} agents, {opponent})\n")
        # Recreate envs (safe here: between rollouts)
        self.training_env.close()
        new_train = SubprocVecEnv([
            make_racing_env(rank=i, num_agents=num_agents, opponent_policy=opponent,
                           extra_config=self.extra_config)
            for i in range(self.num_train_envs)
        ])
        new_eval = SubprocVecEnv([
            make_racing_env(rank=100 + i, num_agents=num_agents, opponent_policy=opponent,
                           extra_config=self.extra_config)
            for i in range(self.num_eval_envs)
        ])
        new_eval = VecMonitor(new_eval)
        # Sync VecNormalize if present
        vec_norm = self.model.get_vec_normalize_env()
        if vec_norm is not None:
            from stable_baselines3.common.vec_env import VecNormalize
            new_train = VecNormalize(new_train, norm_obs=True, norm_reward=False)
            new_eval = VecNormalize(new_eval, norm_obs=True, norm_reward=False)
            new_train.obs_rms = vec_norm.obs_rms
            new_eval.obs_rms = vec_norm.obs_rms
        self.model.set_env(new_train)
        self.eval_callback.eval_env = new_eval
        # Reset new env and set _last_obs so next collect_rollouts works.
        # SubprocVecEnv can return (obs_dim,) instead of (n_envs, obs_dim) after phase switch;
        # fix by stacking if needed.
        # Handle both SB3 VecEnv API (obs only) and gymnasium (obs, info) return signatures.
        result = new_train.reset()
        obs = result[0] if isinstance(result, (tuple, list)) else result
        n_envs = new_train.num_envs
        if obs.ndim == 1:
            if n_envs == 1:
                obs = np.expand_dims(obs, axis=0)
            else:
                # Workaround: SubprocVecEnv bug returns single obs; replicate for batch
                obs = np.tile(obs[np.newaxis, :], (n_envs, 1))
        self.model._last_obs = obs
        self.model._last_episode_starts = np.ones((n_envs,), dtype=bool)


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
                self.logger.record("racing/mean_route_completion", np.mean(self._route_completions))
            self._episode_rewards.clear()
            self._episode_lengths.clear()
            self._route_completions.clear()

        return True


def parse_args():
    parser = argparse.ArgumentParser(description="Train a racing agent (full example)")
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--num-train-envs", type=int, default=8)
    parser.add_argument("--num-eval-envs", type=int, default=2)
    parser.add_argument("--num-agents", type=int, default=2)
    parser.add_argument("--opponent-policy", type=str, default="aggressive",
                        choices=["random", "aggressive", "still", "mixed"])
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--save-freq", type=int, default=10_000)
    parser.add_argument("--eval-freq", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=None,
                        help="PPO rollout steps per env. Default: 512 (small-arch) or 1024 (full)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--curriculum", action="store_true",
                        help="Use curriculum: solo -> still -> aggressive -> mixed")
    parser.add_argument("--no-vec-normalize", action="store_true",
                        help="Disable VecNormalize (obs normalization)")
    parser.add_argument("--map", type=str, default="circuit",
                        choices=["circuit", "hairpin", "random"],
                        help="Map for training: circuit, hairpin, or random (sample per worker)")
    parser.add_argument("--horizon", type=int, default=None,
                        help="Max steps per episode (default 3000). For ablation.")
    parser.add_argument("--agent-output-dir", type=str, default=None,
                        help="Override agent output dir (for ablation)")
    parser.add_argument("--use-old-reward", action="store_true",
                        help="Use pre-improvement reward config (for ablation)")
    parser.add_argument("--reward-config", type=str, default=None,
                        help="JSON overrides for reward config, e.g. '{\"crash_penalty\": 40}'")
    parser.add_argument("--small-arch", action="store_true",
                        help="Use smaller net and old hyperparams (for ablation)")
    parser.add_argument("--load-checkpoint", type=str, default=None,
                        help="Path to SB3 checkpoint to load and continue training (fine-tuning)")
    parser.add_argument("--finetune-lr", type=float, default=None,
                        help="Override learning rate for fine-tuning (e.g. 1e-4 or 3e-5)")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # Curriculum: phase 0 is solo (1 agent), then scale up
    curriculum = DEFAULT_CURRICULUM if args.curriculum else None
    num_agents = curriculum[0][0] if curriculum else args.num_agents
    opponent_policy = curriculum[0][1] if curriculum else args.opponent_policy

    print("=" * 60)
    print("Multi-Agent Racing - Full Training Example")
    print("=" * 60)
    print(f"  Total timesteps: {args.total_timesteps:,}")
    print(f"  Train envs: {args.num_train_envs}")
    print(f"  Agents per race: {num_agents}" + (" (curriculum)" if curriculum else ""))
    print(f"  Opponent: {opponent_policy}" + (" (curriculum)" if curriculum else ""))
    if curriculum:
        print(f"  Curriculum: {curriculum}")
    print(f"  LR: {args.lr}, Batch: {args.batch_size}")
    print(f"  Seed: {args.seed}")
    print("=" * 60)

    # Create environments (phase 0 when curriculum)
    map_extra = {"map_name": args.map} if args.map != "circuit" else None
    extra_config = dict(map_extra or {})
    if args.horizon is not None:
        extra_config["horizon"] = args.horizon
    if args.use_old_reward:
        extra_config["reward_config"] = OLD_REWARD_CONFIG
    elif args.reward_config:
        overrides = json.loads(args.reward_config)
        from env import DEFAULT_REWARD_CONFIG
        extra_config["reward_config"] = {**DEFAULT_REWARD_CONFIG, **overrides}
    train_envs = SubprocVecEnv(
        [make_racing_env(
            rank=i,
            num_agents=num_agents,
            opponent_policy=opponent_policy,
            extra_config=extra_config or None,
        ) for i in range(args.num_train_envs)]
    )

    eval_envs = SubprocVecEnv(
        [make_racing_env(
            rank=100 + i,
            num_agents=num_agents,
            opponent_policy=opponent_policy,
            extra_config=extra_config or None,
        ) for i in range(args.num_eval_envs)]
    )

    use_vec_normalize = not args.no_vec_normalize
    eval_envs = VecMonitor(eval_envs)  # Fix "not wrapped with Monitor" warning
    if use_vec_normalize:
        train_envs = VecNormalize(train_envs, norm_obs=True, norm_reward=False)
        eval_envs = VecNormalize(eval_envs, norm_obs=True, norm_reward=False)

    eval_callback = EvalCallback(
        eval_envs,
        best_model_save_path=os.path.join(args.save_dir, "best"),
        log_path=args.log_dir,
        eval_freq=max(args.eval_freq // args.num_train_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
    )

    callbacks = [
        CheckpointCallback(
            save_freq=max(args.save_freq // args.num_train_envs, 1),
            save_path=args.save_dir,
            name_prefix="racing_ppo",
        ),
        eval_callback,
        RacingMetricsCallback(),
    ]
    if curriculum:
        callbacks.append(CurriculumCallback(
            curriculum, args.total_timesteps, args.num_train_envs, args.num_eval_envs,
            eval_callback, extra_config=extra_config or None, verbose=1,
        ))

    if args.load_checkpoint:
        # Fine-tune: load checkpoint and continue training
        print(f"\nLoading checkpoint: {args.load_checkpoint}")
        model = PPO.load(args.load_checkpoint)
        model.set_env(train_envs)
        if args.finetune_lr is not None:
            model.learning_rate = args.finetune_lr
            for param_group in model.policy.optimizer.param_groups:
                param_group["lr"] = args.finetune_lr
            print(f"  Fine-tune LR: {args.finetune_lr}")
        model.tensorboard_log = args.log_dir
        print(f"\nPolicy architecture: {model.policy}")
        print(f"Observation space: {train_envs.observation_space}")
        print(f"Action space: {train_envs.action_space}")
        print()
        t0 = time.time()
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callbacks,
            progress_bar=False,
            reset_num_timesteps=False,
        )
    else:
        # Create PPO agent from scratch
        if args.small_arch:
            net_arch = dict(pi=[256, 256], vf=[256, 256])
            n_steps = args.n_steps if args.n_steps is not None else 512
            gamma, ent_coef = 0.99, 0.01
        else:
            net_arch = dict(pi=[512, 512, 256], vf=[512, 512])
            n_steps = args.n_steps if args.n_steps is not None else 1024
            gamma, ent_coef = args.gamma, args.ent_coef

        model = PPO(
            "MlpPolicy",
            train_envs,
            verbose=1,
            seed=args.seed,
            tensorboard_log=args.log_dir,
            n_steps=n_steps,
            n_epochs=args.n_epochs,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            clip_range=args.clip_range,
            gamma=gamma,
            gae_lambda=args.gae_lambda,
            vf_coef=0.5,
            ent_coef=ent_coef,
            max_grad_norm=0.5,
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

    # Save final model
    final_path = os.path.join(args.save_dir, "racing_ppo_final")
    model.save(final_path)
    print(f"\nTraining complete in {elapsed:.0f}s")
    print(f"Final model saved to {final_path}")

    # Auto-convert to submission format
    agent_dir = args.agent_output_dir or os.path.join("agents", f"agent_{UID}")
    print("\nConverting to submission format...")
    vec_norm = model.get_vec_normalize_env() if use_vec_normalize else None
    convert_to_submission(model, agent_dir, vec_norm=vec_norm)
    print(f"Done! Example agent saved to {agent_dir}/")

    train_envs.close()
    eval_envs.close()


def convert_to_submission(model, output_dir, vec_norm=None):
    """Extract policy from SB3 model and save as standalone agent."""
    os.makedirs(output_dir, exist_ok=True)
    policy = model.policy

    obs_dim = policy.observation_space.shape[0]
    action_dim = policy.action_space.shape[0]

    # Extract MLP extractor layers
    pi_layers = policy.mlp_extractor.policy_net
    hidden_sizes = []
    state_dict = {}

    for i, layer in enumerate(pi_layers):
        if isinstance(layer, torch.nn.Linear):
            hidden_sizes.append(layer.out_features)
            state_dict[f"features.{i}.weight"] = layer.weight.data.clone()
            state_dict[f"features.{i}.bias"] = layer.bias.data.clone()

    state_dict["action_mean.weight"] = policy.action_net.weight.data.clone()
    state_dict["action_mean.bias"] = policy.action_net.bias.data.clone()

    checkpoint = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "hidden_sizes": hidden_sizes,
        "state_dict": state_dict,
    }
    if vec_norm is not None:
        checkpoint["obs_rms_mean"] = vec_norm.obs_rms.mean
        checkpoint["obs_rms_var"] = vec_norm.obs_rms.var
        checkpoint["obs_rms_count"] = vec_norm.obs_rms.count
    torch.save(checkpoint, os.path.join(output_dir, "model.pt"))

    agent_code = '''"""Example trained racing agent."""

import os
import numpy as np
import torch
import torch.nn as nn


class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_sizes):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.Tanh())
            in_dim = h
        self.features = nn.Sequential(*layers)
        self.action_mean = nn.Linear(in_dim, action_dim)

    def forward(self, obs):
        x = self.features(obs)
        return self.action_mean(x)


class Policy:
    CREATOR_NAME = "__CREATOR_NAME__"
    CREATOR_UID = "__CREATOR_UID__"

    def __init__(self):
        model_path = os.path.join(os.path.dirname(__file__), "model.pt")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        self.obs_dim = checkpoint["obs_dim"]
        self.action_dim = checkpoint["action_dim"]
        hidden_sizes = checkpoint["hidden_sizes"]

        self.model = PolicyNetwork(self.obs_dim, self.action_dim, hidden_sizes)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        # Observation normalization (from VecNormalize)
        self._obs_mean = checkpoint.get("obs_rms_mean")
        self._obs_var = checkpoint.get("obs_rms_var")
        self._obs_eps = 1e-8

    def reset(self):
        pass

    def _normalize_obs(self, obs):
        if self._obs_mean is None:
            return obs
        return (obs - self._obs_mean) / np.sqrt(self._obs_var + self._obs_eps)

    @torch.no_grad()
    def __call__(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        obs = self._normalize_obs(obs)
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
        action = self.model(obs_tensor).squeeze(0).numpy()
        return np.clip(action, -1.0, 1.0)
'''
    agent_code = agent_code.replace("__CREATOR_NAME__", NAME).replace("__CREATOR_UID__", UID)
    with open(os.path.join(output_dir, "agent.py"), "w") as f:
        f.write(agent_code)


if __name__ == "__main__":
    main()
