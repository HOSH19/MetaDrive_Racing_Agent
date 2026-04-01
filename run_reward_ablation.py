"""
Ablation on reward weightages: keep reward shaping, vary crash_penalty, arrival_bonus,
speed_coef, speed_gate_by_completion, etc.

Uses eval_local to measure course completion. All configs use new reward shaping
with different weight overrides.

Usage:
    cd mini_project && python run_reward_ablation.py
    python run_reward_ablation.py --round 2 --timesteps 300000   # Round 2: refinements
    python run_reward_ablation.py --round 3 --timesteps 300000   # Round 3: creative
    python run_reward_ablation.py --round 4 --timesteps 500000   # Round 4: refinements + horizon/opponent/map
    python run_reward_ablation.py --round 5 --timesteps 500000   # Round 5: corner/lane keeping
    python run_reward_ablation.py --round 6 --timesteps 500000   # Round 6: speed+early
    python run_reward_ablation.py --round 7 --timesteps 500000   # Round 7: RACER (curriculum, dense, mixed)
    python run_reward_ablation.py --round 8 --timesteps 500000   # Round 8: naked PPO (speed, lane, rollout)
    python run_reward_ablation.py --round 9 --timesteps 1000000   # Round 9: R8 best + R7 crash/route, 1M steps
    python run_reward_ablation.py --round 10 --timesteps 2000000
    python run_reward_ablation.py --round 11 --timesteps 1000000
    python run_reward_ablation.py --round 12   # Fine-tune n9_best (200k-500k per config)
    python run_reward_ablation.py --round 13   # Smaller LR fine-tune + full arch from scratch
    python run_reward_ablation.py --round 14   # Fine-tune ft_multimap_lr1e4 (rank 8)
    python run_reward_ablation.py --round 15   # ~200k step variants (circuit_200k = rank 8)
    python run_reward_ablation.py --round 16   # multimap 100k, different speed/early_bonus coeffs
    python run_reward_ablation.py --round 17   # rank8 100k, start_boost+accel+speed_threshold+lead
    python run_reward_ablation.py --round 18   # rank8 100k, + same_lane_lead (blocking tactic)
    python run_reward_ablation.py --round 19   # rank8 100k, + defend_beside (defending when beside)
    python run_reward_ablation.py --round 20   # R19 + exit_accel + corner_overtake + same_lane_cont (BEV)
    python run_reward_ablation.py --round 21   # New agent from scratch, 1M steps, R20 rewards
    python run_reward_ablation.py --round 22   # n9 best + early_overtake_bonus only (strip R20 extras)
    python run_reward_ablation.py --round 23   # rank8 competitive racing (cut-in block + stay in front)
    python run_reward_ablation.py --round 24   # R17 + push_to_wall (opponent near wall when beside at start)
    python run_reward_ablation.py --round 26   # N9 + accel/block bigger coeffs (25, 35) + combined
    python run_reward_ablation.py --round 27   # N9 + corner_speed (maintain speed in corners, inside line)
    python run_reward_ablation.py --round 28   # +200k finetune on rank 10-12 agents
    python run_reward_ablation.py --round 29 --skip-train   # eval-only: base configs from past_agents
    python run_reward_ablation.py --timesteps 300000 --num-episodes 10
    nohup python run_reward_ablation.py --round 2 --timesteps 300000 > reward_ablation_r2.log 2>&1 &
"""

import argparse
import json
import os
import random
import subprocess
import sys
from datetime import datetime

# Ensure we run from mini_project directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from racing_maps import RACING_MAPS, set_racing_map


def evaluate_agent(agent_dir, num_episodes=10, num_agents=4, opponent_policy="aggressive",
                   map_name="circuit", seed=0):
    """Run eval_local-style evaluation and return metrics."""
    from eval_local import evaluate_single

    restore = set_racing_map(map_name)
    try:
        result = evaluate_single(
            agent_dir,
            num_episodes=num_episodes,
            num_agents=num_agents,
            opponent_policy=opponent_policy,
            render=False,
            seed=seed,
        )
        return result
    finally:
        restore()


def run_training(config_name, train_args, timesteps, num_train_envs=4, num_eval_envs=1,
                 load_checkpoint=None, finetune_timesteps=None, seed=None):
    """Run train.py with given args. Returns agent dir on success.

    If load_checkpoint is set, fine-tune from that checkpoint for finetune_timesteps.
    If seed is not None, pass --seed to train.py.
    """
    agent_dir = os.path.join("reward_ablation_agents", config_name)
    os.makedirs(agent_dir, exist_ok=True)
    save_dir = os.path.join("reward_ablation_checkpoints", config_name)
    log_dir = os.path.join("reward_ablation_logs", config_name)

    cmd = [
        sys.executable, "train.py",
        "--num-train-envs", str(num_train_envs),
        "--num-eval-envs", str(num_eval_envs),
        "--save-dir", save_dir,
        "--log-dir", log_dir,
        "--agent-output-dir", agent_dir,
    ]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if load_checkpoint:
        cmd += ["--load-checkpoint", load_checkpoint]
        cmd += ["--total-timesteps", str(finetune_timesteps or timesteps)]
    else:
        cmd += ["--total-timesteps", str(timesteps)]
    cmd += train_args

    print(f"\n{'='*60}")
    print(f"Training: {config_name}")
    if load_checkpoint:
        print(f"  Fine-tune from: {load_checkpoint}")
        print(f"  Fine-tune steps: {finetune_timesteps or timesteps:,}")
    if seed is not None:
        print(f"  Seed: {seed}")
    print(f"  Cmd: {' '.join(cmd)}")
    print("=" * 60)

    result = subprocess.run(
        cmd,
        cwd=SCRIPT_DIR,
        stdin=subprocess.DEVNULL,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Training failed for {config_name} (exit {result.returncode})")
    return agent_dir


# Reward weight ablation configs. Each overrides specific keys from DEFAULT_REWARD_CONFIG.
REWARD_ABLATION_CONFIGS = {
    "reward_default": {
        "desc": "Default: crash -20, arrival 80, speed 0.02, gated",
        "train_args": ["--no-vec-normalize", "--small-arch"],
    },
    "reward_crash40": {
        "desc": "Stronger crash penalty: -40",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 40}),
        ],
    },
    "reward_crash12": {
        "desc": "Weaker crash penalty: -12",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 12}),
        ],
    },
    "reward_arrival120": {
        "desc": "Higher arrival bonus: 120",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"arrival_bonus": 120}),
        ],
    },
    "reward_arrival50": {
        "desc": "Lower arrival bonus: 50",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"arrival_bonus": 50}),
        ],
    },
    "reward_speed_high": {
        "desc": "Higher speed coef: 0.04",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"speed_coef": 0.04}),
        ],
    },
    "reward_speed_low": {
        "desc": "Lower speed coef: 0.01",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"speed_coef": 0.01}),
        ],
    },
    "reward_no_gate": {
        "desc": "Speed not gated by completion",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"speed_gate_by_completion": False}),
        ],
    },
    "reward_route40": {
        "desc": "Higher route completion coef: 40",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"route_completion_coef": 40}),
        ],
    },
}

# Round 2: Based on round 1 results. Best single: crash12 (85.9%). Strong hairpin: arrival50, route40.
# Explores combinations and finer crash_penalty grid.
REWARD_ABLATION_ROUND2 = {
    "r2_crash10": {
        "desc": "Round2: crash -10 (even weaker than -12)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 10}),
        ],
    },
    "r2_crash12": {
        "desc": "Round2: crash -12 (best from round 1)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 12}),
        ],
    },
    "r2_crash14": {
        "desc": "Round2: crash -14 (between 12 and default 20)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 14}),
        ],
    },
    "r2_crash12_arrival50": {
        "desc": "Round2: crash -12 + arrival 50 (best + strong hairpin)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 12, "arrival_bonus": 50}),
        ],
    },
    "r2_crash12_route40": {
        "desc": "Round2: crash -12 + route_coef 40 (best + excellent hairpin)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 12, "route_completion_coef": 40}),
        ],
    },
    "r2_arrival50_route40": {
        "desc": "Round2: arrival 50 + route_coef 40 (two hairpin winners)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"arrival_bonus": 50, "route_completion_coef": 40}),
        ],
    },
    "r2_crash12_arrival50_route40": {
        "desc": "Round2: crash -12 + arrival 50 + route 40 (all combined)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({
                "crash_penalty": 12,
                "arrival_bonus": 50,
                "route_completion_coef": 40,
            }),
        ],
    },
}

# Round 3: Creative variations. Best from R2: crash14 (88.1%). New ideas:
# - survival_bonus: encourage staying alive longer
# - early_bonus_max: reward finishing fast
# - crash_penalty_scale_by_completion: softer penalty when "almost there"
# - crash16: finer grid
# - crash14 + arrival50: best + strong hairpin
REWARD_ABLATION_ROUND3 = {
    "r3_crash14": {
        "desc": "Round3: crash -14 (best from R2 baseline)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 14}),
        ],
    },
    "r3_crash16": {
        "desc": "Round3: crash -16 (between 14 and default 20)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 16}),
        ],
    },
    "r3_crash14_survival05": {
        "desc": "Round3: crash -14 + survival_bonus 0.05 (stay alive)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 14, "survival_bonus": 0.05}),
        ],
    },
    "r3_crash14_survival10": {
        "desc": "Round3: crash -14 + survival_bonus 0.1 (strong stay alive)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 14, "survival_bonus": 0.1}),
        ],
    },
    "r3_crash14_early10": {
        "desc": "Round3: crash -14 + early_bonus_max 10 (reward fast finish)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 14, "early_bonus_max": 10}),
        ],
    },
    "r3_crash14_scale": {
        "desc": "Round3: crash -14 + penalty scaled by completion (softer when almost there)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "crash_penalty_scale_by_completion": True,
            }),
        ],
    },
    "r3_crash14_arrival50": {
        "desc": "Round3: crash -14 + arrival 50 (best + strong hairpin)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 14, "arrival_bonus": 50}),
        ],
    },
    "r3_crash14_route30": {
        "desc": "Round3: crash -14 + route_completion_coef 30 (stronger progress signal)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 30,
            }),
        ],
    },
    "r3_arrival50_route40_survival05": {
        "desc": "Round3: arrival50+route40 (R2 strong) + survival 0.05",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({
                "arrival_bonus": 50,
                "route_completion_coef": 40,
                "survival_bonus": 0.05,
            }),
        ],
    },
}

# Round 4: Best from R3 is crash14_route30 (93.5%). BIGGER differences.
# Reward: route 15 vs 50, crash 8 vs 25 (extremes). Non-reward: horizon 2000 vs 4000, opponent, multimap, vec_norm.
REWARD_ABLATION_ROUND4 = {
    "r4_crash14_route30": {
        "desc": "Round4: crash -14 + route 30 (R3 best baseline)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 30}),
        ],
    },
    "r4_crash14_route15": {
        "desc": "Round4: crash -14 + route 15 (weak progress signal)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 15}),
        ],
    },
    "r4_crash14_route50": {
        "desc": "Round4: crash -14 + route 50 (strong progress signal)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 50}),
        ],
    },
    "r4_crash8_route30": {
        "desc": "Round4: crash -8 + route 30 (very weak crash penalty)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 8, "route_completion_coef": 30}),
        ],
    },
    "r4_crash25_route30": {
        "desc": "Round4: crash -25 + route 30 (stronger crash penalty)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 25, "route_completion_coef": 30}),
        ],
    },
    "r4_crash14_route30_survival05": {
        "desc": "Round4: best + survival 0.05",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 30,
                "survival_bonus": 0.05,
            }),
        ],
    },
    "r4_crash14_route30_opponent_still": {
        "desc": "Round4: best + train with still opponents (easier)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "still",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 30}),
        ],
    },
    "r4_crash14_route30_opponent_random": {
        "desc": "Round4: best + train with random opponents",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "random",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 30}),
        ],
    },
    "r4_crash14_route30_horizon2000": {
        "desc": "Round4: best + horizon 2000 (shorter, pressure to finish fast)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--horizon", "2000",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 30}),
        ],
    },
    "r4_crash14_route30_horizon4000": {
        "desc": "Round4: best + horizon 4000 (longer, more time to recover)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--horizon", "4000",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 30}),
        ],
    },
    "r4_crash14_route30_multimap": {
        "desc": "Round4: best + random map (circuit/hairpin) per worker",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 30}),
        ],
    },
    "r4_crash14_route30_vecnorm": {
        "desc": "Round4: best + VecNormalize (obs normalization)",
        "train_args": [
            "--small-arch",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 30}),
        ],
    },
}

# Round 5: (legacy - use round 6 for speed+early ablations)
REWARD_ABLATION_ROUND5 = REWARD_ABLATION_ROUND4  # fallback

# Round 6: Top 2 (r4_crash14_route30_multimap, crash14_route15) + 2 extra rewards: speed_coef 0.04, early_bonus_max 10.
REWARD_ABLATION_ROUND6 = {
    # crash14_route30_multimap (#1, was performing better than crash12)
    "r6_crash14_route30_multimap_speed04": {
        "desc": "Round6: #1 crash14_route30_multimap + speed_coef 0.04",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 30,
                "speed_coef": 0.04,
            }),
        ],
    },
    "r6_crash14_route30_multimap_early10": {
        "desc": "Round6: #1 crash14_route30_multimap + early_bonus_max 10",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 30,
                "early_bonus_max": 10,
            }),
        ],
    },
    "r6_crash14_route30_multimap_speed04_early10": {
        "desc": "Round6: #1 crash14_route30_multimap + speed 0.04 + early10",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 30,
                "speed_coef": 0.04,
                "early_bonus_max": 10,
            }),
        ],
    },
    # crash14_route15 (#2)
    "r6_crash14_route15_speed04": {
        "desc": "Round6: #2 crash14_route15 + speed_coef 0.04",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 15,
                "speed_coef": 0.04,
            }),
        ],
    },
    "r6_crash14_route15_early10": {
        "desc": "Round6: #2 crash14_route15 + early_bonus_max 10",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 15,
                "early_bonus_max": 10,
            }),
        ],
    },
    "r6_crash14_route15_speed04_early10": {
        "desc": "Round6: #2 crash14_route15 + speed 0.04 + early10",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 15,
                "speed_coef": 0.04,
                "early_bonus_max": 10,
            }),
        ],
    },
}

# Round 7: RACER ablations (ChatGPT suggestions). Top 3 by online rank: r4_crash14_route15,
# r4_crash14_route30_multimap, reward_crash40. Adds curriculum, dense rewards, mixed opponents.
REWARD_ABLATION_ROUND7 = {
    # A. Curriculum (ChatGPT P2)
    "r7_crash14_route15_curriculum": {
        "desc": "Round7: r4_crash14_route15 + curriculum (still->aggressive->mixed)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--curriculum",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 15}),
        ],
    },
    "r7_crash14_route30_multimap_curriculum": {
        "desc": "Round7: r4_crash14_route30_multimap + curriculum",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--curriculum", "--map", "random",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 30}),
        ],
    },
    "r7_crash40_curriculum": {
        "desc": "Round7: reward_crash40 + curriculum",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--curriculum",
            "--reward-config", json.dumps({"crash_penalty": 40}),
        ],
    },
    # B. Dense rewards (ChatGPT P3)
    "r7_crash14_route15_dense": {
        "desc": "Round7: r4_crash14_route15 + lane_keeping + speed_scale_by_lane_safety",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 15,
                "lane_keeping_coef": 0.02,
                "speed_scale_by_lane_safety": True,
            }),
        ],
    },
    "r7_crash14_route30_multimap_dense": {
        "desc": "Round7: multimap + dense rewards",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 30,
                "lane_keeping_coef": 0.02,
                "speed_scale_by_lane_safety": True,
            }),
        ],
    },
    "r7_crash14_route15_dense_step": {
        "desc": "Round7: dense + step_penalty 0.001",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 15,
                "lane_keeping_coef": 0.02,
                "speed_scale_by_lane_safety": True,
                "step_penalty": 0.001,
            }),
        ],
    },
    # C. Population / mixed opponents (ChatGPT P5)
    "r7_crash14_route15_mixed": {
        "desc": "Round7: r4_crash14_route15 + opponent mixed",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 15}),
        ],
    },
    "r7_crash14_route30_multimap_mixed": {
        "desc": "Round7: multimap + opponent mixed",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--reward-config", json.dumps({"crash_penalty": 14, "route_completion_coef": 30}),
        ],
    },
    # D. Combined (curriculum + dense)
    "r7_crash14_route15_curriculum_dense": {
        "desc": "Round7: curriculum + lane_keeping + speed_scale_by_lane_safety",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--curriculum",
            "--reward-config", json.dumps({
                "crash_penalty": 14,
                "route_completion_coef": 15,
                "lane_keeping_coef": 0.02,
                "speed_scale_by_lane_safety": True,
            }),
        ],
    },
}

# Round 8: Naked PPO - ablations on speed, lane centering, rollout size.
# No curriculum, multimap, or mixed opponents. Single map (circuit), aggressive opponents.
REWARD_ABLATION_ROUND8 = {
    "n8_baseline": {
        "desc": "Round8: Naked PPO baseline (default rewards, n_steps 512)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
        ],
    },
    "n8_speed_001": {
        "desc": "Round8: Low speed weight (speed_coef 0.01)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"speed_coef": 0.01}),
        ],
    },
    "n8_speed_004": {
        "desc": "Round8: High speed weight (speed_coef 0.04)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"speed_coef": 0.04}),
        ],
    },
    "n8_speed_006": {
        "desc": "Round8: Very high speed weight (speed_coef 0.06)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"speed_coef": 0.06}),
        ],
    },
    "n8_lane_01": {
        "desc": "Round8: Low lane centering (lane_keeping_coef 0.01)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"lane_keeping_coef": 0.01}),
        ],
    },
    "n8_lane_02": {
        "desc": "Round8: Medium lane centering (lane_keeping_coef 0.02)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"lane_keeping_coef": 0.02}),
        ],
    },
    "n8_lane_05": {
        "desc": "Round8: High lane centering (lane_keeping_coef 0.05)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--reward-config", json.dumps({"lane_keeping_coef": 0.05}),
        ],
    },
    "n8_nsteps_256": {
        "desc": "Round8: Small rollout (n_steps 256)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--n-steps", "256",
        ],
    },
    "n8_nsteps_1024": {
        "desc": "Round8: Large rollout (n_steps 1024)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--n-steps", "1024",
        ],
    },
    "n8_nsteps_2048": {
        "desc": "Round8: Very large rollout (n_steps 2048)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--n-steps", "2048",
        ],
    },
    # Combined: best from R8 (speed_001 90.5%, lane_02 79.9%, nsteps_1024 84.0%)
    "n8_best_combined": {
        "desc": "Round8: speed_coef 0.01 + lane_keeping 0.02 + n_steps 1024",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--n-steps", "1024",
            "--reward-config", json.dumps({"speed_coef": 0.01, "lane_keeping_coef": 0.02}),
        ],
    },
}

# Round 9: R7 best (crash14, route15, mixed) + speed_coef multiples of 0.05.
# R7 best: crash14_route15_mixed (87.7%). Vary speed_coef 0.05, 0.10, 0.15, 0.20.
REWARD_ABLATION_ROUND9 = {
    "n9_speed005_crash14_route15_mixed": {
        "desc": "Round9: R7 best + speed_coef 0.05",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.05,
                "crash_penalty": 14,
                "route_completion_coef": 15,
            }),
        ],
    },
    "n9_speed010_crash14_route15_mixed": {
        "desc": "Round9: R7 best + speed_coef 0.10",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.10,
                "crash_penalty": 14,
                "route_completion_coef": 15,
            }),
        ],
    },
    "n9_speed015_crash14_route15_mixed": {
        "desc": "Round9: R7 best + speed_coef 0.15",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.15,
                "crash_penalty": 14,
                "route_completion_coef": 15,
            }),
        ],
    },
    "n9_speed020_crash14_route15_mixed": {
        "desc": "Round9: R7 best + speed_coef 0.20",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.20,
                "crash_penalty": 14,
                "route_completion_coef": 15,
            }),
        ],
    },
}

# Round 10: Focused ablations, all at 2M steps.
# speed 0.40, 0.60 | speed 0.20 | speed 0.20 + lane05/lane10.
REWARD_ABLATION_ROUND10 = {
    "n10_speed040_crash14_route15_mixed": {
        "desc": "Round10: speed 0.40, 2M steps",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.40,
                "crash_penalty": 14,
                "route_completion_coef": 15,
            }),
        ],
    },
    "n10_speed060_crash14_route15_mixed": {
        "desc": "Round10: speed 0.60, 2M steps",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.60,
                "crash_penalty": 14,
                "route_completion_coef": 15,
            }),
        ],
    },
    "n10_speed020_crash14_route15_mixed": {
        "desc": "Round10: speed 0.20, 2M steps",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.20,
                "crash_penalty": 14,
                "route_completion_coef": 15,
            }),
        ],
    },
    "n10_speed020_crash14_route15_mixed_lane05": {
        "desc": "Round10: speed 0.20 + lane_keeping 0.05, 2M steps",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.20,
                "crash_penalty": 14,
                "route_completion_coef": 15,
                "lane_keeping_coef": 0.05,
            }),
        ],
    },
    "n10_speed020_crash14_route15_mixed_lane10": {
        "desc": "Round10: speed 0.20 + lane_keeping 0.10, 2M steps",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.20,
                "crash_penalty": 14,
                "route_completion_coef": 15,
                "lane_keeping_coef": 0.10,
            }),
        ],
    },
}

# Round 11: Strategies A, B, D at 1M timesteps to improve n9 best (83.3%).
# A: n9 best + n_steps 1024; B: n9 best + multimap; D: n9 best + n_steps 1024 + multimap.
# Corner variants add: lane_keeping 0.02, early_bonus 10, speed_scale_by_lane_safety False.
REWARD_ABLATION_ROUND11 = {
    # Original configs (no corner params)
    "n11_n9_best_nsteps1024": {
        "desc": "Round11: n9 best + n_steps 1024 (Strategy A)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--n-steps", "1024",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.20,
                "crash_penalty": 14,
                "route_completion_coef": 15,
            }),
        ],
    },
    "n11_n9_best_multimap": {
        "desc": "Round11: n9 best + map random (Strategy B)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.20,
                "crash_penalty": 14,
                "route_completion_coef": 15,
            }),
        ],
    },
    "n11_n9_best_nsteps1024_multimap": {
        "desc": "Round11: n9 best + n_steps 1024 + multimap (Strategy D)",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--n-steps", "1024",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.20,
                "crash_penalty": 14,
                "route_completion_coef": 15,
            }),
        ],
    },
    # Corner-speed variants (lane_keeping 0.02, early_bonus 10, speed_scale_by_lane_safety False)
    "n11_n9_best_nsteps1024_corner": {
        "desc": "Round11: Strategy A + corner speed",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--n-steps", "1024",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.20,
                "crash_penalty": 14,
                "route_completion_coef": 15,
                "lane_keeping_coef": 0.02,
                "early_bonus_max": 10,
                "speed_scale_by_lane_safety": False,
            }),
        ],
    },
    "n11_n9_best_multimap_corner": {
        "desc": "Round11: Strategy B + corner speed",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.20,
                "crash_penalty": 14,
                "route_completion_coef": 15,
                "lane_keeping_coef": 0.02,
                "early_bonus_max": 10,
                "speed_scale_by_lane_safety": False,
            }),
        ],
    },
    "n11_n9_best_nsteps1024_multimap_corner": {
        "desc": "Round11: Strategy D + corner speed",
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--n-steps", "1024",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({
                "speed_coef": 0.20,
                "crash_penalty": 14,
                "route_completion_coef": 15,
                "lane_keeping_coef": 0.02,
                "early_bonus_max": 10,
                "speed_scale_by_lane_safety": False,
            }),
        ],
    },
}

# Round 12: Fine-tune from n9_best checkpoint with different additions.
FINETUNE_BASE = "reward_ablation_checkpoints/n9_speed020_crash14_route15_mixed/racing_ppo_final"
N9_REWARD = {"speed_coef": 0.20, "crash_penalty": 14, "route_completion_coef": 15}

REWARD_ABLATION_ROUND12 = {
    "ft_multimap": {
        "desc": "Finetune n9: map random, 200k",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_hairpin": {
        "desc": "Finetune n9: map hairpin only, 200k",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "hairpin",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_multimap_500k": {
        "desc": "Finetune n9: map random, 500k",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 500_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_multimap_lr1e4": {
        "desc": "Finetune n9: map random, lr 1e-4, 200k",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_multimap_lr3e5": {
        "desc": "Finetune n9: map random, lr 3e-5, 200k",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.00003",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_lane05": {
        "desc": "Finetune n9: lane_keeping 0.05, circuit, 200k",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({**N9_REWARD, "lane_keeping_coef": 0.05}),
        ],
    },
    "ft_multimap_lane05": {
        "desc": "Finetune n9: map random, lane_keeping 0.05, 200k",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps({**N9_REWARD, "lane_keeping_coef": 0.05}),
        ],
    },
}

# Round 13: Smaller LR fine-tuning + larger model (full arch from scratch).
# Note: n9 checkpoint uses small_arch; cannot load into larger model. "Larger model" configs
# train from scratch with full arch (512,512,256) and n9 reward.
REWARD_ABLATION_ROUND13 = {
    # Smaller LR fine-tuning (reduce catastrophic forgetting)
    "ft_multimap_lr1e5": {
        "desc": "Finetune n9: map random, lr 1e-5, 200k",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.00001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_multimap_lr5e6": {
        "desc": "Finetune n9: map random, lr 5e-6, 200k",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.000005",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_multimap_50k_lr1e5": {
        "desc": "Finetune n9: map random, 50k steps, lr 1e-5",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 50_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.00001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_multimap_100k_lr1e5": {
        "desc": "Finetune n9: map random, 100k steps, lr 1e-5",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.00001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    # Larger model: from scratch with full arch (512,512,256), n9 reward
    "n13_full_arch_circuit": {
        "desc": "From scratch: full arch, circuit, n9 reward, 1M",
        "train_args": [
            "--no-vec-normalize",
            "--total-timesteps", "1000000",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "n13_full_arch_multimap": {
        "desc": "From scratch: full arch, map random, n9 reward, 1M",
        "train_args": [
            "--no-vec-normalize",
            "--total-timesteps", "1000000",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    # 500k fine-tuning on full arch variants (run after n13_full_arch_* are trained)
    "ft_full_arch_circuit_500k": {
        "desc": "Finetune n13_full_arch_circuit: 500k more on circuit",
        "load_checkpoint": "reward_ablation_checkpoints/n13_full_arch_circuit/racing_ppo_final",
        "finetune_timesteps": 500_000,
        "train_args": [
            "--no-vec-normalize",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_full_arch_circuit_500k_multimap": {
        "desc": "Finetune n13_full_arch_circuit: 500k on multimap (adapt to hairpin)",
        "load_checkpoint": "reward_ablation_checkpoints/n13_full_arch_circuit/racing_ppo_final",
        "finetune_timesteps": 500_000,
        "train_args": [
            "--no-vec-normalize",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_full_arch_multimap_500k": {
        "desc": "Finetune n13_full_arch_multimap: 500k more on multimap",
        "load_checkpoint": "reward_ablation_checkpoints/n13_full_arch_multimap/racing_ppo_final",
        "finetune_timesteps": 500_000,
        "train_args": [
            "--no-vec-normalize",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_full_arch_multimap_500k_circuit": {
        "desc": "Finetune n13_full_arch_multimap: 500k on circuit (adapt to circuit)",
        "load_checkpoint": "reward_ablation_checkpoints/n13_full_arch_multimap/racing_ppo_final",
        "finetune_timesteps": 500_000,
        "train_args": [
            "--no-vec-normalize",
            "--opponent-policy", "mixed",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
}

# Round 14: Fine-tune ft_multimap_lr1e4 (rank 8 winner). Base: 63.4% circuit, 82.0% hairpin, 72.7% avg.
RANK8_BASE = "reward_ablation_checkpoints/ft_multimap_lr1e4/racing_ppo_final"

REWARD_ABLATION_ROUND14 = {
    # More steps on multimap (same lr 1e-4)
    "ft_r8_500k": {
        "desc": "Finetune rank8: 500k more on multimap, lr 1e-4",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 500_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_r8_1M": {
        "desc": "Finetune rank8: 1M more on multimap, lr 1e-4",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 1_000_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    # Lower LR refinement
    "ft_r8_200k_lr1e5": {
        "desc": "Finetune rank8: 200k on multimap, lr 1e-5",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.00001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_r8_500k_lr1e5": {
        "desc": "Finetune rank8: 500k on multimap, lr 1e-5",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 500_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.00001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    # Recover circuit (63.4% was weak)
    "ft_r8_circuit_200k": {
        "desc": "Finetune rank8: 200k on circuit to recover circuit perf",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_r8_circuit_200k_lr1e5": {
        "desc": "Finetune rank8: 200k on circuit, lr 1e-5",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.00001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    # Lane keeping
    "ft_r8_lane05_200k": {
        "desc": "Finetune rank8: lane_keeping 0.05, multimap, 200k",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({**N9_REWARD, "lane_keeping_coef": 0.05}),
        ],
    },
}

# Round 15: 50k/100k fine-tuning. Large fine-tuning hurts (1M=22, 500k=15). Lane/hairpin hurt.
# Best: base + circuit_200k = rank 8. No lane, no hairpin.
CIRCUIT200K_BASE = "reward_ablation_checkpoints/ft_r8_circuit_200k/racing_ppo_final"

REWARD_ABLATION_ROUND15 = {
    # From base (ft_multimap_lr1e4, rank 8): short circuit/multimap
    "ft_r8_circuit_50k": {
        "desc": "Finetune rank8: 50k on circuit",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 50_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_r8_circuit_100k": {
        "desc": "Finetune rank8: 100k on circuit",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_r8_multimap_50k": {
        "desc": "Finetune rank8: 50k on multimap",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 50_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_r8_multimap_100k": {
        "desc": "Finetune rank8: 100k on multimap",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    # From circuit_200k (rank 8): short second-stage
    "ft_r8_circuit200k_circuit_50k": {
        "desc": "Finetune circuit_200k (r8): 50k more on circuit",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 50_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_r8_circuit200k_circuit_100k": {
        "desc": "Finetune circuit_200k (r8): 100k more on circuit",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_r8_circuit200k_multimap_50k": {
        "desc": "Finetune circuit_200k (r8): 50k on multimap",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 50_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
    "ft_r8_circuit200k_multimap_100k": {
        "desc": "Finetune circuit_200k (r8): 100k on multimap",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD),
        ],
    },
}

# Round 16: Multimap-only 100k fine-tuning with different speed_coef + early_bonus_max.
# Base and circuit_200k both fine-tuned on multimap.
REWARD_ABLATION_ROUND16 = {
    # From base (ft_multimap_lr1e4): multimap 100k, wider coeff spread
    "ft_r8_multimap_100k_s020_e05": {
        "desc": "Finetune rank8: 100k multimap, speed 0.20, early_bonus 5",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({**N9_REWARD, "speed_coef": 0.20, "early_bonus_max": 5}),
        ],
    },
    "ft_r8_multimap_100k_s035_e10": {
        "desc": "Finetune rank8: 100k multimap, speed 0.35, early_bonus 10",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({**N9_REWARD, "speed_coef": 0.35, "early_bonus_max": 10}),
        ],
    },
    "ft_r8_multimap_100k_s050_e15": {
        "desc": "Finetune rank8: 100k multimap, speed 0.50, early_bonus 15",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({**N9_REWARD, "speed_coef": 0.50, "early_bonus_max": 15}),
        ],
    },
    "ft_r8_multimap_100k_s040_e05": {
        "desc": "Finetune rank8: 100k multimap, speed 0.40, early_bonus 5",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({**N9_REWARD, "speed_coef": 0.40, "early_bonus_max": 5}),
        ],
    },
    # From circuit_200k: multimap 100k, wider coeff spread
    "ft_r8_circuit200k_multimap_100k_s020_e05": {
        "desc": "Finetune circuit_200k (r8): 100k multimap, speed 0.20, early_bonus 5",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({**N9_REWARD, "speed_coef": 0.20, "early_bonus_max": 5}),
        ],
    },
    "ft_r8_circuit200k_multimap_100k_s035_e10": {
        "desc": "Finetune circuit_200k (r8): 100k multimap, speed 0.35, early_bonus 10",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({**N9_REWARD, "speed_coef": 0.35, "early_bonus_max": 10}),
        ],
    },
    "ft_r8_circuit200k_multimap_100k_s050_e15": {
        "desc": "Finetune circuit_200k (r8): 100k multimap, speed 0.50, early_bonus 15",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({**N9_REWARD, "speed_coef": 0.50, "early_bonus_max": 15}),
        ],
    },
    "ft_r8_circuit200k_multimap_100k_s040_e05": {
        "desc": "Finetune circuit_200k (r8): 100k multimap, speed 0.40, early_bonus 5",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({**N9_REWARD, "speed_coef": 0.40, "early_bonus_max": 5}),
        ],
    },
}

# Round 17: Rank 8 100k finetuning with start_boost, accel, speed_threshold, lead bonuses.
N9_REWARD_BOOST = {
    **N9_REWARD,
    "start_boost_coef": 0.55,
    "start_boost_window": 0.20,
    "accel_coef": 0.8,
    "speed_threshold_kmh": 60.0,
    "speed_threshold_coef": 0.15,
    "lead_bonus_coef": 5.0,
    "lead_bonus_window": 0.20,
    "lead_bonus_steps": 20,
    "overtake_bonus": 2.0,
}

REWARD_ABLATION_ROUND17 = {
    "ft_r8_multimap_100k_boost": {
        "desc": "Finetune rank8: 100k multimap, start_boost+accel+speed_threshold+lead",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_BOOST),
        ],
    },
    "ft_r8_circuit200k_multimap_100k_boost": {
        "desc": "Finetune circuit_200k (r8): 100k multimap, start_boost+accel+speed_threshold+lead",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_BOOST),
        ],
    },
}

# Round 18: Same as R17 + same_lane_lead (reward being in same lane and in front at start).
N9_REWARD_BOOST_SAME_LANE = {
    **N9_REWARD_BOOST,
    "same_lane_lead_coef": 3.0,
    "same_lane_lead_steps": 20,
}

REWARD_ABLATION_ROUND18 = {
    "ft_r8_multimap_100k_boost_samelane": {
        "desc": "Finetune rank8: 100k multimap, boost+lead+same_lane (blocking tactic)",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_BOOST_SAME_LANE),
        ],
    },
    "ft_r8_circuit200k_multimap_100k_boost_samelane": {
        "desc": "Finetune circuit_200k (r8): 100k multimap, boost+lead+same_lane (blocking tactic)",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_BOOST_SAME_LANE),
        ],
    },
}

# Round 19: R18 + defend_beside + lead_continuous + pull_away (1v1 race behaviour).
N9_REWARD_BOOST_DEFEND = {
    **N9_REWARD_BOOST_SAME_LANE,
    "defend_beside_coef": 2.0,
    "defend_beside_proximity": 0.04,
    "lead_continuous_coef": 0.02,  # Per-step bonus when ahead (whole race)
    "pull_away_coef": 0.5,  # Bonus when lead margin increasing (extend gap)
}

REWARD_ABLATION_ROUND19 = {
    "ft_r8_multimap_100k_boost_defend": {
        "desc": "Finetune rank8: 100k multimap, boost+lead+same_lane+defend+lead_cont+pull_away, 1v1 aggressive",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--num-agents", "2",
            "--map", "random",
            "--opponent-policy", "aggressive",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_BOOST_DEFEND),
        ],
    },
    "ft_r8_circuit200k_multimap_100k_boost_defend": {
        "desc": "Finetune circuit_200k (r8): 100k multimap, boost+lead+same_lane+defend+lead_cont+pull_away, 1v1 aggressive",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 100_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--num-agents", "2",
            "--map", "random",
            "--opponent-policy", "aggressive",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_BOOST_DEFEND),
        ],
    },
}

# Round 20: R19 + exit_accel + same_lane_lead_continuous + corner_overtake + early overtake/block.
N9_REWARD_BOOST_R20 = {
    **N9_REWARD_BOOST_DEFEND,
    "overtake_bonus": 4.0,  # Stronger overtake signal
    "exit_accel_coef": 0.05,
    "exit_accel_speed_threshold": 25.0,
    "same_lane_lead_continuous_coef": 1.5,  # Blocking after overtake, whole race
    "corner_overtake_bonus": 2.0,  # Extra when overtake in corner (S-curves)
    "early_overtake_bonus": 50.0,  # Very large: overtake in first 0.5s
    "early_block_coef": 20.0,  # Very large: per-step when ahead + same lane in first 0.5s (cut-in to block)
    "early_block_steps": 5,  # 0.5s at 10Hz
    "early_accel_coef": 10.0,  # Large: extra accel bonus in first 0.5s (step on gas at start)
}

REWARD_ABLATION_ROUND20 = {
    "ft_r8_multimap_100k_boost_r20": {
        "desc": "Finetune rank8: 100k multimap, R19+early_accel+early_overtake+early_block+exit_accel+corner_overtake, 1v1",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--num-agents", "2",
            "--map", "random",
            "--opponent-policy", "aggressive",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_BOOST_R20),
        ],
    },
    "ft_r8_circuit200k_multimap_100k_boost_r20": {
        "desc": "Finetune circuit_200k (r8): 100k multimap, R19+early_accel+early_overtake+early_block+exit_accel+corner_overtake, 1v1",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--num-agents", "2",
            "--map", "random",
            "--opponent-policy", "aggressive",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_BOOST_R20),
        ],
    },
}

# Round 22: N9 best + ONLY early_overtake_bonus (strip all other extra coeffs; R20 was doing badly).
N9_REWARD_EARLY_OVERTAKE_ONLY = {
    **N9_REWARD,
    "early_overtake_bonus": 50.0,  # Large: overtake in first 0.5s
    "early_block_steps": 5,  # 0.5s at 10Hz
}

REWARD_ABLATION_ROUND22 = {
    "ft_n9_early_overtake_only": {
        "desc": "Finetune n9 best: ONLY early_overtake_bonus 50, no other extra coeffs",
        "load_checkpoint": FINETUNE_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_EARLY_OVERTAKE_ONLY),
        ],
    },
}

# Round 23: Competitive racing - cut into opponent lane at start + block/stay in front throughout.
# Differs from R17-R22: extended early_block window (15 steps=1.5s vs R20's 5), moderate coeffs,
# strong same_lane_lead_continuous (whole-race blocking). R20's aggressive values (20/50/10) hurt.
N9_REWARD_COMPETITIVE = {
    **N9_REWARD_BOOST,  # start_boost, accel, speed_threshold, lead, overtake
    "same_lane_lead_coef": 2.0,
    "same_lane_lead_steps": 20,
    "same_lane_lead_continuous_coef": 2.5,  # Whole-race blocking (stay in front in same lane)
    "defend_beside_coef": 1.5,  # Block when opponent beside (different lane, similar progress)
    "lead_continuous_coef": 0.03,
    "pull_away_coef": 0.3,
    "early_block_coef": 6.0,  # Moderate (R20 had 20)
    "early_block_steps": 15,  # 1.5s at 10Hz (R20 had 5) - longer window to learn cut-in
    "early_accel_coef": 2.0,  # Moderate (R20 had 10) - step on gas at start
    "early_overtake_bonus": 10.0,  # Moderate (R20 had 50)
}

REWARD_ABLATION_ROUND23 = {
    "ft_r8_competitive_block": {
        "desc": "Finetune rank8: competitive racing (cut-in block + stay in front), 1v1 aggressive",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--num-agents", "2",
            "--map", "random",
            "--opponent-policy", "aggressive",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_COMPETITIVE),
        ],
    },
    "ft_r8_circuit200k_competitive_block": {
        "desc": "Finetune circuit200k (r8): competitive racing (cut-in block + stay in front), 1v1 aggressive",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--num-agents", "2",
            "--map", "random",
            "--opponent-policy", "aggressive",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_COMPETITIVE),
        ],
    },
}

# Round 24: Push opponent to wall at race start. R23 blocking rewards (rank 33/47) failed.
# New reward: push_to_wall - bonus when opponent is near wall AND we're beside them (first 2s).
# Single addition to R17 base. Mixed opponents.
N9_REWARD_PUSH_TO_WALL = {
    **N9_REWARD_BOOST,
    "push_to_wall_coef": 10.0,  # Bonus when opponent near wall + we beside (pushed them)
    "push_to_wall_steps": 20,  # First 2s at 10Hz
    "push_to_wall_proximity": 0.04,  # Beside = completion diff < 4%
    "push_to_wall_dist_threshold": 0.8,  # Opponent dist to wall < 0.8m = "near wall"
}

REWARD_ABLATION_ROUND24 = {
    "ft_r8_push_to_wall": {
        "desc": "Finetune rank8: R17 + push_to_wall (opponent near wall when beside at start), mixed",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 150_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_PUSH_TO_WALL),
        ],
    },
    "ft_r8_circuit200k_push_to_wall": {
        "desc": "Finetune circuit200k (r8): R17 + push_to_wall, mixed opponents",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 150_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random",
            "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps(N9_REWARD_PUSH_TO_WALL),
        ],
    },
}

# Round 26: Ablate accel + block (doing well). Bigger coeffs, combine them. No overtake.
# 200k steps each. Mixed opponents.
REWARD_ABLATION_ROUND26_ACCEL_BLOCK = {
    "ft_r8_n9_accel25": {
        "desc": "N9 + early_accel 25, rank8 base",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_accel_coef": 25.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_n9_accel35": {
        "desc": "N9 + early_accel 35, rank8 base",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_accel_coef": 35.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_n9_block25": {
        "desc": "N9 + early_block 25, rank8 base",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_block_coef": 25.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_n9_block35": {
        "desc": "N9 + early_block 35, rank8 base",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_block_coef": 35.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_n9_accel_block": {
        "desc": "N9 + early_accel 25 + early_block 25 combined, rank8 base",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_accel_coef": 25.0,
                "early_block_coef": 25.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_n9_accel_block_big": {
        "desc": "N9 + early_accel 35 + early_block 35 combined, rank8 base",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_accel_coef": 35.0,
                "early_block_coef": 35.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_circuit200k_n9_accel25": {
        "desc": "N9 + early_accel 25, circuit200k base",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_accel_coef": 25.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_circuit200k_n9_block25": {
        "desc": "N9 + early_block 25, circuit200k base",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_block_coef": 25.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_circuit200k_n9_accel_block": {
        "desc": "N9 + early_accel 25 + early_block 25 combined, circuit200k base",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_accel_coef": 25.0,
                "early_block_coef": 25.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_circuit200k_n9_accel_block_big": {
        "desc": "N9 + early_accel 35 + early_block 35 combined, circuit200k base",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_accel_coef": 35.0,
                "early_block_coef": 35.0,
                "early_block_steps": 5,
            }),
        ],
    },
}

# Round 27: Corner speed - don't lose speed at corners (inside line enables this). N9 + corner_speed_coef.
# Rewards maintaining speed when in corner (speed < 50 km/h). 200k steps.
REWARD_ABLATION_ROUND27 = {
    "ft_r8_n9_plus_corner_speed": {
        "desc": "N9 + corner_speed (maintain speed in corners, inside line), rank8 base",
        "load_checkpoint": RANK8_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "corner_speed_coef": 0.15,
                "corner_speed_threshold": 50.0,
            }),
        ],
    },
    "ft_r8_circuit200k_n9_plus_corner_speed": {
        "desc": "N9 + corner_speed (maintain speed in corners), circuit200k base",
        "load_checkpoint": CIRCUIT200K_BASE,
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "corner_speed_coef": 0.15,
                "corner_speed_threshold": 50.0,
            }),
        ],
    },
}

# Round 28: +200k finetune on models ranked 10-12 (leaderboard). Same rewards, 200k more steps.
REWARD_ABLATION_ROUND28 = {
    "ft_r8_n9_plus_early_accel_200k_more": {
        "desc": "Rank 10: N9+early_accel + 200k more",
        "load_checkpoint": "reward_ablation_checkpoints/ft_r8_n9_plus_early_accel/racing_ppo_final",
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_accel_coef": 25.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_n9_plus_early_block_200k_more": {
        "desc": "Rank 10: N9+early_block + 200k more",
        "load_checkpoint": "reward_ablation_checkpoints/ft_r8_n9_plus_early_block/racing_ppo_final",
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_block_coef": 25.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_n9_accel_block_200k_more": {
        "desc": "Rank 11: N9+accel_block + 200k more",
        "load_checkpoint": "reward_ablation_checkpoints/ft_r8_n9_accel_block/racing_ppo_final",
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_accel_coef": 25.0,
                "early_block_coef": 25.0,
                "early_block_steps": 5,
            }),
        ],
    },
    "ft_r8_n9_accel_block_big_200k_more": {
        "desc": "Rank 12: N9+accel_block_big + 200k more",
        "load_checkpoint": "reward_ablation_checkpoints/ft_r8_n9_accel_block_big/racing_ppo_final",
        "finetune_timesteps": 200_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--map", "random", "--opponent-policy", "mixed",
            "--finetune-lr", "0.0001",
            "--reward-config", json.dumps({
                **N9_REWARD,
                "early_accel_coef": 35.0,
                "early_block_coef": 35.0,
                "early_block_steps": 5,
            }),
        ],
    },
}

# Round 29: Eval-only for base configs (no _200k_more) from past_agents. Use --skip-train.
REWARD_ABLATION_ROUND29 = {
    "past_agents/ft_r8_n9_plus_early_accel": {"desc": "N9+early_accel (base, rank 10)"},
    "past_agents/ft_r8_n9_plus_early_block": {"desc": "N9+early_block (base, rank 10)"},
    "past_agents/ft_r8_n9_accel_block": {"desc": "N9+accel_block (base, rank 11)"},
    "past_agents/ft_r8_n9_accel_block_big": {"desc": "N9+accel_block_big (base, rank 12)"},
}

# Round 21: Same reward config as R20, but train NEW agent from scratch for 1M steps.
REWARD_ABLATION_ROUND21 = {
    "r21_new_agent_1M": {
        "desc": "New agent from scratch: 1M steps, R20 rewards (early_accel+early_overtake+early_block+exit_accel+corner_overtake), 1v1 aggressive",
        "timesteps": 1_000_000,
        "train_args": [
            "--no-vec-normalize", "--small-arch",
            "--num-agents", "2",
            "--map", "random",
            "--opponent-policy", "aggressive",
            "--reward-config", json.dumps(N9_REWARD_BOOST_R20),
        ],
    },
}


def main():
    parser = argparse.ArgumentParser(description="Reward weight ablation study")
    parser.add_argument("--round", type=int, choices=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29], default=26,
                        help="Round 26: accel/block. Round 27: corner. Round 28: +200k rank10-12. Round 29: eval-only base configs (use --skip-train).")
    parser.add_argument("--timesteps", type=int, default=300_000,
                        help="Training timesteps per config")
    parser.add_argument("--num-episodes", type=int, default=10,
                        help="Eval episodes per config per map")
    parser.add_argument("--configs", type=str, nargs="+", default=None,
                        help="Configs to run (default: all for selected round)")
    parser.add_argument("--skip-trained", action="store_true",
                        help="Skip configs that already have agent.py (only train untrained)")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training, only evaluate existing agents")
    parser.add_argument("--maps", type=str, nargs="+", default=["circuit", "hairpin"],
                        help="Maps to evaluate on")
    parser.add_argument("--seed", type=int, default=None,
                        help="Fixed seed for training (default: 42 from train.py)")
    parser.add_argument("--random-seed", action="store_true",
                        help="Use random seed per config (overrides --seed)")
    args = parser.parse_args()

    # Seed: random per config if --random-seed, else fixed --seed, else None (train.py default 42)
    def get_seed(config_name):
        if args.random_seed:
            return random.randint(0, 2**31 - 1)
        if args.seed is not None:
            return args.seed
        return None

    config_sets = {
        1: REWARD_ABLATION_CONFIGS,
        2: REWARD_ABLATION_ROUND2,
        3: REWARD_ABLATION_ROUND3,
        4: REWARD_ABLATION_ROUND4,
        5: REWARD_ABLATION_ROUND5,
        6: REWARD_ABLATION_ROUND6,
        7: REWARD_ABLATION_ROUND7,
        8: REWARD_ABLATION_ROUND8,
        9: REWARD_ABLATION_ROUND9,
        10: REWARD_ABLATION_ROUND10,
        11: REWARD_ABLATION_ROUND11,
        12: REWARD_ABLATION_ROUND12,
        13: REWARD_ABLATION_ROUND13,
        14: REWARD_ABLATION_ROUND14,
        15: REWARD_ABLATION_ROUND15,
        16: REWARD_ABLATION_ROUND16,
        17: REWARD_ABLATION_ROUND17,
        18: REWARD_ABLATION_ROUND18,
        19: REWARD_ABLATION_ROUND19,
        20: REWARD_ABLATION_ROUND20,
        21: REWARD_ABLATION_ROUND21,
        22: REWARD_ABLATION_ROUND22,
        23: REWARD_ABLATION_ROUND23,
        24: REWARD_ABLATION_ROUND24,
        26: REWARD_ABLATION_ROUND26_ACCEL_BLOCK,
        27: REWARD_ABLATION_ROUND27,
        28: REWARD_ABLATION_ROUND28,
        29: REWARD_ABLATION_ROUND29,
    }
    config_set = config_sets[args.round]
    configs = args.configs or list(config_set.keys())
    if args.skip_trained:
        configs = [c for c in configs if not os.path.exists(os.path.join("reward_ablation_agents", c, "agent.py"))]
        if not configs:
            print("All configs already trained (agent.py exists). Nothing to do.")
            return
        print(f"Skipping trained configs. Remaining: {configs}")
    results = []

    for config_name in configs:
        if config_name not in config_set:
            print(f"Unknown config: {config_name}")
            continue
        cfg = config_set[config_name]
        agent_dir = os.path.join("reward_ablation_agents", config_name)

        if not args.skip_train:
            timesteps = cfg.get("timesteps", args.timesteps)
            seed = get_seed(config_name)
            if "load_checkpoint" in cfg:
                run_training(
                    config_name,
                    cfg["train_args"],
                    timesteps=timesteps,
                    load_checkpoint=cfg["load_checkpoint"],
                    finetune_timesteps=cfg.get("finetune_timesteps", timesteps),
                    seed=seed,
                )
            else:
                run_training(
                    config_name,
                    cfg["train_args"],
                    timesteps=timesteps,
                    seed=seed,
                )
        elif not os.path.exists(os.path.join(agent_dir, "agent.py")):
            print(f"Skipping {config_name}: no agent found (run without --skip-train)")
            continue

        # Evaluate on each map
        eval_results = {}
        for map_name in args.maps:
            if map_name not in RACING_MAPS:
                continue
            print(f"\nEvaluating {config_name} on {map_name}...")
            r = evaluate_agent(
                agent_dir,
                num_episodes=args.num_episodes,
                num_agents=4,
                opponent_policy="aggressive",
                map_name=map_name,
            )
            eval_results[map_name] = r

        results.append({
            "config": config_name,
            "desc": cfg["desc"],
            "eval": eval_results,
        })

    # Write summary
    summary_prefix = f"reward_ablation_r{args.round}"
    summary_path = os.path.join(
        "reward_ablation_agents",
        f"{summary_prefix}_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)

    summary_data = {
        "timesteps": args.timesteps,
        "num_episodes": args.num_episodes,
        "results": results,
    }
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)

    # Print and write markdown summary
    md_path = summary_path.replace(".json", ".md")
    md = generate_summary_md(results, args.timesteps, args.num_episodes, round_num=args.round)
    with open(md_path, "w") as f:
        f.write(md)

    print("\n" + md)
    print(f"\nSummary saved to {summary_path}")
    print(f"Markdown saved to {md_path}")


def generate_summary_md(results, timesteps, num_episodes, round_num=1):
    """Generate markdown summary of reward ablation results."""
    title = f"Reward Weight Ablation Summary (Round {round_num})"
    lines = [
        f"# {title}",
        "",
        f"**Training:** {timesteps:,} timesteps per config",
        f"**Evaluation:** {num_episodes} episodes per map",
        "",
        "## Results",
        "",
        "| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |",
        "|--------|-------------|---------|---------|-----------|------------|------------|",
    ]

    for r in results:
        config = r["config"]
        desc = r["desc"][:45] + "..." if len(r["desc"]) > 45 else r["desc"]
        ev = r["eval"]

        circuit_route = ev.get("circuit", {}).get("avg_route_completion", 0) * 100
        hairpin_route = ev.get("hairpin", {}).get("avg_route_completion", 0) * 100
        routes = [ev[m]["avg_route_completion"] * 100 for m in ev]
        avg_route = sum(routes) / len(routes) if routes else 0

        circuit_arrive = ev.get("circuit", {}).get("details", {}).get("arrive_count", 0)
        hairpin_arrive = ev.get("hairpin", {}).get("details", {}).get("arrive_count", 0)

        c_str = f"{circuit_route:.1f}%" if "circuit" in ev else "-"
        h_str = f"{hairpin_route:.1f}%" if "hairpin" in ev else "-"
        ca_str = f"{circuit_arrive}/{num_episodes}" if "circuit" in ev else "-"
        ha_str = f"{hairpin_arrive}/{num_episodes}" if "hairpin" in ev else "-"

        lines.append(
            f"| {config} | {desc} | {c_str} | {h_str} | "
            f"{avg_route:.1f}% | {ca_str} | {ha_str} |"
        )

    lines.extend([
        "",
        "## Ranking by Avg Route Completion",
        "",
    ])

    def avg_route_pct(r):
        ev = r["eval"]
        routes = [ev[m]["avg_route_completion"] * 100 for m in ev]
        return sum(routes) / len(routes) if routes else 0

    sorted_results = sorted(results, key=avg_route_pct, reverse=True)
    for i, r in enumerate(sorted_results, 1):
        lines.append(f"{i}. **{r['config']}**: {avg_route_pct(r):.1f}% avg route completion")

    lines.extend([
        "",
        "## Key Parameters Ablated",
        "",
    ])
    if round_num == 8:
        lines.extend([
            "- **speed_coef**: weight on speed reward (default 0.02)",
            "- **lane_keeping_coef**: bonus for lane centering (default 0)",
            "- **n_steps**: PPO rollout steps per env (default 512 for small-arch)",
            "",
        ])
    elif round_num == 9:
        lines.extend([
            "- **speed_coef**: 0.05, 0.10, 0.15, 0.20 (multiples of 0.05)",
            "- **crash_penalty**: 14, **route_completion_coef**: 15, **opponent_policy**: mixed (R7 best)",
            "",
        ])
    elif round_num == 10:
        lines.extend([
            "- speed 0.40, 0.60 | speed 0.20 | speed 0.20 + lane05/lane10, all at 2M steps",
            "",
        ])
    elif round_num == 11:
        lines.extend([
            "- **Strategy A**: n9 best + n_steps 1024",
            "- **Strategy B**: n9 best + multimap (map random)",
            "- **Strategy D**: n9 best + n_steps 1024 + multimap",
            "- **Corner variants** (_corner suffix): lane_keeping 0.02, early_bonus 10, speed_scale_by_lane_safety False",
            "- All at 1M steps",
            "",
        ])
    else:
        lines.extend([
            "- **crash_penalty**: penalty for early termination (default 20)",
            "- **arrival_bonus**: bonus for finishing (default 80)",
            "- **speed_coef**: weight on speed reward (default 0.02)",
            "- **speed_gate_by_completion**: only reward speed when making progress (default True)",
            "- **route_completion_coef**: weight on route completion delta (default 20)",
            "- **survival_bonus**: per-step bonus for staying alive (default 0.01)",
            "- **early_bonus_max**: extra bonus for finishing early (default 5)",
            "- **crash_penalty_scale_by_completion**: if True, penalty *= (1 - completion) (default False)",
            "- **lane_keeping_coef**: bonus for staying in lane center, helps corners (default 0)",
            "- **speed_scale_by_lane_safety**: if True, reduce speed reward when close to boundaries (default False)",
            "",
        ])

    return "\n".join(lines)


if __name__ == "__main__":
    main()
