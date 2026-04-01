"""
Ablation study: train agents with different improvement combinations and evaluate.

Each config adds ONE improvement over baseline. Uses eval_local to measure
course completion (avg_route_completion, arrive_count).

Usage:
    cd mini_project && python run_ablation.py
    nohup python run_ablation.py --timesteps 300000 --num-episodes 10 > ablation_run.log 2>&1
    python run_ablation.py --timesteps 50000 --num-episodes 10
"""

import argparse
import json
import os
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


def run_training(config_name, train_args, timesteps, num_train_envs=4, num_eval_envs=1):
    """Run train.py with given args. Returns agent dir on success."""
    agent_dir = os.path.join("ablation_agents", config_name)
    os.makedirs(agent_dir, exist_ok=True)
    save_dir = os.path.join("ablation_checkpoints", config_name)
    log_dir = os.path.join("ablation_logs", config_name)

    cmd = [
        sys.executable, "train.py",
        "--total-timesteps", str(timesteps),
        "--num-train-envs", str(num_train_envs),
        "--num-eval-envs", str(num_eval_envs),
        "--save-dir", save_dir,
        "--log-dir", log_dir,
        "--agent-output-dir", agent_dir,
    ] + train_args

    print(f"\n{'='*60}")
    print(f"Training: {config_name}")
    print(f"  Cmd: {' '.join(cmd)}")
    print("=" * 60)

    result = subprocess.run(
        cmd,
        cwd=SCRIPT_DIR,
        stdin=subprocess.DEVNULL,  # Avoid "Bad file descriptor" under nohup
    )
    if result.returncode != 0:
        raise RuntimeError(f"Training failed for {config_name} (exit {result.returncode})")
    return agent_dir


# Ablation configs: each adds ONE improvement over baseline
ABLATION_CONFIGS = {
    "baseline": {
        "desc": "No improvements: old reward, no curriculum, no VecNormalize, circuit only, small arch",
        "train_args": [
            "--no-vec-normalize",
            "--use-old-reward",
            "--small-arch",
        ],
    },
    "reward_shaping": {
        "desc": "New reward config (crash -20, arrival 80, speed gated)",
        "train_args": [
            "--no-vec-normalize",
            "--small-arch",
        ],
    },
    "curriculum": {
        "desc": "Curriculum: solo -> still -> aggressive -> mixed",
        "train_args": [
            "--no-vec-normalize",
            "--use-old-reward",
            "--small-arch",
            "--curriculum",
        ],
    },
    "vec_normalize": {
        "desc": "VecNormalize observation normalization",
        "train_args": [
            "--use-old-reward",
            "--small-arch",
        ],
    },
    "multimap": {
        "desc": "Random map per worker (circuit/hairpin)",
        "train_args": [
            "--no-vec-normalize",
            "--use-old-reward",
            "--small-arch",
            "--map", "random",
        ],
    },
    "architecture": {
        "desc": "Larger net [512,512,256], gamma=0.995, n_steps=1024",
        "train_args": [
            "--no-vec-normalize",
            "--use-old-reward",
        ],
    },
    "all": {
        "desc": "All improvements combined",
        "train_args": [
            "--curriculum",
            "--map", "random",
        ],
    },
}


def main():
    parser = argparse.ArgumentParser(description="Run ablation study")
    parser.add_argument("--timesteps", type=int, default=80_000,
                        help="Training timesteps per config (shorter for ablation)")
    parser.add_argument("--num-episodes", type=int, default=10,
                        help="Eval episodes per config per map")
    parser.add_argument("--configs", type=str, nargs="+", default=None,
                        help="Configs to run (default: all)")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training, only evaluate existing agents")
    parser.add_argument("--maps", type=str, nargs="+", default=["circuit", "hairpin"],
                        help="Maps to evaluate on")
    args = parser.parse_args()

    configs = args.configs or list(ABLATION_CONFIGS.keys())
    results = []

    for config_name in configs:
        if config_name not in ABLATION_CONFIGS:
            print(f"Unknown config: {config_name}")
            continue
        cfg = ABLATION_CONFIGS[config_name]
        agent_dir = os.path.join("ablation_agents", config_name)

        if not args.skip_train:
            run_training(
                config_name,
                cfg["train_args"],
                timesteps=args.timesteps,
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
    summary_path = os.path.join(
        "ablation_agents",
        f"ablation_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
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
    md = generate_summary_md(results, args.timesteps, args.num_episodes)
    with open(md_path, "w") as f:
        f.write(md)

    print("\n" + md)
    print(f"\nSummary saved to {summary_path}")
    print(f"Markdown saved to {md_path}")


def generate_summary_md(results, timesteps, num_episodes):
    """Generate markdown summary of ablation results."""
    lines = [
        "# Ablation Study Summary",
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
        desc = r["desc"][:50] + "..." if len(r["desc"]) > 50 else r["desc"]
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
        "## Key Metrics",
        "",
        "- **Avg Route** = average of circuit and hairpin route completion",
        "- **Arrive (C/H)** = number of episodes where agent completed the course",
        "",
        "## Ranking by Avg Route Completion",
        "",
    ])

    # Sort by avg route completion (only over evaluated maps)
    def avg_route_pct(r):
        ev = r["eval"]
        routes = [ev[m]["avg_route_completion"] * 100 for m in ev]
        return sum(routes) / len(routes) if routes else 0

    sorted_results = sorted(results, key=avg_route_pct, reverse=True)
    for i, r in enumerate(sorted_results, 1):
        lines.append(f"{i}. **{r['config']}**: {avg_route_pct(r):.1f}% avg route completion")

    lines.extend([
        "",
        "## Conclusion",
        "",
        "The improvement with the largest positive impact on course completion "
        "can be identified from the ranking above.",
        "",
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    main()
