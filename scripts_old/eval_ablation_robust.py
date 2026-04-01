"""
Robust local evaluation for reward ablation agents.

Runs each agent 3 times (seeds 0, 1, 2) on both circuit and hairpin maps,
then collates results into a summary table with mean ± std.

Usage:
    cd mini_project && python eval_ablation_robust.py
    python eval_ablation_robust.py --num-episodes 5 --num-runs 3
    python eval_ablation_robust.py --agents r4_crash14_route30 r4_crash8_route30  # subset
"""

import argparse
import json
import os
import sys
from datetime import datetime
from io import StringIO

# Ensure we run from mini_project directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from racing_maps import RACING_MAPS, set_racing_map


def discover_agents(agents_dir):
    """Find all agent directories (containing agent.py)."""
    agents = []
    for name in sorted(os.listdir(agents_dir)):
        path = os.path.join(agents_dir, name)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "agent.py")):
            agents.append((name, path))
    return agents


def evaluate_one_run(agent_dir, map_name, num_episodes=5, num_agents=4,
                     opponent_policy="aggressive", seed=0, quiet=True):
    """Run one evaluation and return metrics. Optionally suppress print output."""
    from eval_local import evaluate_single

    restore = set_racing_map(map_name)
    try:
        if quiet:
            old_stdout = sys.stdout
            sys.stdout = StringIO()
        try:
            result = evaluate_single(
                agent_dir,
                num_episodes=num_episodes,
                num_agents=num_agents,
                opponent_policy=opponent_policy,
                render=False,
                seed=seed,
            )
        finally:
            if quiet:
                sys.stdout = old_stdout
        return result
    finally:
        restore()


def run_robust_eval(agent_name, agent_dir, maps, num_episodes=5, num_runs=3,
                    num_agents=4, opponent_policy="aggressive", quiet=True):
    """Run agent num_runs times on each map with different seeds. Return aggregated results."""
    import numpy as np

    all_results = {}
    for map_name in maps:
        run_metrics = {
            "route_completion": [],
            "reward": [],
            "arrive_count": [],
        }
        for run_idx in range(num_runs):
            seed = run_idx
            r = evaluate_one_run(
                agent_dir,
                map_name,
                num_episodes=num_episodes,
                num_agents=num_agents,
                opponent_policy=opponent_policy,
                seed=seed,
                quiet=quiet,
            )
            run_metrics["route_completion"].append(r["avg_route_completion"])
            run_metrics["reward"].append(r["avg_reward"])
            run_metrics["arrive_count"].append(r["details"]["arrive_count"])

        rc = np.array(run_metrics["route_completion"])
        rew = np.array(run_metrics["reward"])
        arr = np.array(run_metrics["arrive_count"])

        all_results[map_name] = {
            "route_mean": float(np.mean(rc)),
            "route_std": float(np.std(rc)) if len(rc) > 1 else 0.0,
            "reward_mean": float(np.mean(rew)),
            "reward_std": float(np.std(rew)) if len(rew) > 1 else 0.0,
            "arrive_mean": float(np.mean(arr)),
            "arrive_std": float(np.std(arr)) if len(arr) > 1 else 0.0,
            "runs": num_runs,
            "episodes_per_run": num_episodes,
        }
    return all_results


def generate_table(results, maps, num_runs, num_episodes):
    """Generate markdown table from collated results."""
    lines = [
        "# Reward Ablation Robust Evaluation",
        "",
        f"**Settings:** {num_runs} runs × {num_episodes} episodes per map, seeds 0..{num_runs-1}",
        "",
        "## Results",
        "",
    ]

    # Header
    header_cols = ["Agent"]
    for m in maps:
        header_cols.append(f"{m} route %")
        header_cols.append(f"{m} arrive")
    header_cols.append("Avg route %")
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("|" + "---|" * len(header_cols))

    for agent_name, ev in sorted(results.items()):
        if "error" in ev:
            continue
        row = [agent_name]
        route_vals = []
        for m in maps:
            r = ev.get(m, {})
            rc_mean = r.get("route_mean", 0) * 100
            rc_std = r.get("route_std", 0) * 100
            arr_mean = r.get("arrive_mean", 0)
            arr_std = r.get("arrive_std", 0)
            eps = r.get("episodes_per_run", 5)
            row.append(f"{rc_mean:.1f}±{rc_std:.1f}" if rc_std > 0 else f"{rc_mean:.1f}")
            arr_str = f"{arr_mean:.1f}±{arr_std:.1f}" if arr_std > 0 else f"{arr_mean:.0f}"
            row.append(f"{arr_str}/{eps}")
            route_vals.append(rc_mean)
        avg_route = sum(route_vals) / len(route_vals) if route_vals else 0
        row.append(f"{avg_route:.1f}")
        lines.append("| " + " | ".join(str(x) for x in row) + " |")

    # Ranking
    lines.extend([
        "",
        "## Ranking by Avg Route Completion",
        "",
    ])
    def avg_route(r):
        vals = [r.get(m, {}).get("route_mean", 0) * 100 for m in maps]
        return sum(vals) / len(vals) if vals else 0

    ranked = sorted(
        [(n, e) for n, e in results.items() if "error" not in e],
        key=lambda x: avg_route(x[1]),
        reverse=True,
    )
    for i, (agent_name, ev) in enumerate(ranked, 1):
        lines.append(f"{i}. **{agent_name}**: {avg_route(ev):.1f}% avg route")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Robust eval: 3 runs × circuit + hairpin per agent")
    parser.add_argument("--agents-dir", type=str, default="reward_ablation_agents",
                        help="Directory containing agent subdirs")
    parser.add_argument("--agents", type=str, nargs="+", default=None,
                        help="Specific agent names to eval (default: all)")
    parser.add_argument("--maps", type=str, nargs="+", default=["circuit", "hairpin"])
    parser.add_argument("--num-episodes", type=int, default=5,
                        help="Episodes per run")
    parser.add_argument("--num-runs", type=int, default=3,
                        help="Runs per map (different seeds)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for JSON (default: reward_ablation_agents/robust_eval_<timestamp>.json)")
    parser.add_argument("--verbose", action="store_true", help="Print per-episode details")
    args = parser.parse_args()

    agents_dir = os.path.join(SCRIPT_DIR, args.agents_dir)
    if not os.path.isdir(agents_dir):
        print(f"Agents dir not found: {agents_dir}")
        sys.exit(1)

    agents = discover_agents(agents_dir)
    if args.agents:
        agents = [(n, p) for n, p in agents if n in args.agents]
        if len(agents) != len(args.agents):
            found = {n for n, _ in agents}
            missing = set(args.agents) - found
            print(f"Warning: agents not found: {missing}")

    maps = [m for m in args.maps if m in RACING_MAPS]
    if not maps:
        print(f"Valid maps: {list(RACING_MAPS.keys())}")
        sys.exit(1)

    print(f"Evaluating {len(agents)} agents on {maps} ({args.num_runs} runs × {args.num_episodes} eps)")
    print("=" * 60)

    results = {}
    for i, (agent_name, agent_path) in enumerate(agents):
        print(f"\n[{i+1}/{len(agents)}] {agent_name}")
        try:
            ev = run_robust_eval(
                agent_name,
                agent_path,
                maps=maps,
                num_episodes=args.num_episodes,
                num_runs=args.num_runs,
                quiet=not args.verbose,
            )
            results[agent_name] = ev
            # Quick summary
            for m in maps:
                r = ev[m]
                print(f"  {m}: route {r['route_mean']*100:.1f}±{r['route_std']*100:.1f}%, "
                      f"arrive {r['arrive_mean']:.1f}±{r['arrive_std']:.1f}/{args.num_episodes}")
        except Exception as e:
            print(f"  ERROR: {e}")
            results[agent_name] = {"error": str(e)}

    # Save JSON
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = args.output or os.path.join(agents_dir, f"robust_eval_{timestamp}.json")
    summary_data = {
        "num_runs": args.num_runs,
        "num_episodes_per_run": args.num_episodes,
        "maps": maps,
        "results": results,
    }
    with open(out_json, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"\nJSON saved to {out_json}")

    # Save markdown table
    out_md = out_json.replace(".json", ".md")
    md = generate_table(results, maps, args.num_runs, args.num_episodes)
    with open(out_md, "w") as f:
        f.write(md)
    print(f"Markdown saved to {out_md}")

    print("\n" + md)


if __name__ == "__main__":
    main()
