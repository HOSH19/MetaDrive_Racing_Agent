#!/usr/bin/env python3
"""
Extract eval scores from reward_ablation_*_summary.json files, save to past_agents,
and remove symlinks in reward_ablation_agents that point to past_agents.

Usage:
    cd mini_project && python extract_scores_to_past_agents.py
"""

import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AGENTS_DIR = os.path.join(SCRIPT_DIR, "reward_ablation_agents")
PAST_AGENTS_DIR = os.path.join(AGENTS_DIR, "past_agents")


def extract_scores_from_json(json_path: str) -> list[dict]:
    """Extract config, circuit, hairpin, avg from a summary JSON."""
    with open(json_path) as f:
        data = json.load(f)
    results = []
    for r in data.get("results", []):
        ev = r.get("eval", {})
        circuit = ev.get("circuit", {}).get("avg_route_completion", 0) * 100
        hairpin = ev.get("hairpin", {}).get("avg_route_completion", 0) * 100
        maps = [ev[m]["avg_route_completion"] * 100 for m in ev if m in ev]
        avg = sum(maps) / len(maps) if maps else 0
        results.append({
            "config": r["config"],
            "desc": r.get("desc", ""),
            "circuit": round(circuit, 1),
            "hairpin": round(hairpin, 1),
            "avg": round(avg, 1),
            "source": os.path.basename(json_path),
        })
    return results


def main():
    os.chdir(SCRIPT_DIR)

    # 1. Collect all JSON summaries (reward_ablation_agents/ and past_agents/)
    all_scores = {}  # config -> score entry (keep latest by source mtime)
    json_files = []

    for base in [AGENTS_DIR, PAST_AGENTS_DIR]:
        if not os.path.isdir(base):
            continue
        for f in os.listdir(base):
            if f.startswith("reward_ablation_") and "_summary" in f and f.endswith(".json"):
                path = os.path.join(base, f)
                if os.path.isfile(path):
                    json_files.append((path, os.path.getmtime(path)))

    # Sort by mtime descending so we prefer newer
    json_files.sort(key=lambda x: x[1], reverse=True)

    for path, _ in json_files:
        try:
            for entry in extract_scores_from_json(path):
                config = entry["config"]
                if config not in all_scores:
                    all_scores[config] = entry
        except Exception as e:
            print(f"Warning: could not read {path}: {e}")

    # 2. Write consolidated scores to past_agents
    os.makedirs(PAST_AGENTS_DIR, exist_ok=True)
    scores_path = os.path.join(PAST_AGENTS_DIR, "ablation_scores.json")
    scores_list = sorted(all_scores.values(), key=lambda x: (-x["avg"], x["config"]))
    with open(scores_path, "w") as f:
        json.dump({"scores": scores_list}, f, indent=2)
    print(f"Wrote {scores_path} ({len(scores_list)} configs)")

    # Also write a simple CSV for easy viewing
    csv_path = os.path.join(PAST_AGENTS_DIR, "ablation_scores.csv")
    with open(csv_path, "w") as f:
        f.write("config,circuit,hairpin,avg,desc\n")
        for s in scores_list:
            desc = (s.get("desc", "") or "").replace(",", ";")[:60]
            f.write(f"{s['config']},{s['circuit']},{s['hairpin']},{s['avg']},{desc}\n")
    print(f"Wrote {csv_path}")

    # 3. Copy latest round summaries to past_agents (if not already there)
    rounds_seen = set()
    for path, mtime in sorted(json_files, key=lambda x: (-x[1], x[0])):
        base = os.path.basename(path)
        # Extract round number
        if "reward_ablation_r" in base:
            try:
                r = int(base.split("reward_ablation_r")[1].split("_")[0])
                if r not in rounds_seen and path.startswith(AGENTS_DIR) and not path.startswith(PAST_AGENTS_DIR):
                    rounds_seen.add(r)
                    dest = os.path.join(PAST_AGENTS_DIR, base)
                    if not os.path.exists(dest) or os.path.getmtime(path) > os.path.getmtime(dest):
                        with open(path) as src:
                            data = json.load(src)
                        with open(dest, "w") as dst:
                            json.dump(data, dst, indent=2)
                        print(f"Copied {base} -> past_agents/")
            except (ValueError, IndexError):
                pass

    # 4. Remove symlinks in reward_ablation_agents that point to past_agents
    removed = 0
    for name in os.listdir(AGENTS_DIR):
        path = os.path.join(AGENTS_DIR, name)
        if os.path.islink(path):
            target = os.readlink(path)
            if "past_agents" in target:
                os.unlink(path)
                print(f"Removed symlink: {name}")
                removed += 1
    print(f"Removed {removed} symlinks")


if __name__ == "__main__":
    main()
