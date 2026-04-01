#!/usr/bin/env python3
"""
Extract ablation summaries from reward_ablation_*.log files.
Recovers the markdown tables and rankings that were printed to stdout.

Usage:
    python extract_ablation_summaries.py
    python extract_ablation_summaries.py --log reward_ablation_r2.log
"""

import argparse
import os
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def extract_summary_from_log(log_path: str) -> str | None:
    """Extract the full markdown summary block from a log file."""
    with open(log_path, "r") as f:
        content = f.read()

    # Find "# Reward Weight Ablation Summary" (Round N or without round)
    pattern = r"(# Reward Weight Ablation Summary[^\n]*\n\n\*\*Training:\*\*[^\n]+\n\*\*Evaluation:\*\*[^\n]+\n\n## Results\n\n[\s\S]*?)(?=Summary saved to|$)"
    match = re.search(pattern, content)
    if match:
        return match.group(1).strip()
    return None


def main():
    parser = argparse.ArgumentParser(description="Extract ablation summaries from log files")
    parser.add_argument("--log", type=str, default=None, help="Single log file to process")
    parser.add_argument("--out-dir", type=str, default="reward_ablation_recovered", help="Output directory")
    args = parser.parse_args()

    os.chdir(SCRIPT_DIR)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.log:
        log_files = [args.log] if os.path.isabs(args.log) else [os.path.join(SCRIPT_DIR, args.log)]
    else:
        log_files = sorted(
            f for f in os.listdir(SCRIPT_DIR)
            if f.startswith("reward_ablation") and f.endswith(".log")
        )
        log_files = [os.path.join(SCRIPT_DIR, f) for f in log_files]

    for log_path in log_files:
        if not os.path.isfile(log_path):
            continue
        summary = extract_summary_from_log(log_path)
        if summary:
            base = os.path.basename(log_path).replace(".log", "")
            out_path = os.path.join(args.out_dir, f"{base}_summary.md")
            with open(out_path, "w") as f:
                f.write(summary)
            print(f"Recovered: {out_path}")
        else:
            print(f"No summary found in: {log_path}")


if __name__ == "__main__":
    main()
