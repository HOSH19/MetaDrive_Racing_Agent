"""
Verify that the SAC agent conversion produces identical outputs to the original SB3 model.

Run after training:
    python verify_sac_conversion.py

Loads an SB3 checkpoint, runs convert_to_submission to a temp dir, then compares
outputs on random observations. No pre-existing agent needed.
"""

import os
import sys
import tempfile

import numpy as np
import torch
from stable_baselines3 import SAC

# Import convert_to_submission from train_sac
sys.path.insert(0, os.path.dirname(__file__))
from train_sac import convert_to_submission, UID


def main():
    # Find model to verify
    best_path = "checkpoints_sac/best/best_model"
    final_path = "checkpoints_sac/racing_sac_final"
    for p in [best_path, final_path]:
        if os.path.exists(p) or os.path.exists(p + ".zip"):
            model_path = p + ".zip" if os.path.exists(p + ".zip") else p
            break
    else:
        print("No checkpoint found. Run training first.")
        return 1

    print(f"Loading SB3 model from {model_path}")
    model = SAC.load(model_path)

    # Convert to temp dir
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = os.path.join(tmpdir, f"agent_{UID}_sac")
        convert_to_submission(model, output_dir)

        # Load converted agent
        sys.path.insert(0, output_dir)
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "agent_mod", os.path.join(output_dir, "agent.py")
        )
        agent_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(agent_mod)
        policy = agent_mod.Policy()

    obs_dim = model.observation_space.shape[0]
    n_tests = 50
    rng = np.random.default_rng(42)

    print(f"\nComparing outputs on {n_tests} random observations...")
    max_diff = 0.0
    for i in range(n_tests):
        obs = rng.uniform(0, 1, size=obs_dim).astype(np.float32)

        # SB3 deterministic action
        sb3_action, _ = model.predict(obs, deterministic=True)

        # Converted agent action
        agent_action = policy(obs)

        diff = np.abs(sb3_action - agent_action).max()
        max_diff = max(max_diff, diff)
        if diff > 1e-5:
            print(f"  obs {i}: max_diff={diff:.2e}  sb3={sb3_action}  agent={agent_action}")

    if max_diff < 1e-5:
        print(f"\n✓ PASS: Max difference = {max_diff:.2e} (numerically identical)")
        return 0
    else:
        print(f"\n✗ FAIL: Max difference = {max_diff:.2e} (conversion may be incorrect)")
        return 1


if __name__ == "__main__":
    sys.exit(main())
