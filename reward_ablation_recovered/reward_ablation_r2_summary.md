# Reward Weight Ablation Summary (Round 2)

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| r2_crash10 | Round2: crash -10 (even weaker than -12) | 73.9% | 64.0% | 68.9% | 4/10 | 5/10 |
| r2_crash12 | Round2: crash -12 (best from round 1) | 77.1% | 89.5% | 83.3% | 6/10 | 8/10 |
| r2_crash14 | Round2: crash -14 (between 12 and default 20) | 87.0% | 89.2% | 88.1% | 7/10 | 8/10 |
| r2_crash12_arrival50 | Round2: crash -12 + arrival 50 (best + strong... | 99.3% | 69.0% | 84.1% | 10/10 | 5/10 |
| r2_crash12_route40 | Round2: crash -12 + route_coef 40 (best + exc... | 76.3% | 64.6% | 70.4% | 5/10 | 5/10 |
| r2_arrival50_route40 | Round2: arrival 50 + route_coef 40 (two hairp... | 96.2% | 78.4% | 87.3% | 8/10 | 7/10 |
| r2_crash12_arrival50_route40 | Round2: crash -12 + arrival 50 + route 40 (al... | 74.6% | 58.4% | 66.5% | 6/10 | 5/10 |

## Ranking by Avg Route Completion

1. **r2_crash14**: 88.1% avg route completion
2. **r2_arrival50_route40**: 87.3% avg route completion
3. **r2_crash12_arrival50**: 84.1% avg route completion
4. **r2_crash12**: 83.3% avg route completion
5. **r2_crash12_route40**: 70.4% avg route completion
6. **r2_crash10**: 68.9% avg route completion
7. **r2_crash12_arrival50_route40**: 66.5% avg route completion

## Key Parameters Ablated

- **crash_penalty**: penalty for early termination (default 20)
- **arrival_bonus**: bonus for finishing (default 80)
- **speed_coef**: weight on speed reward (default 0.02)
- **speed_gate_by_completion**: only reward speed when making progress (default True)
- **route_completion_coef**: weight on route completion delta (default 20)