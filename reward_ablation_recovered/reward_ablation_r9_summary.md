# Reward Weight Ablation Summary (Round 9)

**Training:** 1,000,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| n9_speed005_crash14_route15_mixed | Round9: R7 best + speed_coef 0.05 | 48.8% | 79.0% | 63.9% | 3/10 | 6/10 |
| n9_speed010_crash14_route15_mixed | Round9: R7 best + speed_coef 0.10 | 75.7% | 40.5% | 58.1% | 6/10 | 3/10 |
| n9_speed015_crash14_route15_mixed | Round9: R7 best + speed_coef 0.15 | 72.5% | 36.7% | 54.6% | 7/10 | 2/10 |
| n9_speed020_crash14_route15_mixed | Round9: R7 best + speed_coef 0.20 | 93.9% | 72.6% | 83.3% | 8/10 | 6/10 |

## Ranking by Avg Route Completion

1. **n9_speed020_crash14_route15_mixed**: 83.3% avg route completion
2. **n9_speed005_crash14_route15_mixed**: 63.9% avg route completion
3. **n9_speed010_crash14_route15_mixed**: 58.1% avg route completion
4. **n9_speed015_crash14_route15_mixed**: 54.6% avg route completion

## Key Parameters Ablated

- **speed_coef**: 0.05, 0.10, 0.15, 0.20 (multiples of 0.05)
- **crash_penalty**: 14, **route_completion_coef**: 15, **opponent_policy**: mixed (R7 best)