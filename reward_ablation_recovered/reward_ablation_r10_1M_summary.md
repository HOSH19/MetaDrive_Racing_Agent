# Reward Weight Ablation Summary (Round 10)

**Training:** 1,000,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| n10_speed040_crash14_route15_mixed_1M | Round10: speed 0.40, 1M steps | 60.4% | 90.6% | 75.5% | 5/10 | 9/10 |
| n10_speed060_crash14_route15_mixed_1M | Round10: speed 0.60, 1M steps | 66.1% | 62.6% | 64.3% | 4/10 | 5/10 |
| n10_speed020_crash14_route15_mixed_lane05_1M | Round10: speed 0.20 + lane_keeping 0.05, 1M s... | 73.5% | 56.1% | 64.8% | 4/10 | 4/10 |
| n10_speed020_crash14_route15_mixed_lane10_1M | Round10: speed 0.20 + lane_keeping 0.10, 1M s... | 61.0% | 46.0% | 53.5% | 5/10 | 2/10 |

## Ranking by Avg Route Completion

1. **n10_speed040_crash14_route15_mixed_1M**: 75.5% avg route completion
2. **n10_speed020_crash14_route15_mixed_lane05_1M**: 64.8% avg route completion
3. **n10_speed060_crash14_route15_mixed_1M**: 64.3% avg route completion
4. **n10_speed020_crash14_route15_mixed_lane10_1M**: 53.5% avg route completion

## Key Parameters Ablated

- speed 0.40, 0.60 @ 1M | speed 0.20 @ 2M | speed 0.20 + lane05/lane10 @ 1M
- Run 1M configs with --timesteps 1000000, 2M with --timesteps 2000000