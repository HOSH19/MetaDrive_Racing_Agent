# Reward Weight Ablation Summary (Round 10)

**Training:** 2,000,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| n10_speed040_crash14_route15_mixed | Round10: speed 0.40, 2M steps | 36.4% | 42.7% | 39.5% | 0/10 | 1/10 |
| n10_speed060_crash14_route15_mixed | Round10: speed 0.60, 2M steps | 36.8% | 49.5% | 43.2% | 3/10 | 3/10 |
| n10_speed020_crash14_route15_mixed | Round10: speed 0.20, 2M steps | 82.3% | 44.9% | 63.6% | 7/10 | 3/10 |
| n10_speed020_crash14_route15_mixed_lane05 | Round10: speed 0.20 + lane_keeping 0.05, 2M s... | 78.6% | 69.0% | 73.8% | 5/10 | 6/10 |
| n10_speed020_crash14_route15_mixed_lane10 | Round10: speed 0.20 + lane_keeping 0.10, 2M s... | 75.9% | 73.0% | 74.4% | 6/10 | 5/10 |

## Ranking by Avg Route Completion

1. **n10_speed020_crash14_route15_mixed_lane10**: 74.4% avg route completion
2. **n10_speed020_crash14_route15_mixed_lane05**: 73.8% avg route completion
3. **n10_speed020_crash14_route15_mixed**: 63.6% avg route completion
4. **n10_speed060_crash14_route15_mixed**: 43.2% avg route completion
5. **n10_speed040_crash14_route15_mixed**: 39.5% avg route completion

## Key Parameters Ablated

- speed 0.40, 0.60 | speed 0.20 | speed 0.20 + lane05/lane10, all at 2M steps