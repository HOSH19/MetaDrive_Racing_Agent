# Reward Weight Ablation Summary (Round 6)

**Training:** 500,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| r6_crash14_route30_multimap_speed04 | Round6: #1 crash14_route30_multimap + speed_c... | 89.8% | 72.5% | 81.2% | 9/10 | 6/10 |
| r6_crash14_route30_multimap_early10 | Round6: #1 crash14_route30_multimap + early_b... | 81.2% | 78.6% | 79.9% | 8/10 | 7/10 |
| r6_crash14_route30_multimap_speed04_early10 | Round6: #1 crash14_route30_multimap + speed 0... | 50.9% | 60.7% | 55.8% | 3/10 | 5/10 |
| r6_crash14_route15_speed04 | Round6: #2 crash14_route15 + speed_coef 0.04 | 79.2% | 80.8% | 80.0% | 7/10 | 7/10 |
| r6_crash14_route15_early10 | Round6: #2 crash14_route15 + early_bonus_max ... | 96.0% | 49.6% | 72.8% | 8/10 | 3/10 |
| r6_crash14_route15_speed04_early10 | Round6: #2 crash14_route15 + speed 0.04 + ear... | 87.1% | 93.3% | 90.2% | 6/10 | 9/10 |

## Ranking by Avg Route Completion

1. **r6_crash14_route15_speed04_early10**: 90.2% avg route completion Rank 31
2. **r6_crash14_route30_multimap_speed04**: 81.2% avg route completion Rank 34
3. **r6_crash14_route15_speed04**: 80.0% avg route completion
4. **r6_crash14_route30_multimap_early10**: 79.9% avg route completion
5. **r6_crash14_route15_early10**: 72.8% avg route completion
6. **r6_crash14_route30_multimap_speed04_early10**: 55.8% avg route completion

## Key Parameters Ablated

- **crash_penalty**: penalty for early termination (default 20)
- **arrival_bonus**: bonus for finishing (default 80)
- **speed_coef**: weight on speed reward (default 0.02)
- **speed_gate_by_completion**: only reward speed when making progress (default True)
- **route_completion_coef**: weight on route completion delta (default 20)
- **survival_bonus**: per-step bonus for staying alive (default 0.01)
- **early_bonus_max**: extra bonus for finishing early (default 5)
- **crash_penalty_scale_by_completion**: if True, penalty *= (1 - completion) (default False)
- **lane_keeping_coef**: bonus for staying in lane center, helps corners (default 0)
- **speed_scale_by_lane_safety**: if True, reduce speed reward when close to boundaries (default False)