# Reward Weight Ablation Summary (Round 7)

**Training:** 500,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| r7_crash14_route15_curriculum | Round7: r4_crash14_route15 + curriculum (stil... | 75.7% | 65.9% | 70.8% | 5/10 | 6/10 |
| r7_crash14_route30_multimap_curriculum | Round7: r4_crash14_route30_multimap + curricu... | 76.3% | 53.7% | 65.0% | 5/10 | 4/10 |
| r7_crash40_curriculum | Round7: reward_crash40 + curriculum | 81.0% | 47.0% | 64.0% | 7/10 | 3/10 |
| r7_crash14_route15_dense | Round7: r4_crash14_route15 + lane_keeping + s... | 69.9% | 59.6% | 64.8% | 6/10 | 5/10 |
| r7_crash14_route30_multimap_dense | Round7: multimap + dense rewards | 99.3% | 66.1% | 82.7% | 10/10 | 5/10 |
| r7_crash14_route15_dense_step | Round7: dense + step_penalty 0.001 | 78.8% | 58.1% | 68.5% | 7/10 | 4/10 |
| r7_crash14_route15_mixed | Round7: r4_crash14_route15 + opponent mixed | 90.5% | 84.8% | 87.7% | 9/10 | 8/10 |
| r7_crash14_route30_multimap_mixed | Round7: multimap + opponent mixed | 92.8% | 36.5% | 64.7% | 6/10 | 2/10 |
| r7_crash14_route15_curriculum_dense | Round7: curriculum + lane_keeping + speed_sca... | 97.6% | 41.3% | 69.4% | 9/10 | 3/10 |

## Ranking by Avg Route Completion

1. **r7_crash14_route15_mixed**: 87.7% avg route completion
2. **r7_crash14_route30_multimap_dense**: 82.7% avg route completion
3. **r7_crash14_route15_curriculum**: 70.8% avg route completion
4. **r7_crash14_route15_curriculum_dense**: 69.4% avg route completion
5. **r7_crash14_route15_dense_step**: 68.5% avg route completion
6. **r7_crash14_route30_multimap_curriculum**: 65.0% avg route completion
7. **r7_crash14_route15_dense**: 64.8% avg route completion
8. **r7_crash14_route30_multimap_mixed**: 64.7% avg route completion
9. **r7_crash40_curriculum**: 64.0% avg route completion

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