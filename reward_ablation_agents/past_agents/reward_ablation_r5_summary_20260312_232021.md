# Reward Weight Ablation Summary (Round 5)

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| r5_crash12_lane02 | Round5: #1 crash12 + lane_keeping 0.02 | 85.6% | 72.8% | 79.2% | 7/10 | 6/10 |
| r5_crash12_lane02_speed04 | Round5: #1 crash12 + lane_keeping 0.02 + spee... | 90.2% | 93.5% | 91.9% | 9/10 | 9/10 |
| r5_crash12_lane02_nsteps2048 | Round5: #1 crash12 + lane_keeping 0.02 + n_st... | 95.4% | 44.8% | 70.1% | 9/10 | 3/10 |
| r5_crash12_lane02_speed04_nsteps2048 | Round5: #1 crash12 + lane_keeping 0.02 + spee... | 71.0% | 80.3% | 75.6% | 4/10 | 5/10 |
| r5_crash12_lane02_speed_scale | Round5: #1 crash12 + lane_keeping 0.02 + spee... | 78.6% | 76.4% | 77.5% | 7/10 | 7/10 |
| r5_crash12_lane02_speed_scale_speed04 | Round5: #1 crash12 + lane + speed_scale + spe... | 83.4% | 84.6% | 84.0% | 6/10 | 8/10 |
| r5_crash12_lane02_speed_scale_nsteps2048 | Round5: #1 crash12 + lane + speed_scale + n_s... | 77.9% | 72.9% | 75.4% | 6/10 | 6/10 |
| r5_crash14_route15_lane02 | Round5: #2 crash14_route15 + lane_keeping 0.0... | 83.3% | 87.3% | 85.3% | 6/10 | 8/10 |
| r5_crash14_route15_lane02_speed04 | Round5: #2 crash14_route15 + lane_keeping 0.0... | 67.9% | 80.5% | 74.2% | 4/10 | 7/10 |
| r5_crash14_route15_lane02_nsteps2048 | Round5: #2 crash14_route15 + lane_keeping 0.0... | 77.9% | 48.3% | 63.1% | 7/10 | 3/10 |
| r5_crash14_route15_lane02_speed04_nsteps2048 | Round5: #2 crash14_route15 + lane + speed 0.0... | 73.5% | 69.3% | 71.4% | 4/10 | 6/10 |
| r5_crash14_route15_lane02_speed_scale | Round5: #2 crash14_route15 + lane_keeping 0.0... | 96.0% | 55.3% | 75.7% | 8/10 | 5/10 |
| r5_crash14_route15_lane02_speed_scale_speed04 | Round5: #2 crash14_route15 + lane + speed_sca... | 79.2% | 89.4% | 84.3% | 7/10 | 8/10 |
| r5_crash14_route15_lane02_speed_scale_nsteps2048 | Round5: #2 crash14_route15 + lane + speed_sca... | 81.0% | 73.1% | 77.0% | 8/10 | 6/10 |

## Ranking by Avg Route Completion

1. **r5_crash12_lane02_speed04**: 91.9% avg route completion Rank 33
2. **r5_crash14_route15_lane02**: 85.3% avg route completion
3. **r5_crash14_route15_lane02_speed_scale_speed04**: 84.3% avg route completion
4. **r5_crash12_lane02_speed_scale_speed04**: 84.0% avg route completion
5. **r5_crash12_lane02**: 79.2% avg route completion
6. **r5_crash12_lane02_speed_scale**: 77.5% avg route completion
7. **r5_crash14_route15_lane02_speed_scale_nsteps2048**: 77.0% avg route completion
8. **r5_crash14_route15_lane02_speed_scale**: 75.7% avg route completion
9. **r5_crash12_lane02_speed04_nsteps2048**: 75.6% avg route completion
10. **r5_crash12_lane02_speed_scale_nsteps2048**: 75.4% avg route completion
11. **r5_crash14_route15_lane02_speed04**: 74.2% avg route completion
12. **r5_crash14_route15_lane02_speed04_nsteps2048**: 71.4% avg route completion
13. **r5_crash12_lane02_nsteps2048**: 70.1% avg route completion
14. **r5_crash14_route15_lane02_nsteps2048**: 63.1% avg route completion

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
