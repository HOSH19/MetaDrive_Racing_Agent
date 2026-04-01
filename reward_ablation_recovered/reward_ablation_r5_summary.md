# Reward Weight Ablation Summary (Round 5)

**Training:** 500,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| r5_crash12_lane02 | Round5: #1 crash12 + lane_keeping 0.02 | 97.0% | 56.9% | 77.0% | 9/10 | 3/10 |
| r5_crash12_lane02_speed04 | Round5: #1 crash12 + lane_keeping 0.02 + spee... | 97.0% | 77.4% | 87.2% | 9/10 | 6/10 |
| r5_crash12_lane02_nsteps2048 | Round5: #1 crash12 + lane_keeping 0.02 + n_st... | 91.0% | 73.1% | 82.1% | 6/10 | 7/10 |
| r5_crash12_lane02_speed04_nsteps2048 | Round5: #1 crash12 + lane_keeping 0.02 + spee... | 90.2% | 65.7% | 77.9% | 9/10 | 4/10 |
| r5_crash12_lane02_speed_scale | Round5: #1 crash12 + lane_keeping 0.02 + spee... | 76.1% | 61.7% | 68.9% | 6/10 | 5/10 |
| r5_crash12_lane02_speed_scale_speed04 | Round5: #1 crash12 + lane + speed_scale + spe... | 77.8% | 60.9% | 69.3% | 7/10 | 4/10 |
| r5_crash12_lane02_speed_scale_nsteps2048 | Round5: #1 crash12 + lane + speed_scale + n_s... | 94.1% | 78.2% | 86.1% | 8/10 | 7/10 |
| r5_crash14_route15_lane02 | Round5: #2 crash14_route15 + lane_keeping 0.0... | 92.8% | 69.6% | 81.2% | 7/10 | 6/10 |
| r5_crash14_route15_lane02_speed04 | Round5: #2 crash14_route15 + lane_keeping 0.0... | 71.1% | 60.5% | 65.8% | 6/10 | 4/10 |
| r5_crash14_route15_lane02_nsteps2048 | Round5: #2 crash14_route15 + lane_keeping 0.0... | 97.0% | 66.1% | 81.5% | 9/10 | 5/10 |
| r5_crash14_route15_lane02_speed04_nsteps2048 | Round5: #2 crash14_route15 + lane + speed 0.0... | 96.6% | 81.2% | 88.9% | 9/10 | 7/10 |
| r5_crash14_route15_lane02_speed_scale | Round5: #2 crash14_route15 + lane_keeping 0.0... | 94.7% | 73.0% | 83.8% | 8/10 | 6/10 |
| r5_crash14_route15_lane02_speed_scale_speed04 | Round5: #2 crash14_route15 + lane + speed_sca... | 85.6% | 48.1% | 66.9% | 7/10 | 4/10 |
| r5_crash14_route15_lane02_speed_scale_nsteps2048 | Round5: #2 crash14_route15 + lane + speed_sca... | 99.5% | 71.5% | 85.5% | 10/10 | 5/10 |

## Ranking by Avg Route Completion

1. **r5_crash14_route15_lane02_speed04_nsteps2048**: 88.9% avg route completion Rank 33
2. **r5_crash12_lane02_speed04**: 87.2% avg route completion Rank 29
3. **r5_crash12_lane02_speed_scale_nsteps2048**: 86.1% avg route completion Rank 33
4. **r5_crash14_route15_lane02_speed_scale_nsteps2048**: 85.5% avg route completion Rank 29
5. **r5_crash14_route15_lane02_speed_scale**: 83.8% avg route completion 
6. **r5_crash12_lane02_nsteps2048**: 82.1% avg route completion
7. **r5_crash14_route15_lane02_nsteps2048**: 81.5% avg route completion
8. **r5_crash14_route15_lane02**: 81.2% avg route completion
9. **r5_crash12_lane02_speed04_nsteps2048**: 77.9% avg route completion
10. **r5_crash12_lane02**: 77.0% avg route completion
11. **r5_crash12_lane02_speed_scale_speed04**: 69.3% avg route completion
12. **r5_crash12_lane02_speed_scale**: 68.9% avg route completion
13. **r5_crash14_route15_lane02_speed_scale_speed04**: 66.9% avg route completion
14. **r5_crash14_route15_lane02_speed04**: 65.8% avg route completion Rank 33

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