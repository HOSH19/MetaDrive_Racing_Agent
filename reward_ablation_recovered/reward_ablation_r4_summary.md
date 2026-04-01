# Reward Weight Ablation Summary (Round 4)

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| r4_crash14_route30 | Round4: crash -14 + route 30 (R3 best baselin... | 79.8% | 82.1% | 81.0% | 3/10 | 7/10 |
| r4_crash14_route15 | Round4: crash -14 + route 15 (weak progress s... | 91.8% | 72.2% | 82.0% | 7/10 | 6/10 |
| r4_crash14_route50 | Round4: crash -14 + route 50 (strong progress... | 96.9% | 61.0% | 78.9% | 8/10 | 4/10 |
| r4_crash8_route30 | Round4: crash -8 + route 30 (very weak crash ... | 70.5% | 71.3% | 70.9% | 6/10 | 6/10 |
| r4_crash25_route30 | Round4: crash -25 + route 30 (stronger crash ... | 81.3% | 55.9% | 68.6% | 8/10 | 4/10 |
| r4_crash14_route30_survival05 | Round4: best + survival 0.05 | 81.4% | 60.9% | 71.1% | 8/10 | 4/10 |
| r4_crash14_route30_opponent_still | Round4: best + train with still opponents (ea... | 90.2% | 72.3% | 81.3% | 9/10 | 6/10 |
| r4_crash14_route30_opponent_random | Round4: best + train with random opponents | 74.7% | 38.0% | 56.3% | 5/10 | 2/10 |
| r4_crash14_route30_horizon2000 | Round4: best + horizon 2000 (shorter, pressur... | 69.0% | 67.0% | 68.0% | 6/10 | 3/10 |
| r4_crash14_route30_horizon4000 | Round4: best + horizon 4000 (longer, more tim... | 99.5% | 84.9% | 92.2% | 10/10 | 8/10 |
| r4_crash14_route30_multimap | Round4: best + random map (circuit/hairpin) p... | 81.1% | 77.1% | 79.1% | 8/10 | 6/10 |
| r4_crash14_route30_vecnorm | Round4: best + VecNormalize (obs normalizatio... | 1.2% | 3.1% | 2.2% | 0/10 | 0/10 |

## Ranking by Avg Route Completion

1. **r4_crash14_route30_horizon4000**: 92.2% avg route completion
2. **r4_crash14_route15**: 82.0% avg route completion
3. **r4_crash14_route30_opponent_still**: 81.3% avg route completion
4. **r4_crash14_route30**: 81.0% avg route completion
5. **r4_crash14_route30_multimap**: 79.1% avg route completion
6. **r4_crash14_route50**: 78.9% avg route completion
7. **r4_crash14_route30_survival05**: 71.1% avg route completion
8. **r4_crash8_route30**: 70.9% avg route completion
9. **r4_crash25_route30**: 68.6% avg route completion
10. **r4_crash14_route30_horizon2000**: 68.0% avg route completion
11. **r4_crash14_route30_opponent_random**: 56.3% avg route completion
12. **r4_crash14_route30_vecnorm**: 2.2% avg route completion

## Key Parameters Ablated

- **crash_penalty**: penalty for early termination (default 20)
- **arrival_bonus**: bonus for finishing (default 80)
- **speed_coef**: weight on speed reward (default 0.02)
- **speed_gate_by_completion**: only reward speed when making progress (default True)
- **route_completion_coef**: weight on route completion delta (default 20)
- **survival_bonus**: per-step bonus for staying alive (default 0.01)
- **early_bonus_max**: extra bonus for finishing early (default 5)
- **crash_penalty_scale_by_completion**: if True, penalty *= (1 - completion) (default False)