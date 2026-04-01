# Reward Weight Ablation Summary (Round 3)

**Training:** 500,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| r3_crash14 | Round3: crash -14 (best from R2 baseline) | 78.0% | 84.9% | 81.5% | 6/10 | 8/10 |
| r3_crash16 | Round3: crash -16 (between 14 and default 20) | 72.0% | 72.8% | 72.4% | 4/10 | 7/10 |
| r3_crash14_survival05 | Round3: crash -14 + survival_bonus 0.05 (stay... | 87.1% | 76.6% | 81.8% | 7/10 | 7/10 |
| r3_crash14_survival10 | Round3: crash -14 + survival_bonus 0.1 (stron... | 52.1% | 49.1% | 50.6% | 4/10 | 3/10 |
| r3_crash14_early10 | Round3: crash -14 + early_bonus_max 10 (rewar... | 85.3% | 48.4% | 66.9% | 6/10 | 4/10 |
| r3_crash14_scale | Round3: crash -14 + penalty scaled by complet... | 78.7% | 71.4% | 75.0% | 7/10 | 6/10 |
| r3_crash14_arrival50 | Round3: crash -14 + arrival 50 (best + strong... | 84.8% | 55.7% | 70.2% | 6/10 | 5/10 |
| r3_crash14_route30 | Round3: crash -14 + route_completion_coef 30 ... | 95.9% | 91.1% | 93.5% | 8/10 | 9/10 |
| r3_arrival50_route40_survival05 | Round3: arrival50+route40 (R2 strong) + survi... | 89.9% | 66.4% | 78.1% | 9/10 | 5/10 |

## Ranking by Avg Route Completion

1. **r3_crash14_route30**: 93.5% avg route completion
2. **r3_crash14_survival05**: 81.8% avg route completion
3. **r3_crash14**: 81.5% avg route completion
4. **r3_arrival50_route40_survival05**: 78.1% avg route completion
5. **r3_crash14_scale**: 75.0% avg route completion
6. **r3_crash16**: 72.4% avg route completion
7. **r3_crash14_arrival50**: 70.2% avg route completion
8. **r3_crash14_early10**: 66.9% avg route completion
9. **r3_crash14_survival10**: 50.6% avg route completion

## Key Parameters Ablated

- **crash_penalty**: penalty for early termination (default 20)
- **arrival_bonus**: bonus for finishing (default 80)
- **speed_coef**: weight on speed reward (default 0.02)
- **speed_gate_by_completion**: only reward speed when making progress (default True)
- **route_completion_coef**: weight on route completion delta (default 20)
- **survival_bonus**: per-step bonus for staying alive (default 0.01)
- **early_bonus_max**: extra bonus for finishing early (default 5)
- **crash_penalty_scale_by_completion**: if True, penalty *= (1 - completion) (default False)