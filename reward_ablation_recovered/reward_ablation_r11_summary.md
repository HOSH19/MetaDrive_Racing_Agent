# Reward Weight Ablation Summary (Round 11)

**Training:** 1,000,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| n11_n9_best_nsteps1024 | Round11: n9 best + n_steps 1024 (Strategy A) | 66.1% | 45.6% | 55.8% | 3/10 | 2/10 |
| n11_n9_best_multimap | Round11: n9 best + map random (Strategy B) | 90.3% | 62.7% | 76.5% | 9/10 | 5/10 |
| n11_n9_best_nsteps1024_multimap | Round11: n9 best + n_steps 1024 + multimap (S... | 73.3% | 67.0% | 70.2% | 7/10 | 5/10 |
| n11_n9_best_nsteps1024_corner | Round11: Strategy A + corner speed | 79.8% | 51.1% | 65.4% | 7/10 | 4/10 |
| n11_n9_best_multimap_corner | Round11: Strategy B + corner speed | 81.2% | 51.7% | 66.4% | 7/10 | 4/10 |
| n11_n9_best_nsteps1024_multimap_corner | Round11: Strategy D + corner speed | 69.8% | 70.0% | 69.9% | 5/10 | 6/10 |

## Ranking by Avg Route Completion

1. **n11_n9_best_multimap**: 76.5% avg route completion
2. **n11_n9_best_nsteps1024_multimap**: 70.2% avg route completion
3. **n11_n9_best_nsteps1024_multimap_corner**: 69.9% avg route completion
4. **n11_n9_best_multimap_corner**: 66.4% avg route completion
5. **n11_n9_best_nsteps1024_corner**: 65.4% avg route completion
6. **n11_n9_best_nsteps1024**: 55.8% avg route completion

## Key Parameters Ablated

- **Strategy A**: n9 best + n_steps 1024
- **Strategy B**: n9 best + multimap (map random)
- **Strategy D**: n9 best + n_steps 1024 + multimap
- **Corner variants** (_corner suffix): lane_keeping 0.02, early_bonus 10, speed_scale_by_lane_safety False
- All at 1M steps