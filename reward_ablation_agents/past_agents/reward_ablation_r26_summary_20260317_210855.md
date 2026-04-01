# Reward Weight Ablation Summary (Round 26)

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| ft_r8_n9_accel25 | N9 + early_accel 25, rank8 base | 78.7% | 43.8% | 61.3% | 7/10 | 2/10 |
| ft_r8_n9_accel35 | N9 + early_accel 35, rank8 base | 99.2% | 66.9% | 83.1% | 10/10 | 6/10 |
| ft_r8_n9_block25 | N9 + early_block 25, rank8 base | 81.2% | 67.8% | 74.5% | 8/10 | 6/10 |
| ft_r8_n9_block35 | N9 + early_block 35, rank8 base | 87.2% | 34.5% | 60.9% | 7/10 | 2/10 |
| ft_r8_n9_accel_block | N9 + early_accel 25 + early_block 25 combined... | 90.4% | 54.3% | 72.3% | 9/10 | 4/10 |
| ft_r8_n9_accel_block_big | N9 + early_accel 35 + early_block 35 combined... | 97.4% | 64.3% | 80.8% | 9/10 | 5/10 |
| ft_r8_circuit200k_n9_accel25 | N9 + early_accel 25, circuit200k base | 94.2% | 69.8% | 82.0% | 8/10 | 5/10 |
| ft_r8_circuit200k_n9_block25 | N9 + early_block 25, circuit200k base | 91.2% | 72.9% | 82.1% | 6/10 | 5/10 |
| ft_r8_circuit200k_n9_accel_block | N9 + early_accel 25 + early_block 25 combined... | 79.0% | 50.9% | 64.9% | 7/10 | 3/10 |
| ft_r8_circuit200k_n9_accel_block_big | N9 + early_accel 35 + early_block 35 combined... | 96.8% | 54.7% | 75.8% | 9/10 | 3/10 |

## Ranking by Avg Route Completion

1. **ft_r8_n9_accel35**: 83.1% avg route completion
2. **ft_r8_circuit200k_n9_block25**: 82.1% avg route completion
3. **ft_r8_circuit200k_n9_accel25**: 82.0% avg route completion
4. **ft_r8_n9_accel_block_big**: 80.8% avg route completion
5. **ft_r8_circuit200k_n9_accel_block_big**: 75.8% avg route completion
6. **ft_r8_n9_block25**: 74.5% avg route completion
7. **ft_r8_n9_accel_block**: 72.3% avg route completion
8. **ft_r8_circuit200k_n9_accel_block**: 64.9% avg route completion
9. **ft_r8_n9_accel25**: 61.3% avg route completion
10. **ft_r8_n9_block35**: 60.9% avg route completion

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
