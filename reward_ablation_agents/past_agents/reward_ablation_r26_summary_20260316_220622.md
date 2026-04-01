# Reward Weight Ablation Summary (Round 26)

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| ft_r8_n9_accel25 | N9 + early_accel 25, rank8 base | 80.9% | 59.4% | 70.2% | 8/10 | 4/10 |
| ft_r8_n9_accel35 | N9 + early_accel 35, rank8 base | 87.8% | 51.0% | 69.4% | 8/10 | 4/10 |
| ft_r8_n9_block25 | N9 + early_block 25, rank8 base | 78.5% | 59.2% | 68.9% | 7/10 | 4/10 |
| ft_r8_n9_block35 | N9 + early_block 35, rank8 base | 70.0% | 44.4% | 57.2% | 5/10 | 3/10 |
| ft_r8_n9_accel_block | N9 + early_accel 25 + early_block 25 combined... | 86.1% | 75.7% | 80.9% | 8/10 | 6/10 |
| ft_r8_n9_accel_block_big | N9 + early_accel 35 + early_block 35 combined... | 89.7% | 53.2% | 71.4% | 8/10 | 3/10 |
| ft_r8_circuit200k_n9_accel25 | N9 + early_accel 25, circuit200k base | 79.0% | 73.0% | 76.0% | 7/10 | 6/10 |
| ft_r8_circuit200k_n9_block25 | N9 + early_block 25, circuit200k base | 86.8% | 87.3% | 87.0% | 7/10 | 8/10 |
| ft_r8_circuit200k_n9_accel_block | N9 + early_accel 25 + early_block 25 combined... | 88.9% | 40.9% | 64.9% | 8/10 | 2/10 |
| ft_r8_circuit200k_n9_accel_block_big | N9 + early_accel 35 + early_block 35 combined... | 88.2% | 59.9% | 74.0% | 7/10 | 5/10 |

## Ranking by Avg Route Completion

1. **ft_r8_circuit200k_n9_block25**: 87.0% avg route completion
2. **ft_r8_n9_accel_block**: 80.9% avg route completion
3. **ft_r8_circuit200k_n9_accel25**: 76.0% avg route completion
4. **ft_r8_circuit200k_n9_accel_block_big**: 74.0% avg route completion
5. **ft_r8_n9_accel_block_big**: 71.4% avg route completion
6. **ft_r8_n9_accel25**: 70.2% avg route completion
7. **ft_r8_n9_accel35**: 69.4% avg route completion
8. **ft_r8_n9_block25**: 68.9% avg route completion
9. **ft_r8_circuit200k_n9_accel_block**: 64.9% avg route completion
10. **ft_r8_n9_block35**: 57.2% avg route completion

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
