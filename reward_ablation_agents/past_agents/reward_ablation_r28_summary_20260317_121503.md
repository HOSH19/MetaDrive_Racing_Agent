# Reward Weight Ablation Summary (Round 28)

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| ft_r8_n9_plus_early_accel_200k_more | Rank 10: N9+early_accel + 200k more | 90.0% | 58.9% | 74.5% | 9/10 | 5/10 |
| ft_r8_n9_plus_early_block_200k_more | Rank 10: N9+early_block + 200k more | 72.3% | 57.2% | 64.7% | 5/10 | 5/10 |
| ft_r8_n9_accel_block_200k_more | Rank 11: N9+accel_block + 200k more | 90.3% | 73.2% | 81.7% | 9/10 | 6/10 |
| ft_r8_n9_accel_block_big_200k_more | Rank 12: N9+accel_block_big + 200k more | 91.0% | 73.8% | 82.4% | 8/10 | 7/10 |

## Ranking by Avg Route Completion

1. **ft_r8_n9_accel_block_big_200k_more**: 82.4% avg route completion
2. **ft_r8_n9_accel_block_200k_more**: 81.7% avg route completion
3. **ft_r8_n9_plus_early_accel_200k_more**: 74.5% avg route completion
4. **ft_r8_n9_plus_early_block_200k_more**: 64.7% avg route completion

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
