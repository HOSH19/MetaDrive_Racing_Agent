# Reward Weight Ablation Summary (Round 29)

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| past_agents/ft_r8_n9_plus_early_accel | N9+early_accel (base, rank 10) | 79.0% | 66.5% | 72.8% | 6/10 | 5/10 |
| past_agents/ft_r8_n9_plus_early_block | N9+early_block (base, rank 10) | 89.9% | 41.3% | 65.6% | 9/10 | 3/10 |
| past_agents/ft_r8_n9_accel_block | N9+accel_block (base, rank 11) | 78.8% | 64.8% | 71.8% | 7/10 | 5/10 |
| past_agents/ft_r8_n9_accel_block_big | N9+accel_block_big (base, rank 12) | 78.1% | 62.5% | 70.3% | 6/10 | 3/10 |

## Ranking by Avg Route Completion

1. **past_agents/ft_r8_n9_plus_early_accel**: 72.8% avg route completion
2. **past_agents/ft_r8_n9_accel_block**: 71.8% avg route completion
3. **past_agents/ft_r8_n9_accel_block_big**: 70.3% avg route completion
4. **past_agents/ft_r8_n9_plus_early_block**: 65.6% avg route completion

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
