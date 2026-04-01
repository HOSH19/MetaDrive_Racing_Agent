# Reward Weight Ablation Summary (Round 23)

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| ft_r8_competitive_block | Finetune rank8: competitive racing (cut-in bl... | 62.8% | 69.5% | 66.2% | 5/10 | 6/10 |
| ft_r8_circuit200k_competitive_block | Finetune circuit200k (r8): competitive racing... | 81.4% | 50.7% | 66.0% | 8/10 | 4/10 |

## Ranking by Avg Route Completion

1. **ft_r8_competitive_block**: 66.2% avg route completion
2. **ft_r8_circuit200k_competitive_block**: 66.0% avg route completion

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
