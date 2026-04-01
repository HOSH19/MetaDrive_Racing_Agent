# Reward Weight Ablation Summary (Round 14)

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| ft_r8_500k | Finetune rank8: 500k more on multimap, lr 1e-... | 81.5% | 73.4% | 77.5% | 8/10 | 6/10 |
| ft_r8_1M | Finetune rank8: 1M more on multimap, lr 1e-4 | 81.0% | 49.5% | 65.2% | 8/10 | 3/10 |
| ft_r8_200k_lr1e5 | Finetune rank8: 200k on multimap, lr 1e-5 | 77.6% | 51.4% | 64.5% | 6/10 | 3/10 |
| ft_r8_500k_lr1e5 | Finetune rank8: 500k on multimap, lr 1e-5 | 90.1% | 53.1% | 71.6% | 8/10 | 4/10 |
| ft_r8_circuit_200k | Finetune rank8: 200k on circuit to recover ci... | 77.3% | 47.4% | 62.4% | 6/10 | 3/10 |
| ft_r8_circuit_200k_lr1e5 | Finetune rank8: 200k on circuit, lr 1e-5 | 62.5% | 40.9% | 51.7% | 5/10 | 2/10 |
| ft_r8_lane05_200k | Finetune rank8: lane_keeping 0.05, multimap, ... | 99.4% | 75.5% | 87.5% | 10/10 | 6/10 |

## Ranking by Avg Route Completion

1. **ft_r8_lane05_200k**: 87.5% avg route completion
2. **ft_r8_500k**: 77.5% avg route completion
3. **ft_r8_500k_lr1e5**: 71.6% avg route completion
4. **ft_r8_1M**: 65.2% avg route completion
5. **ft_r8_200k_lr1e5**: 64.5% avg route completion
6. **ft_r8_circuit_200k**: 62.4% avg route completion
7. **ft_r8_circuit_200k_lr1e5**: 51.7% avg route completion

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
