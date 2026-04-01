# Reward Weight Ablation Summary (Round 16)

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| ft_r8_multimap_100k_s020_e05 | Finetune rank8: 100k multimap, speed 0.20, ea... | 76.7% | 59.4% | 68.0% | 6/10 | 3/10 |
| ft_r8_multimap_100k_s035_e10 | Finetune rank8: 100k multimap, speed 0.35, ea... | 81.1% | 50.4% | 65.8% | 8/10 | 3/10 |
| ft_r8_multimap_100k_s050_e15 | Finetune rank8: 100k multimap, speed 0.50, ea... | 59.6% | 66.9% | 63.3% | 4/10 | 5/10 |
| ft_r8_multimap_100k_s040_e05 | Finetune rank8: 100k multimap, speed 0.40, ea... | 97.9% | 65.1% | 81.5% | 9/10 | 5/10 |
| ft_r8_circuit200k_multimap_100k_s020_e05 | Finetune circuit_200k (r8): 100k multimap, sp... | 77.2% | 74.4% | 75.8% | 5/10 | 5/10 |
| ft_r8_circuit200k_multimap_100k_s035_e10 | Finetune circuit_200k (r8): 100k multimap, sp... | 63.7% | 50.1% | 56.9% | 6/10 | 3/10 |
| ft_r8_circuit200k_multimap_100k_s050_e15 | Finetune circuit_200k (r8): 100k multimap, sp... | 96.2% | 42.1% | 69.1% | 7/10 | 3/10 |
| ft_r8_circuit200k_multimap_100k_s040_e05 | Finetune circuit_200k (r8): 100k multimap, sp... | 75.0% | 79.0% | 77.0% | 5/10 | 7/10 |

## Ranking by Avg Route Completion

1. **ft_r8_multimap_100k_s040_e05**: 81.5% avg route completion
2. **ft_r8_circuit200k_multimap_100k_s040_e05**: 77.0% avg route completion
3. **ft_r8_circuit200k_multimap_100k_s020_e05**: 75.8% avg route completion
4. **ft_r8_circuit200k_multimap_100k_s050_e15**: 69.1% avg route completion
5. **ft_r8_multimap_100k_s020_e05**: 68.0% avg route completion
6. **ft_r8_multimap_100k_s035_e10**: 65.8% avg route completion
7. **ft_r8_multimap_100k_s050_e15**: 63.3% avg route completion
8. **ft_r8_circuit200k_multimap_100k_s035_e10**: 56.9% avg route completion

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
