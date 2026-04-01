# Reward Weight Ablation Summary (Round 15)

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| ft_r8_circuit_200k_lane02 | Finetune rank8: 200k circuit, lane_keeping 0.... | 79.5% | 28.0% | 53.8% | 6/10 | 1/10 |
| ft_r8_circuit_200k_lane05 | Finetune rank8: 200k circuit, lane_keeping 0.... | 45.0% | 36.9% | 40.9% | 4/10 | 2/10 |
| ft_r8_multimap_200k | Finetune rank8: 200k on multimap, lr 1e-4 | 75.5% | 61.6% | 68.5% | 6/10 | 4/10 |
| ft_r8_hairpin_200k | Finetune rank8: 200k on hairpin | 71.6% | 31.5% | 51.5% | 7/10 | 0/10 |
| ft_r8_circuit200k_circuit_200k | Finetune circuit_200k (r8): 200k more on circ... | 71.6% | 51.0% | 61.3% | 6/10 | 4/10 |
| ft_r8_circuit200k_multimap_200k | Finetune circuit_200k (r8): 200k on multimap | 90.3% | 68.1% | 79.2% | 9/10 | 6/10 |
| ft_r8_circuit200k_circuit_200k_lane02 | Finetune circuit_200k (r8): 200k more circuit... | 72.0% | 51.2% | 61.6% | 6/10 | 3/10 |
| ft_r8_circuit200k_circuit_200k_lane05 | Finetune circuit_200k (r8): 200k more circuit... | 76.8% | 38.8% | 57.8% | 6/10 | 2/10 |
| ft_r8_circuit200k_hairpin_200k | Finetune circuit_200k (r8): 200k on hairpin | 87.1% | 74.2% | 80.6% | 7/10 | 7/10 |

## Ranking by Avg Route Completion

1. **ft_r8_circuit200k_hairpin_200k**: 80.6% avg route completion
2. **ft_r8_circuit200k_multimap_200k**: 79.2% avg route completion
3. **ft_r8_multimap_200k**: 68.5% avg route completion
4. **ft_r8_circuit200k_circuit_200k_lane02**: 61.6% avg route completion
5. **ft_r8_circuit200k_circuit_200k**: 61.3% avg route completion
6. **ft_r8_circuit200k_circuit_200k_lane05**: 57.8% avg route completion
7. **ft_r8_circuit_200k_lane02**: 53.8% avg route completion
8. **ft_r8_hairpin_200k**: 51.5% avg route completion
9. **ft_r8_circuit_200k_lane05**: 40.9% avg route completion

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
