# Reward Weight Ablation Summary

**Training:** 300,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| reward_arrival120 | Higher arrival bonus: 120 | 77.0% | 62.8% | 69.9% | 7/10 | 5/10 |
| reward_arrival50 | Lower arrival bonus: 50 | 95.3% | 73.4% | 84.4% | 9/10 | 7/10 |
| reward_speed_high | Higher speed coef: 0.04 | 97.7% | 76.4% | 87.0% | 9/10 | 7/10 |
| reward_speed_low | Lower speed coef: 0.01 | 61.0% | 32.2% | 46.6% | 4/10 | 1/10 |
| reward_no_gate | Speed not gated by completion | 90.3% | 64.9% | 77.6% | 9/10 | 6/10 |
| reward_route40 | Higher route completion coef: 40 | 85.9% | 62.5% | 74.2% | 8/10 | 5/10 |

## Ranking by Avg Route Completion

1. **reward_speed_high**: 87.0% avg route completion
2. **reward_arrival50**: 84.4% avg route completion
3. **reward_no_gate**: 77.6% avg route completion
4. **reward_route40**: 74.2% avg route completion
5. **reward_arrival120**: 69.9% avg route completion
6. **reward_speed_low**: 46.6% avg route completion

## Key Parameters Ablated

- **crash_penalty**: penalty for early termination (default 20)
- **arrival_bonus**: bonus for finishing (default 80)
- **speed_coef**: weight on speed reward (default 0.02)
- **speed_gate_by_completion**: only reward speed when making progress (default True)
- **route_completion_coef**: weight on route completion delta (default 20)