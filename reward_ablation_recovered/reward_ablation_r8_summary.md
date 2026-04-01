# Reward Weight Ablation Summary (Round 8)

**Training:** 500,000 timesteps per config
**Evaluation:** 10 episodes per map

## Results

| Config | Description | Circuit | Hairpin | Avg Route | Arrive (C) | Arrive (H) |
|--------|-------------|---------|---------|-----------|------------|------------|
| n8_baseline | Round8: Naked PPO baseline (default rewards, ... | 90.1% | 78.9% | 84.5% | 9/10 | 7/10 |
| n8_speed_001 | Round8: Low speed weight (speed_coef 0.01) | 98.5% | 82.4% | 90.5% | 9/10 | 8/10 |
| n8_speed_004 | Round8: High speed weight (speed_coef 0.04) | 70.4% | 66.4% | 68.4% | 6/10 | 5/10 |
| n8_speed_006 | Round8: Very high speed weight (speed_coef 0.... | 85.9% | 75.6% | 80.8% | 7/10 | 7/10 |
| n8_lane_01 | Round8: Low lane centering (lane_keeping_coef... | 90.0% | 28.4% | 59.2% | 8/10 | 1/10 |
| n8_lane_02 | Round8: Medium lane centering (lane_keeping_c... | 81.0% | 78.8% | 79.9% | 8/10 | 7/10 |
| n8_lane_05 | Round8: High lane centering (lane_keeping_coe... | 90.5% | 53.4% | 72.0% | 9/10 | 4/10 |
| n8_nsteps_256 | Round8: Small rollout (n_steps 256) | 93.6% | 61.1% | 77.3% | 8/10 | 5/10 |
| n8_nsteps_1024 | Round8: Large rollout (n_steps 1024) | 95.2% | 72.8% | 84.0% | 9/10 | 6/10 |
| n8_nsteps_2048 | Round8: Very large rollout (n_steps 2048) | 90.0% | 43.0% | 66.5% | 9/10 | 3/10 |

## Ranking by Avg Route Completion

1. **n8_speed_001**: 90.5% avg route completion
2. **n8_baseline**: 84.5% avg route completion
3. **n8_nsteps_1024**: 84.0% avg route completion
4. **n8_speed_006**: 80.8% avg route completion
5. **n8_lane_02**: 79.9% avg route completion
6. **n8_nsteps_256**: 77.3% avg route completion
7. **n8_lane_05**: 72.0% avg route completion
8. **n8_speed_004**: 68.4% avg route completion
9. **n8_nsteps_2048**: 66.5% avg route completion
10. **n8_lane_01**: 59.2% avg route completion

## Key Parameters Ablated

- **speed_coef**: weight on speed reward (default 0.02)
- **lane_keeping_coef**: bonus for lane centering (default 0)
- **n_steps**: PPO rollout steps per env (default 512 for small-arch)