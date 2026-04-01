"""
Racing environment wrapper for single-agent training.

Wraps MetaDrive's MultiAgentRacingEnv into a standard gymnasium.Env interface.
Supports training with configurable opponent policies including self-play.
"""

import gymnasium
import numpy as np
from metadrive.envs.marl_envs.marl_racing_env import MultiAgentRacingEnv


def random_opponent(obs, agent_id):
    return np.random.uniform(-1, 1, size=(2,)).astype(np.float32)


def aggressive_opponent(obs, agent_id):
    return np.array([0.0, 1.0], dtype=np.float32)


def still_opponent(obs, agent_id):
    return np.array([0.0, 0.0], dtype=np.float32)


def _mixed_opponent(obs, agent_id):
    """Curriculum: randomly sample from random, aggressive, still each step."""
    policy = np.random.choice([random_opponent, aggressive_opponent, still_opponent])
    return policy(obs, agent_id)


OPPONENT_POLICIES = {
    "random": random_opponent,
    "aggressive": aggressive_opponent,
    "still": still_opponent,
    "mixed": _mixed_opponent,
}

# Default reward config: tuned so mean_reward correlates with completion
DEFAULT_REWARD_CONFIG = {
    "route_completion_coef": 20.0,
    "survival_bonus": 0.01,
    "speed_coef": 0.02,  # Reduced from 0.04 to avoid over-emphasizing speed
    "speed_gate_by_completion": True,  # Only reward speed when making progress
    "arrival_bonus": 80.0,  # Increased from 50 so completion dominates
    "early_bonus_max": 5.0,
    "crash_penalty": 20.0,  # Increased from 8 so non-completion is clearly worse
    "crash_penalty_scale_by_completion": False,  # If True: penalty *= (1 - completion)
    # Corner/lane keeping (0 = disabled)
    "lane_keeping_coef": 0.0,  # Bonus for staying in lane center (min dist to sides)
    "speed_scale_by_lane_safety": False,  # If True, reduce speed reward when close to boundaries
    "step_penalty": 0.0,  # Per-step penalty to encourage faster lap completion (RACER)
    # Start boost, acceleration, speed threshold (0 = disabled)
    "start_boost_coef": 0.0,  # Extra speed reward at start of circuit
    "start_boost_window": 0.05,  # Apply when route_completion < this (e.g. first 5%)
    "accel_coef": 0.0,  # Bonus for positive acceleration (speed increase)
    "speed_threshold_kmh": 0.0,  # Bonus when speed > this (0 = disabled)
    "speed_threshold_coef": 0.0,  # Bonus = coef * max(0, speed - threshold) / 80
    # Lead bonus: reward for being ahead of opponents (0 = disabled)
    "lead_bonus_coef": 0.0,  # Bonus when ego completion > max opponent completion
    "lead_bonus_window": 0.15,  # Only apply when route_completion < this (initial stages)
    "lead_bonus_steps": 0,  # If > 0, also require _step_count < this (e.g. 20 = first 2s at 10Hz)
    "overtake_bonus": 0.0,  # One-time bonus when crossing from behind to ahead of an opponent
    # Same-lane lead: reward for being in same lane AND in front (blocking/defending tactic)
    "same_lane_lead_coef": 0.0,  # Bonus per opponent when ego is same lane and ahead
    "same_lane_lead_steps": 0,  # If > 0, only apply when _step_count < this (e.g. 20 = first 2s)
    # Defend beside: reward when opponent is beside (different lane, similar progress) and we're ahead
    "defend_beside_coef": 0.0,  # Bonus per opponent when beside and ego ahead (defending pass)
    "defend_beside_proximity": 0.04,  # Max |completion diff| to count as "beside" (e.g. 0.04 = 4%)
    # 1v1: continuous lead and pull-away
    "lead_continuous_coef": 0.0,  # Per-step bonus when ahead of opponent (whole race)
    "pull_away_coef": 0.0,  # Bonus when lead margin is increasing (extending the gap)
    # Corner/exit (from BEV overtake analysis)
    "exit_accel_coef": 0.0,  # Extra accel bonus when speed < threshold (corner exit)
    "exit_accel_speed_threshold": 25.0,  # km/h
    "same_lane_lead_continuous_coef": 0.0,  # Same lane + ahead, whole race (blocking)
    "corner_overtake_bonus": 0.0,  # Extra when overtake in corner (speed < 50 or near edge)
    # First 0.5s: overtake + cut into lane to block
    "early_overtake_bonus": 0.0,  # Extra when overtake in first 0.5s (~5 steps)
    "early_block_coef": 0.0,  # Per-step bonus when ahead + same lane in first 0.5s
    "early_block_steps": 5,  # Steps for "early" window (0.5s at 10Hz)
    "early_accel_coef": 0.0,  # Extra accel bonus in first 0.5s (step on gas at start)
    # Push opponent to wall (reward when opponent is near wall and we're beside them at start)
    "push_to_wall_coef": 0.0,  # Bonus when opponent near wall + we beside (pushed them)
    "push_to_wall_steps": 20,  # Only in first N steps (e.g. 20 = 2s at 10Hz)
    "push_to_wall_proximity": 0.04,  # Max |completion diff| to count as "beside"
    "push_to_wall_dist_threshold": 0.8,  # Opponent dist to wall < this = "near wall" (meters)
    # Corner: reward maintaining speed in corners (inside line enables this)
    "corner_speed_coef": 0.0,  # Extra speed reward when in corner (speed < threshold)
    "corner_speed_threshold": 50.0,  # km/h below which = "in corner"
}


class SelfPlayOpponent:
    """Opponent that uses a copy of the training policy (loaded from checkpoint)."""

    def __init__(self, model_path=None):
        self.model = None
        if model_path:
            self.load(model_path)

    def load(self, model_path):
        import torch
        self.model = torch.load(model_path, map_location="cpu", weights_only=False)
        self.model.eval()

    def __call__(self, obs, agent_id):
        if self.model is None:
            return aggressive_opponent(obs, agent_id)
        import torch
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            action = self.model(obs_t).squeeze(0).numpy()
        return np.clip(action, -1.0, 1.0)


class RacingEnv(gymnasium.Env):
    """
    Single-agent wrapper around MultiAgentRacingEnv.

    Supports curriculum learning by adjusting opponent count and policies.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        num_agents=2,
        opponent_policy="aggressive",
        extra_config=None,
        render_mode=None,
    ):
        super().__init__()

        config = {
            "num_agents": num_agents,
            "use_render": render_mode == "human",
            "crash_done": False,
            "crash_vehicle_done": False,
            "out_of_road_done": True,
            "allow_respawn": False,
            "horizon": 3000,
            "map_config": {
                "lane_num": max(2, num_agents),
                "exit_length": 20,
                "bottle_lane_num": max(4, num_agents),
                "neck_lane_num": 1,
                "neck_length": 20,
            },
        }
        # Reward config: merge with defaults (extra_config can override)
        self._reward_config = dict(DEFAULT_REWARD_CONFIG)
        if extra_config:
            reward_cfg = extra_config.get("reward_config")
            if reward_cfg is None and any(k in extra_config for k in DEFAULT_REWARD_CONFIG):
                # Backward compat: extra_config is the reward config (e.g. train_td3)
                reward_cfg = {k: v for k, v in extra_config.items() if k in DEFAULT_REWARD_CONFIG}
            if reward_cfg:
                self._reward_config.update(reward_cfg)
            env_config = {
                k: v for k, v in extra_config.items()
                if k not in ("reward_config", "map_name") and k not in DEFAULT_REWARD_CONFIG
            }
            if env_config:
                config.update(env_config)

        self.env = MultiAgentRacingEnv(config)
        self.num_agents = num_agents
        self.ego_id = "agent0"

        if isinstance(opponent_policy, str):
            self._opponent_fn = OPPONENT_POLICIES[opponent_policy]
        else:
            self._opponent_fn = opponent_policy

        # Get spaces
        temp_obs, _ = self.env.reset()
        sample_id = list(temp_obs.keys())[0]
        self.observation_space = self.env.observation_space[sample_id]
        self.action_space = self.env.action_space[sample_id]
        self._last_ego_obs = temp_obs.get(self.ego_id, np.zeros(self.observation_space.shape))
        self._opponent_obs = {k: v for k, v in temp_obs.items() if k != self.ego_id}
        self.env.close()
        self.env = MultiAgentRacingEnv(config)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.env.config["start_seed"] = seed
        obs_dict, info_dict = self.env.reset()
        self._last_ego_obs = obs_dict.get(
            self.ego_id, np.zeros(self.observation_space.shape)
        )
        self._opponent_obs = {k: v for k, v in obs_dict.items() if k != self.ego_id}
        self._last_route_completion = 0.0
        self._step_count = 0
        self._last_speed = 0.0
        self._last_max_opp_completion = 0.0
        self._last_lead_margin = 0.0
        ego_info = info_dict.get(self.ego_id, {})
        return self._last_ego_obs.copy(), ego_info

    def step(self, action):
        actions = {}
        for agent_id in list(self.env.agents.keys()):
            if agent_id == self.ego_id:
                actions[agent_id] = action
            else:
                opp_obs = self._opponent_obs.get(agent_id, np.zeros(self.observation_space.shape))
                actions[agent_id] = self._opponent_fn(opp_obs, agent_id)

        obs, rewards, terms, truncs, infos = self.env.step(actions)
        self._opponent_obs = {k: v for k, v in obs.items() if k != self.ego_id}
        self._step_count += 1

        if self.ego_id in obs:
            ego_obs = obs[self.ego_id]
            self._last_ego_obs = ego_obs
        else:
            ego_obs = self._last_ego_obs

        ego_reward = rewards.get(self.ego_id, 0.0)
        ego_terminated = terms.get(self.ego_id, terms.get("__all__", False))
        ego_truncated = truncs.get(self.ego_id, truncs.get("__all__", False))
        ego_info = infos.get(self.ego_id, {})

        # Reward shaping (1-4, 9)
        prev_completion = self._last_route_completion
        curr_completion = ego_info.get("route_completion")
        if curr_completion is None and self.ego_id in self.env.agents:
            curr_completion = self.env.agents[self.ego_id].navigation.route_completion
        curr_completion = curr_completion if curr_completion is not None else 0.0
        self._last_route_completion = curr_completion

        rc = self._reward_config
        # 1. Dense route completion bonus (stronger signal for learning)
        ego_reward += rc["route_completion_coef"] * (curr_completion - prev_completion)
        # 2. Survival bonus
        ego_reward += rc["survival_bonus"]
        # 2b. Lane keeping bonus (helps corner accuracy: reward staying in lane center)
        min_dist_to_side = None
        if self.ego_id in self.env.agents:
            v = self.env.agents[self.ego_id]
            dl = getattr(v, "dist_to_left_side", None)
            dr = getattr(v, "dist_to_right_side", None)
            if dl is not None and dr is not None:
                min_dist_to_side = min(float(dl), float(dr))
                if rc.get("lane_keeping_coef", 0) > 0:
                    # Normalize: ~1.75m from each side = centered in 3.5m lane
                    lane_keeping = min(1.0, min_dist_to_side / 1.75)
                    ego_reward += rc["lane_keeping_coef"] * lane_keeping
        # 3. Speed bonus (normalize by max ~80 km/h); optionally gate by completion
        speed = ego_info.get("speed_km_h")
        if speed is None and self.ego_id in self.env.agents:
            speed = getattr(self.env.agents[self.ego_id], "speed_km_h", 0.0)
        speed = speed if speed is not None else 0.0
        speed_mult = curr_completion if rc.get("speed_gate_by_completion", False) else 1.0
        # Optionally reduce speed reward when close to lane boundaries (encourage braking in corners)
        if rc.get("speed_scale_by_lane_safety", False) and min_dist_to_side is not None:
            speed_mult *= min(1.0, max(0.0, min_dist_to_side) / 1.5)
        ego_reward += rc["speed_coef"] * (speed / 80.0) * speed_mult
        # 3b. Start boost: extra speed reward in first X% of route
        if rc.get("start_boost_coef", 0) > 0 and curr_completion < rc.get("start_boost_window", 0.05):
            ego_reward += rc["start_boost_coef"] * (speed / 80.0)
        # 3c. Acceleration bonus: reward positive speed increase
        accel = max(0.0, speed - self._last_speed)
        if rc.get("accel_coef", 0) > 0:
            ego_reward += rc["accel_coef"] * (accel / 80.0)
        # 3c1. Early acceleration: extra accel bonus in first 0.5s (step on gas at start)
        early_steps = rc.get("early_block_steps", 5)
        if rc.get("early_accel_coef", 0) > 0 and self._step_count < early_steps and accel > 0:
            ego_reward += rc["early_accel_coef"] * (accel / 80.0)
        # 3c2. Exit acceleration: extra bonus when recovering from low speed (corner exit)
        exit_thresh = rc.get("exit_accel_speed_threshold", 25.0)
        if rc.get("exit_accel_coef", 0) > 0 and speed < exit_thresh and accel > 0:
            ego_reward += rc["exit_accel_coef"] * (accel / 80.0)
        # 3c3. Corner speed: extra speed reward when in corner (encourages inside line to carry speed)
        corner_thresh = rc.get("corner_speed_threshold", 50.0)
        if rc.get("corner_speed_coef", 0) > 0 and speed < corner_thresh:
            ego_reward += rc["corner_speed_coef"] * (speed / 80.0)
        # 3d. Speed threshold bonus: reward when speed exceeds threshold
        if rc.get("speed_threshold_coef", 0) > 0 and rc.get("speed_threshold_kmh", 0) > 0:
            excess = max(0.0, speed - rc["speed_threshold_kmh"])
            ego_reward += rc["speed_threshold_coef"] * (excess / 80.0)
        self._last_speed = speed
        # 3e. Lead bonus: reward for being directly in front of opponents at start
        max_opp_completion = 0.0
        opp_completions = {}
        ego_lane = None
        if self.ego_id in self.env.agents:
            ego_vehicle = self.env.agents[self.ego_id]
            ego_lane = getattr(ego_vehicle, "lane", None)
        for aid, agent in self.env.agents.items():
            if aid != self.ego_id and hasattr(agent, "navigation"):
                try:
                    oc = agent.navigation.route_completion
                    oc = float(oc)
                    max_opp_completion = max(max_opp_completion, oc)
                    opp_completions[aid] = (oc, getattr(agent, "lane", None))
                except Exception:
                    pass
        # Apply when: (a) completion window, and (b) step window if lead_bonus_steps set
        in_completion_window = curr_completion < rc.get("lead_bonus_window", 0.15)
        lead_steps = rc.get("lead_bonus_steps", 0)
        in_step_window = self._step_count < lead_steps if lead_steps > 0 else True
        if rc.get("lead_bonus_coef", 0) > 0 and in_completion_window and in_step_window:
            lead_margin = max(0.0, curr_completion - max_opp_completion)
            ego_reward += rc["lead_bonus_coef"] * lead_margin
        # 3e2a. Early block: ahead + same lane in first 0.5s (overtake + cut-in to block)
        early_steps = rc.get("early_block_steps", 5)
        in_early_window = self._step_count < early_steps
        if rc.get("early_block_coef", 0) > 0 and in_early_window and ego_lane is not None:
            for aid, (oc, opp_lane) in opp_completions.items():
                if opp_lane is None:
                    continue
                same_lane = (ego_lane is opp_lane or ego_lane == opp_lane or
                            getattr(ego_lane, "index", None) == getattr(opp_lane, "index", None))
                if same_lane and curr_completion > oc:
                    ego_reward += rc["early_block_coef"]
        # 3e2. Same-lane lead: reward for being in same lane AND in front (blocking tactic)
        same_lane_steps = rc.get("same_lane_lead_steps", 0)
        in_same_lane_window = self._step_count < same_lane_steps if same_lane_steps > 0 else in_step_window
        if rc.get("same_lane_lead_coef", 0) > 0 and in_same_lane_window and ego_lane is not None:
            for aid, (oc, opp_lane) in opp_completions.items():
                if opp_lane is None:
                    continue
                same_lane = (ego_lane is opp_lane or ego_lane == opp_lane or
                            getattr(ego_lane, "index", None) == getattr(opp_lane, "index", None))
                if same_lane and curr_completion > oc:
                    ego_reward += rc["same_lane_lead_coef"]
        # 3e2b. Same-lane lead continuous: same lane + ahead, whole race (blocking after overtake)
        if rc.get("same_lane_lead_continuous_coef", 0) > 0 and ego_lane is not None:
            for aid, (oc, opp_lane) in opp_completions.items():
                if opp_lane is None:
                    continue
                same_lane = (ego_lane is opp_lane or ego_lane == opp_lane or
                            getattr(ego_lane, "index", None) == getattr(opp_lane, "index", None))
                if same_lane and curr_completion > oc:
                    ego_reward += rc["same_lane_lead_continuous_coef"]
        # 3e3. Defend beside: reward when opponent is beside (different lane, similar progress) and we're ahead
        proximity = rc.get("defend_beside_proximity", 0.04)
        if rc.get("defend_beside_coef", 0) > 0 and ego_lane is not None:
            for aid, (oc, opp_lane) in opp_completions.items():
                if opp_lane is None:
                    continue
                same = (ego_lane is opp_lane or ego_lane == opp_lane)
                ei, oi = getattr(ego_lane, "index", None), getattr(opp_lane, "index", None)
                if not same and ei is not None and oi is not None:
                    same = (ei == oi)
                beside = abs(curr_completion - oc) < proximity and not same
                if beside and curr_completion > oc:
                    ego_reward += rc["defend_beside_coef"]
        # 3e3b. Push to wall: reward when opponent is near wall and we're beside them (at start)
        push_steps = rc.get("push_to_wall_steps", 20)
        push_proximity = rc.get("push_to_wall_proximity", 0.04)
        push_dist_thresh = rc.get("push_to_wall_dist_threshold", 0.8)
        if rc.get("push_to_wall_coef", 0) > 0 and self._step_count < push_steps:
            for aid, agent in self.env.agents.items():
                if aid == self.ego_id:
                    continue
                try:
                    oc = opp_completions.get(aid, (0.0, None))[0]
                    beside = abs(curr_completion - oc) < push_proximity
                    if not beside:
                        continue
                    dl = getattr(agent, "dist_to_left_side", None)
                    dr = getattr(agent, "dist_to_right_side", None)
                    if dl is not None and dr is not None:
                        opp_min_dist = min(float(dl), float(dr))
                        if opp_min_dist < push_dist_thresh:
                            ego_reward += rc["push_to_wall_coef"]
                except Exception:
                    pass
        # 3e4. Lead continuous: per-step bonus when ahead (1v1, whole race)
        if rc.get("lead_continuous_coef", 0) > 0 and curr_completion > max_opp_completion:
            ego_reward += rc["lead_continuous_coef"]
        # 3e5. Pull-away: bonus when lead margin is increasing (extending the gap)
        lead_margin = max(0.0, curr_completion - max_opp_completion)
        if rc.get("pull_away_coef", 0) > 0 and lead_margin > self._last_lead_margin:
            ego_reward += rc["pull_away_coef"] * (lead_margin - self._last_lead_margin)
        self._last_lead_margin = lead_margin
        # 3f. Overtake event bonus: one-time reward when crossing from behind to ahead
        if (rc.get("overtake_bonus", 0) > 0 or rc.get("corner_overtake_bonus", 0) > 0 or
                rc.get("early_overtake_bonus", 0) > 0) and self._step_count > 0:
            was_behind = self._last_max_opp_completion > self._last_route_completion
            now_ahead = curr_completion > max_opp_completion
            if was_behind and now_ahead:
                ego_reward += rc.get("overtake_bonus", 0)
                # Early overtake: extra when overtake in first 0.5s
                if rc.get("early_overtake_bonus", 0) > 0 and in_early_window:
                    ego_reward += rc["early_overtake_bonus"]
                # Corner overtake: extra when overtake in corner (speed < 50 or near lane edge)
                in_corner = (
                    speed < 50.0 or
                    (min_dist_to_side is not None and min_dist_to_side < 1.5)
                )
                if rc.get("corner_overtake_bonus", 0) > 0 and in_corner:
                    ego_reward += rc["corner_overtake_bonus"]
        self._last_max_opp_completion = max_opp_completion
        # 4. Arrival bonus: large fixed bonus + early-finish bonus
        if ego_info.get("arrive_dest", False):
            horizon = self.env.config.get("horizon", 3000)
            early_bonus = rc["early_bonus_max"] * (1.0 - self._step_count / horizon)
            ego_reward += rc["arrival_bonus"] + max(0.0, early_bonus)

        # 5b. Step penalty (encourage faster laps; RACER)
        ego_reward -= rc.get("step_penalty", 0.0)

        # 5. Crash/early-termination penalty (didn't finish, episode ended)
        if (ego_terminated or ego_truncated) and curr_completion < 0.99:
            penalty = rc["crash_penalty"]
            if rc.get("crash_penalty_scale_by_completion", False):
                # Softer penalty when "almost there": crash at 90% = 10% of penalty
                penalty *= (1.0 - curr_completion)
            ego_reward -= penalty

        ego_info["route_completion"] = curr_completion
        return ego_obs.copy(), float(ego_reward), bool(ego_terminated), bool(ego_truncated), ego_info

    def set_opponent_policy(self, policy):
        """Update the opponent policy (e.g., for self-play curriculum).

        Args:
            policy: Either a string name ("random", "aggressive", "still")
                    or a callable with signature (obs, agent_id) -> action.
        """
        if isinstance(policy, str):
            self._opponent_fn = OPPONENT_POLICIES[policy]
        else:
            self._opponent_fn = policy

    def render(self):
        pass

    def close(self):
        self.env.close()


def make_racing_env(rank=0, num_agents=2, opponent_policy="aggressive", extra_config=None, map_name=None):
    """Create a racing env factory. Use map_name or extra_config['map_name'] for multi-map training."""
    from racing_maps import set_racing_map, RACING_MAPS

    def _init():
        map_to_use = map_name
        if map_to_use is None and extra_config:
            map_to_use = extra_config.get("map_name")
        if map_to_use == "random":
            map_to_use = np.random.choice(list(RACING_MAPS.keys()))
        if map_to_use:
            set_racing_map(map_to_use)
        env = RacingEnv(
            num_agents=num_agents,
            opponent_policy=opponent_policy,
            extra_config=extra_config,
        )
        return env
    return _init
