"""Example trained racing agent."""

import os
import numpy as np
import torch
import torch.nn as nn


class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_sizes):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.Tanh())
            in_dim = h
        self.features = nn.Sequential(*layers)
        self.action_mean = nn.Linear(in_dim, action_dim)

    def forward(self, obs):
        x = self.features(obs)
        return self.action_mean(x)


class Policy:
    CREATOR_NAME = "HO SHU HAN"
    CREATOR_UID = "706605995"

    def __init__(self):
        model_path = os.path.join(os.path.dirname(__file__), "model.pt")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        self.obs_dim = checkpoint["obs_dim"]
        self.action_dim = checkpoint["action_dim"]
        hidden_sizes = checkpoint["hidden_sizes"]

        self.model = PolicyNetwork(self.obs_dim, self.action_dim, hidden_sizes)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        # Observation normalization (from VecNormalize)
        self._obs_mean = checkpoint.get("obs_rms_mean")
        self._obs_var = checkpoint.get("obs_rms_var")
        self._obs_eps = 1e-8

    def reset(self):
        pass

    def _normalize_obs(self, obs):
        if self._obs_mean is None:
            return obs
        return (obs - self._obs_mean) / np.sqrt(self._obs_var + self._obs_eps)

    @torch.no_grad()
    def __call__(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        obs = self._normalize_obs(obs)
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
        action = self.model(obs_tensor).squeeze(0).numpy()
        return np.clip(action, -1.0, 1.0)
