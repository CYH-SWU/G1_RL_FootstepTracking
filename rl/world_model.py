"""World model (RNN dynamics) and its VecEnv wrapper for G1 footstep tracking.

Architecture inspired by the "World Models" paper (Ha & Schmidhuber, 2018),
adapted to low-dimensional vector observations (no VAE is needed because the
observation is already a compact 99-dim vector):

- :class:`WorldModelRNN`: GRU dynamics model
      (s_t, a_t, h_{t-1}) -> (s_hat_{t+1}, h_t)
- :class:`WorldModelVecWrapper`: maintains one recurrent hidden state ``h`` per
  environment, advances it with the world model on every step, and appends the
  current ``h_{t-1}`` to the observation dict so the control policy can
  condition on it. It also accumulates raw (s_t, a_t, s_{t+1}, done)
  transitions used for supervised world-model training.

The wrapper lives *outside* ``VecNormalize`` (and inside the trainer process),
so the world model operates on the exact normalized observations that the
rollout buffer stores. This keeps rollout-time ``h`` and supervised-training
data consistent without any cross-process weight synchronisation.
"""

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces

from stable_baselines3.common.vec_env import VecEnvWrapper


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class WorldModelRNN(nn.Module):
    """GRU-based one-step dynamics model.

    Given a concatenated state-action input and a recurrent hidden state, it
    predicts the next state and returns the updated hidden state.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        self.gru = nn.GRU(state_dim + action_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, state_dim)

        # Weight initialization.
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param, gain=1.0)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.constant_(self.head.bias, 0.0)

    def forward_seq(self, x: torch.Tensor, h: torch.Tensor):
        """Forward a sequence.

        Args:
            x: ``[batch, seq, state_dim + action_dim]``.
            h: ``[1, batch, hidden_dim]``.

        Returns:
            ``(pred, h_new)`` where ``pred`` is ``[batch, seq, state_dim]`` and
            ``h_new`` is ``[1, batch, hidden_dim]``.
        """
        out, h_new = self.gru(x, h)
        pred = self.head(out)
        return pred, h_new

    def step(self, x_t: torch.Tensor, h: torch.Tensor):
        """Single-step forward.

        Args:
            x_t: ``[batch, state_dim + action_dim]``.
            h: ``[1, batch, hidden_dim]``.

        Returns:
            ``(pred, h_new)`` with ``pred`` of shape ``[batch, state_dim]``.
        """
        out, h_new = self.gru(x_t.unsqueeze(1), h)
        pred = self.head(out.squeeze(1))
        return pred, h_new

    @torch.no_grad()
    def step_batch_np(self, s: np.ndarray, a: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Numpy batched single-step forward; returns the new hidden state.

        Args:
            s: ``[n_envs, state_dim]``.
            a: ``[n_envs, action_dim]``.
            h: ``[n_envs, hidden_dim]``.

        Returns:
            ``h_new`` of shape ``[n_envs, hidden_dim]`` (numpy, on CPU).
        """
        device = next(self.parameters()).device
        x = torch.from_numpy(np.concatenate([s, a], axis=-1).astype(np.float32)).to(device)
        h_t = torch.from_numpy(h.astype(np.float32)).unsqueeze(0).to(device)
        _, h_new = self.gru(x.unsqueeze(1), h_t)
        return h_new.squeeze(0).cpu().numpy()


class WorldModelVecWrapper(VecEnvWrapper):
    """Append the recurrent world-model state ``h`` to vectorized observations.

    On each step the wrapper advances the world model
    ``(s_t, a_t, h_{t-1}) -> h_t`` and returns ``h_t`` together with the next
    observation. The policy therefore sees ``h_t`` (its ``h_{t-1}``) when
    deciding ``a_{t+1}``. Transitions are buffered for supervised training.
    """

    def __init__(self, venv, hidden_dim: int = 256, world_model=None, reset_hidden_on_reset: bool = True):
        obs_space = venv.observation_space
        if not isinstance(obs_space, spaces.Dict):
            raise TypeError("WorldModelVecWrapper requires a Dict observation space")
        if "actor_obs" not in obs_space.spaces or "critic_obs" not in obs_space.spaces:
            raise KeyError("WorldModelVecWrapper expects 'actor_obs' and 'critic_obs' keys")

        state_dim = int(obs_space["actor_obs"].shape[0] + obs_space["critic_obs"].shape[0])
        action_dim = int(venv.action_space.shape[0])
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.reset_hidden_on_reset = reset_hidden_on_reset

        if world_model is not None:
            self.world_model = world_model
        else:
            self.world_model = WorldModelRNN(state_dim, action_dim, hidden_dim).to(_default_device())

        observation_space = spaces.Dict(
            {
                **obs_space.spaces,
                "h": spaces.Box(-np.inf, np.inf, (hidden_dim,), dtype=np.float32),
            }
        )
        super().__init__(venv, observation_space=observation_space)

        self.h = np.zeros((self.num_envs, hidden_dim), dtype=np.float32)
        self.last_s = np.zeros((self.num_envs, state_dim), dtype=np.float32)
        self._last_actions = np.zeros((self.num_envs, action_dim), dtype=np.float32)
        self.transitions: list = []  # each entry: (s, a, s_next, done)

    def _s_vec(self, obs):
        return np.concatenate([obs["actor_obs"], obs["critic_obs"]], axis=-1).astype(np.float32)

    def _with_h(self, obs):
        out = {k: v for k, v in obs.items()}
        out["h"] = self.h.astype(np.float32).copy()
        return out

    def reset(self):
        obs = self.venv.reset()
        if self.reset_hidden_on_reset:
            self.h = np.zeros((self.num_envs, self.hidden_dim), dtype=np.float32)
        self.last_s = self._s_vec(obs)
        self._last_actions = np.zeros_like(self._last_actions)
        return self._with_h(obs)

    def step_async(self, actions):
        self._last_actions = np.asarray(actions)
        return self.venv.step_async(actions)

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        s_next = self._s_vec(obs)

        # Advance the world model using the previous state, action and hidden state.
        h_new = self.world_model.step_batch_np(self.last_s, self._last_actions, self.h)

        # Accumulate supervised-learning transitions.
        for i in range(self.num_envs):
            self.transitions.append(
                (self.last_s[i].copy(), self._last_actions[i].copy(), s_next[i].copy(), bool(dones[i]))
            )

        # Reset the hidden state for environments that just terminated (their
        # observation is already reset by the underlying VecEnv).
        self.h = h_new
        self.h[np.asarray(dones, dtype=bool)] = 0.0
        self.last_s = s_next

        return self._with_h(obs), rewards, dones, infos

    def pop_transitions(self):
        """Return and clear the accumulated ``(s, a, s_next, done)`` transitions."""
        data = self.transitions
        self.transitions = []
        return data
