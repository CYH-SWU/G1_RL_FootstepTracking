"""World-model supervision callback for alternating world-model / policy updates.

On every rollout end the callback:

1. Pulls the transitions accumulated by :class:`WorldModelVecWrapper`.
2. Supervises the world model (next-state MSE) for a few epochs with truncated
   backpropagation-through-time.
3. Syncs the updated world-model weights to any additional wrappers (e.g. the
   evaluation environment).

The PPO policy update then runs afterwards (the PPO loss does not reference
world-model parameters), so the world model is effectively frozen during the
policy update, matching the intended alternation: supervise world model ->
reinforce policy -> repeat.
"""

import numpy as np
import torch
import torch.nn.functional as functional
from stable_baselines3.common.callbacks import BaseCallback


class WorldModelCallback(BaseCallback):
    """Supervised world-model training hook for on-policy training loops."""

    def __init__(
        self,
        world_model,
        transitions_fn,
        n_envs: int,
        lr: float = 1e-3,
        epochs: int = 5,
        chunk_len: int = 64,
        grad_clip: float = 1.0,
        sync_targets=None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.world_model = world_model
        self.transitions_fn = transitions_fn
        self.n_envs = n_envs
        self.lr = lr
        self.epochs = epochs
        self.chunk_len = chunk_len
        self.grad_clip = grad_clip
        self.sync_targets = list(sync_targets) if sync_targets else []

        self.optimizer = torch.optim.Adam(self.world_model.parameters(), lr=lr)
        self.device = next(self.world_model.parameters()).device

    def _on_step(self):
        # World-model supervision happens at rollout end; nothing to do per step.
        return True

    def _on_rollout_end(self):
        transitions = self.transitions_fn()
        if not transitions:
            return True

        n = len(transitions)
        # Transitions are appended env-by-env each step; trim to a full multiple.
        if n % self.n_envs != 0:
            n = (n // self.n_envs) * self.n_envs
            transitions = transitions[:n]
        if n == 0:
            return True

        t_steps = n // self.n_envs

        s = np.stack([t[0] for t in transitions]).reshape(t_steps, self.n_envs, -1).transpose(1, 0, 2)
        a = np.stack([t[1] for t in transitions]).reshape(t_steps, self.n_envs, -1).transpose(1, 0, 2)
        s_next = np.stack([t[2] for t in transitions]).reshape(t_steps, self.n_envs, -1).transpose(1, 0, 2)
        done = np.stack([t[3] for t in transitions]).reshape(t_steps, self.n_envs).transpose(1, 0)

        loss = self._train(s, a, s_next, done)

        self.logger.record("world_model/loss", loss)
        if self.verbose > 0:
            print(f"[world model] next-state MSE = {loss:.6f}")

        # Sync updated weights to additional wrappers (e.g. eval environment).
        state_dict = {k: v.detach().cpu() for k, v in self.world_model.state_dict().items()}
        for target in self.sync_targets:
            target.world_model.load_state_dict(state_dict)

        return True

    def _train(self, s, a, s_next, done):
        """Truncated-BPTT supervised training of the world model.

        Args:
            s: ``[n_envs, T, state_dim]``
            a: ``[n_envs, T, action_dim]``
            s_next: ``[n_envs, T, state_dim]``
            done: ``[n_envs, T]`` (bool)
        """
        x = torch.from_numpy(np.concatenate([s, a], axis=-1).astype(np.float32)).to(self.device)
        target = torch.from_numpy(s_next.astype(np.float32)).to(self.device)
        done_t = torch.from_numpy(done.astype(np.float32)).to(self.device)

        n_envs, t_steps, _ = x.shape
        total = 0.0
        for _ in range(self.epochs):
            h = torch.zeros(1, n_envs, self.world_model.hidden_dim, device=self.device)
            epoch_loss = 0.0
            for t0 in range(0, t_steps, self.chunk_len):
                t1 = min(t0 + self.chunk_len, t_steps)
                # Reset hidden state at episode boundaries between chunks.
                if t0 > 0:
                    reset_mask = done_t[:, t0 - 1] > 0
                    h[:, reset_mask] = 0.0
                pred, h_new = self.world_model.forward_seq(x[:, t0:t1], h)
                loss = functional.mse_loss(pred, target[:, t0:t1])
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), self.grad_clip)
                self.optimizer.step()
                h = h_new.detach()
                epoch_loss += loss.item() * (t1 - t0)
            total += epoch_loss / t_steps
        return total / self.epochs
