import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_trajectories(data):
    obs = data["obs"]
    act = data["act"].astype(np.int64).reshape(-1)
    rew = data["rew"].astype(np.float32).reshape(-1)
    term = data["term"].astype(bool).reshape(-1)

    trajectories = []
    start = 0
    for i, done in enumerate(term):
        if done:
            states = obs[start:i + 1]
            actions = act[start:i + 1]
            rewards = rew[start:i + 1]
            rtg = rewards[::-1].cumsum()[::-1]
            trajectories.append(
                {
                    "states": states.astype(np.float32),
                    "actions": actions.astype(np.int64),
                    "rtg": rtg.astype(np.float32),
                }
            )
            start = i + 1

    if start < len(term):
        states = obs[start:]
        actions = act[start:]
        rewards = rew[start:]
        rtg = rewards[::-1].cumsum()[::-1]
        trajectories.append(
            {
                "states": states.astype(np.float32),
                "actions": actions.astype(np.int64),
                "rtg": rtg.astype(np.float32),
            }
        )

    return trajectories


class _DTNet(nn.Module):
    def __init__(self, state_dim, action_size, context_len, hidden_size=128, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.context_len = context_len
        self.hidden_size = hidden_size

        self.state_proj = nn.Linear(state_dim, hidden_size)
        self.rtg_proj = nn.Linear(1, hidden_size)
        self.action_emb = nn.Embedding(action_size + 1, hidden_size)
        self.time_emb = nn.Embedding(context_len, hidden_size)
        self.input_ln = nn.LayerNorm(hidden_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=n_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(hidden_size, action_size)

    def forward(self, states, rtg, prev_actions, padding_mask):
        bsz, seq_len, _ = states.shape
        times = torch.arange(seq_len, device=states.device).unsqueeze(0).repeat(bsz, 1)

        x = (
            self.state_proj(states)
            + self.rtg_proj(rtg)
            + self.action_emb(prev_actions)
            + self.time_emb(times)
        )
        x = self.input_ln(x)

        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=states.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.encoder(x, mask=causal_mask, src_key_padding_mask=~padding_mask)
        return self.head(x)


@dataclass
class _Batch:
    states: torch.Tensor
    actions: torch.Tensor
    rtg: torch.Tensor
    prev_actions: torch.Tensor
    mask: torch.Tensor


class _StatefulActor:
    def __init__(self, model, target_return, context_len, action_pad_token, device):
        self.model = model
        self.target_return = float(target_return)
        self.context_len = context_len
        self.action_pad_token = int(action_pad_token)
        self.device = device
        self.reset()

    def reset(self):
        self._states = []
        self._actions = []
        self._running_return = float(self.target_return)
        self._initialized = False

    def predict(self, obs, reward):
        if self._initialized:
            self._running_return -= float(reward)
        else:
            self._initialized = True

        self._states.append(np.asarray(obs, dtype=np.float32).reshape(-1))

        states = self._states[-self.context_len :]
        seq_len = len(states)

        states_arr = np.stack(states, axis=0)
        rtg_arr = np.full((seq_len, 1), self._running_return, dtype=np.float32)

        prev_actions = [self.action_pad_token]
        history_actions = self._actions[-(seq_len - 1) :] if seq_len > 1 else []
        prev_actions.extend(history_actions)
        prev_actions_arr = np.asarray(prev_actions, dtype=np.int64)

        states_t = torch.from_numpy(states_arr).unsqueeze(0).to(self.device)
        rtg_t = torch.from_numpy(rtg_arr).unsqueeze(0).to(self.device)
        prev_actions_t = torch.from_numpy(prev_actions_arr).unsqueeze(0).to(self.device)
        mask_t = torch.ones((1, seq_len), device=self.device, dtype=torch.bool)

        with torch.no_grad():
            logits = self.model(states_t, rtg_t, prev_actions_t, mask_t)
            action = int(torch.argmax(logits[0, -1], dim=-1).item())

        self._actions.append(action)
        return action


class DiscreteDecisionTransformer:
    def __init__(
        self,
        state_dim,
        action_size,
        device,
        context_len=20,
        hidden_size=128,
        n_heads=4,
        n_layers=2,
        lr=3e-4,
        weight_decay=1e-4,
        batch_size=64,
    ):
        self.state_dim = int(state_dim)
        self.action_size = int(action_size)
        self.context_len = int(context_len)
        self.batch_size = int(batch_size)
        self.loss_history = []

        if isinstance(device, str):
            self.device = torch.device(device)
        elif isinstance(device, int) and device >= 0 and torch.cuda.is_available():
            self.device = torch.device(f"cuda:{device}")
        else:
            self.device = torch.device("cpu")

        self._pad_token = self.action_size
        self.model = _DTNet(
            state_dim=self.state_dim,
            action_size=self.action_size,
            context_len=self.context_len,
            hidden_size=hidden_size,
            n_heads=n_heads,
            n_layers=n_layers,
        ).to(self.device)
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        self._samples = None

    def _prepare_samples(self, data):
        trajectories = _build_trajectories(data)
        samples = []

        for traj in trajectories:
            states = traj["states"]
            actions = traj["actions"]
            rtg = traj["rtg"]
            tlen = len(states)
            for t in range(tlen):
                start = max(0, t - self.context_len + 1)
                end = t + 1
                seq_states = states[start:end]
                seq_actions = actions[start:end]
                seq_rtg = rtg[start:end]
                samples.append((seq_states, seq_actions, seq_rtg))

        self._samples = samples

    def _sample_batch(self):
        idx = np.random.randint(0, len(self._samples), size=self.batch_size)
        max_len = self.context_len

        states = np.zeros((self.batch_size, max_len, self.state_dim), dtype=np.float32)
        actions = np.zeros((self.batch_size, max_len), dtype=np.int64)
        rtg = np.zeros((self.batch_size, max_len, 1), dtype=np.float32)
        prev_actions = np.full((self.batch_size, max_len), self._pad_token, dtype=np.int64)
        mask = np.zeros((self.batch_size, max_len), dtype=bool)

        for i, j in enumerate(idx):
            seq_states, seq_actions, seq_rtg = self._samples[j]
            seq_len = min(len(seq_states), max_len)
            seq_states = seq_states[-seq_len:]
            seq_actions = seq_actions[-seq_len:]
            seq_rtg = seq_rtg[-seq_len:]

            states[i, -seq_len:] = seq_states
            actions[i, -seq_len:] = seq_actions
            rtg[i, -seq_len:, 0] = seq_rtg
            mask[i, -seq_len:] = True

            if seq_len > 1:
                prev_actions[i, -(seq_len - 1):] = seq_actions[:-1]

        return _Batch(
            states=torch.from_numpy(states).to(self.device),
            actions=torch.from_numpy(actions).to(self.device),
            rtg=torch.from_numpy(rtg).to(self.device),
            prev_actions=torch.from_numpy(prev_actions).to(self.device),
            mask=torch.from_numpy(mask).to(self.device),
        )

    def fit_from_dataset(self, data, n_steps, n_steps_per_epoch, callback=None):
        if self._samples is None:
            self._prepare_samples(data)
        if not self._samples:
            raise ValueError("DT 训练样本为空")

        self.model.train()
        total_step = 0
        epoch = 0
        while total_step < n_steps:
            epoch += 1
            epoch_steps = min(n_steps_per_epoch, n_steps - total_step)
            epoch_losses = []
            for _ in range(epoch_steps):
                batch = self._sample_batch()
                logits = self.model(batch.states, batch.rtg, batch.prev_actions, batch.mask)

                logits_flat = logits.reshape(-1, self.action_size)
                actions_flat = batch.actions.reshape(-1)
                mask_flat = batch.mask.reshape(-1)
                valid_idx = torch.where(mask_flat)[0]
                if len(valid_idx) == 0:
                    continue

                loss = F.cross_entropy(logits_flat[valid_idx], actions_flat[valid_idx])
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optim.step()

                loss_val = float(loss.item())
                self.loss_history.append(loss_val)
                epoch_losses.append(loss_val)
                total_step += 1

            if callback is not None:
                callback(self, epoch, total_step)

    def as_stateful_wrapper(self, target_return, action_sampler=None):
        return _StatefulActor(
            model=self.model,
            target_return=target_return,
            context_len=self.context_len,
            action_pad_token=self._pad_token,
            device=self.device,
        )

    def predict(self, obs_batch):
        arr = np.asarray(obs_batch, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        bsz = arr.shape[0]

        states = torch.from_numpy(arr).unsqueeze(1).to(self.device)
        rtg = torch.zeros((bsz, 1, 1), device=self.device, dtype=torch.float32)
        prev_actions = torch.full((bsz, 1), self._pad_token, device=self.device, dtype=torch.long)
        mask = torch.ones((bsz, 1), device=self.device, dtype=torch.bool)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(states, rtg, prev_actions, mask)
            actions = torch.argmax(logits[:, -1], dim=-1).cpu().numpy().astype(np.int64)
        return actions
