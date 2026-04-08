from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import trange

from classic_rl.common.buffers import ReplayBuffer
from classic_rl.common.networks import QNetwork
from classic_rl.common.utils import make_env, set_seed


@dataclass
class DQNConfig:
    env_id: str = "CartPole-v1"
    seed: int = 42
    total_steps: int = 50_000
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 128
    buffer_size: int = 50_000
    learning_starts: int = 1_000
    train_freq: int = 4
    target_update_freq: int = 500
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 20_000
    hidden_dims: tuple[int, int] = (128, 128)


def linear_epsilon(step: int, cfg: DQNConfig) -> float:
    frac = min(step / cfg.eps_decay_steps, 1.0)
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)


def train(cfg: DQNConfig) -> None:
    set_seed(cfg.seed)
    env = make_env(cfg.env_id, cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = env.action_space.n

    q_net = QNetwork(obs_dim, action_dim, list(cfg.hidden_dims)).to(device)
    target_net = QNetwork(obs_dim, action_dim, list(cfg.hidden_dims)).to(device)
    target_net.load_state_dict(q_net.state_dict())

    optimizer = torch.optim.Adam(q_net.parameters(), lr=cfg.lr)
    buffer = ReplayBuffer(obs_dim, 1, cfg.buffer_size)

    obs, _ = env.reset()
    episode_reward = 0.0
    episode_len = 0

    for step in trange(1, cfg.total_steps + 1, desc="DQN"):
        epsilon = linear_epsilon(step, cfg)
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action = int(q_net(obs_tensor).argmax(dim=-1).item())

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        buffer.add(obs, np.array([action], dtype=np.float32), reward, next_obs, float(done))

        obs = next_obs
        episode_reward += reward
        episode_len += 1

        if done:
            print(f"[DQN] step={step} reward={episode_reward:.1f} len={episode_len} epsilon={epsilon:.3f}")
            obs, _ = env.reset()
            episode_reward = 0.0
            episode_len = 0

        if step < cfg.learning_starts or step % cfg.train_freq != 0:
            continue

        batch = buffer.sample(cfg.batch_size, device)
        actions = batch["actions"].long().squeeze(-1)
        q_values = q_net(batch["obs"]).gather(1, actions.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            next_q = target_net(batch["next_obs"]).max(dim=-1).values
            targets = batch["rewards"] + cfg.gamma * (1.0 - batch["dones"]) * next_q
        loss = F.mse_loss(q_values, targets)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
        optimizer.step()

        if step % cfg.target_update_freq == 0:
            target_net.load_state_dict(q_net.state_dict())
