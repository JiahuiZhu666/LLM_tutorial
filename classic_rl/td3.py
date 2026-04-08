from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import trange

from classic_rl.common.buffers import ReplayBuffer
from classic_rl.common.networks import DeterministicActor, QCritic
from classic_rl.common.utils import make_env, set_seed


@dataclass
class TD3Config:
    env_id: str = "Pendulum-v1"
    seed: int = 42
    total_steps: int = 80_000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 200_000
    learning_starts: int = 2_000
    policy_lr: float = 3e-4
    q_lr: float = 3e-4
    hidden_dims: tuple[int, int] = (256, 256)
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    exploration_noise: float = 0.1
    policy_delay: int = 2


def soft_update(source: torch.nn.Module, target: torch.nn.Module, tau: float) -> None:
    for src, tgt in zip(source.parameters(), target.parameters()):
        tgt.data.mul_(1.0 - tau).add_(tau * src.data)


def train(cfg: TD3Config) -> None:
    set_seed(cfg.seed)
    env = make_env(cfg.env_id, cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    action_high = env.action_space.high
    action_low = env.action_space.low
    action_scale = (action_high - action_low) / 2.0
    action_bias = (action_high + action_low) / 2.0

    actor = DeterministicActor(obs_dim, action_dim, list(cfg.hidden_dims), action_scale, action_bias).to(device)
    actor_target = DeterministicActor(obs_dim, action_dim, list(cfg.hidden_dims), action_scale, action_bias).to(device)
    q1 = QCritic(obs_dim, action_dim, list(cfg.hidden_dims)).to(device)
    q2 = QCritic(obs_dim, action_dim, list(cfg.hidden_dims)).to(device)
    q1_target = QCritic(obs_dim, action_dim, list(cfg.hidden_dims)).to(device)
    q2_target = QCritic(obs_dim, action_dim, list(cfg.hidden_dims)).to(device)
    actor_target.load_state_dict(actor.state_dict())
    q1_target.load_state_dict(q1.state_dict())
    q2_target.load_state_dict(q2.state_dict())

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.policy_lr)
    q_optimizer = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=cfg.q_lr)
    buffer = ReplayBuffer(obs_dim, action_dim, cfg.buffer_size)

    obs, _ = env.reset()
    episode_reward = 0.0
    for step in trange(1, cfg.total_steps + 1, desc="TD3"):
        if step < cfg.learning_starts:
            action = env.action_space.sample()
        else:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action = actor(obs_tensor).squeeze(0).cpu().numpy()
            action = action + np.random.normal(0, cfg.exploration_noise, size=action_dim)
            action = np.clip(action, action_low, action_high)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        buffer.add(obs, action, reward, next_obs, float(done))
        obs = next_obs
        episode_reward += reward
        if done:
            print(f"[TD3] step={step} reward={episode_reward:.1f}")
            obs, _ = env.reset()
            episode_reward = 0.0

        if step < cfg.learning_starts:
            continue

        batch = buffer.sample(cfg.batch_size, device)
        with torch.no_grad():
            noise = (torch.randn_like(batch["actions"]) * cfg.policy_noise).clamp(-cfg.noise_clip, cfg.noise_clip)
            next_actions = actor_target(batch["next_obs"]) + noise
            next_actions = torch.max(torch.min(next_actions, torch.as_tensor(action_high, device=device)), torch.as_tensor(action_low, device=device))
            target_q1 = q1_target(batch["next_obs"], next_actions)
            target_q2 = q2_target(batch["next_obs"], next_actions)
            target_q = torch.min(target_q1, target_q2)
            y = batch["rewards"] + cfg.gamma * (1.0 - batch["dones"]) * target_q

        q1_loss = F.mse_loss(q1(batch["obs"], batch["actions"]), y)
        q2_loss = F.mse_loss(q2(batch["obs"], batch["actions"]), y)
        q_loss = q1_loss + q2_loss
        q_optimizer.zero_grad()
        q_loss.backward()
        q_optimizer.step()

        if step % cfg.policy_delay == 0:
            actor_loss = -q1(batch["obs"], actor(batch["obs"])).mean()
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            soft_update(actor, actor_target, cfg.tau)
            soft_update(q1, q1_target, cfg.tau)
            soft_update(q2, q2_target, cfg.tau)
