from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from tqdm import trange

from classic_rl.common.buffers import OnPolicyBuffer
from classic_rl.common.networks import Critic, GaussianActor
from classic_rl.common.utils import make_env, set_seed


@dataclass
class PPOConfig:
    env_id: str = "Pendulum-v1"
    seed: int = 42
    steps_per_epoch: int = 2048
    epochs: int = 50
    gamma: float = 0.99
    lam: float = 0.95
    clip_ratio: float = 0.2
    policy_lr: float = 3e-4
    value_lr: float = 1e-3
    train_iters: int = 80
    minibatch_size: int = 256
    hidden_dims: tuple[int, int] = (64, 64)
    target_kl: float = 0.015


def train(cfg: PPOConfig) -> None:
    set_seed(cfg.seed)
    env = make_env(cfg.env_id, cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))

    actor = GaussianActor(obs_dim, action_dim, list(cfg.hidden_dims)).to(device)
    critic = Critic(obs_dim, list(cfg.hidden_dims)).to(device)
    pi_optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.policy_lr)
    vf_optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.value_lr)
    buffer = OnPolicyBuffer(obs_dim, action_dim, cfg.steps_per_epoch, cfg.gamma, cfg.lam)

    obs, _ = env.reset()
    for epoch in trange(cfg.epochs, desc="PPO"):
        episode_reward = 0.0
        for step in range(cfg.steps_per_epoch):
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                policy_out = actor.sample(obs_tensor)
                value = critic(obs_tensor)
            action = policy_out.action.squeeze(0).cpu().numpy()
            clipped_action = np.clip(action, env.action_space.low, env.action_space.high)

            next_obs, reward, terminated, truncated, _ = env.step(clipped_action)
            done = terminated or truncated
            buffer.add(obs, action, reward, float(done), float(value.item()), float(policy_out.log_prob.item()))

            obs = next_obs
            episode_reward += reward
            if done or step == cfg.steps_per_epoch - 1:
                last_value = 0.0
                if not done:
                    obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    last_value = float(critic(obs_tensor).item())
                buffer.finish_path(last_value)
                if done:
                    print(f"[PPO] epoch={epoch} reward={episode_reward:.1f}")
                    obs, _ = env.reset()
                    episode_reward = 0.0

        batch = buffer.get(device)
        num_samples = batch.obs.size(0)
        indices = np.arange(num_samples)

        for _ in range(cfg.train_iters):
            np.random.shuffle(indices)
            for start in range(0, num_samples, cfg.minibatch_size):
                mb_idx = indices[start:start + cfg.minibatch_size]
                obs_mb = batch.obs[mb_idx]
                act_mb = batch.actions[mb_idx]
                adv_mb = batch.advantages[mb_idx]
                ret_mb = batch.returns[mb_idx]
                logp_old_mb = batch.log_probs[mb_idx]

                logp, entropy = actor.log_prob(obs_mb, act_mb)
                ratio = (logp - logp_old_mb).exp()
                unclipped = ratio * adv_mb
                clipped = torch.clamp(ratio, 1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * adv_mb
                pi_loss = -torch.min(unclipped, clipped).mean() - 0.001 * entropy.mean()

                pi_optimizer.zero_grad()
                pi_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                pi_optimizer.step()

                value_pred = critic(obs_mb)
                vf_loss = ((value_pred - ret_mb) ** 2).mean()
                vf_optimizer.zero_grad()
                vf_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                vf_optimizer.step()

            with torch.no_grad():
                approx_kl = (batch.log_probs - actor.log_prob(batch.obs, batch.actions)[0]).mean().abs().item()
            if approx_kl > cfg.target_kl:
                break
