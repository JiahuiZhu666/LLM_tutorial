from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from tqdm import trange

from classic_rl.common.buffers import OnPolicyBuffer
from classic_rl.common.networks import Critic, GaussianActor
from classic_rl.common.utils import make_env, set_seed


@dataclass
class TRPOConfig:
    env_id: str = "Pendulum-v1"
    seed: int = 42
    steps_per_epoch: int = 2048
    epochs: int = 40
    gamma: float = 0.99
    lam: float = 0.97
    value_lr: float = 1e-3
    value_iters: int = 80
    hidden_dims: tuple[int, int] = (64, 64)
    max_kl: float = 1e-2
    cg_iters: int = 10
    damping: float = 0.1
    backtrack_coeff: float = 0.8
    backtrack_iters: int = 10


def flat_params(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_flat_params(model: torch.nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    for param in model.parameters():
        numel = param.numel()
        param.data.copy_(flat[offset:offset + numel].view_as(param))
        offset += numel


def flat_grad(loss: torch.Tensor, model: torch.nn.Module, retain_graph: bool = False, create_graph: bool = False) -> torch.Tensor:
    grads = torch.autograd.grad(loss, model.parameters(), retain_graph=retain_graph, create_graph=create_graph)
    return torch.cat([g.contiguous().view(-1) for g in grads])


def conjugate_gradient(Avp, b: torch.Tensor, iters: int) -> torch.Tensor:
    x = torch.zeros_like(b)
    r = b.clone()
    p = b.clone()
    rdotr = torch.dot(r, r)
    for _ in range(iters):
        Avp_p = Avp(p)
        alpha = rdotr / (torch.dot(p, Avp_p) + 1e-8)
        x += alpha * p
        r -= alpha * Avp_p
        new_rdotr = torch.dot(r, r)
        if new_rdotr < 1e-10:
            break
        beta = new_rdotr / (rdotr + 1e-8)
        p = r + beta * p
        rdotr = new_rdotr
    return x


def train(cfg: TRPOConfig) -> None:
    set_seed(cfg.seed)
    env = make_env(cfg.env_id, cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    actor = GaussianActor(obs_dim, action_dim, list(cfg.hidden_dims)).to(device)
    critic = Critic(obs_dim, list(cfg.hidden_dims)).to(device)
    value_optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.value_lr)
    buffer = OnPolicyBuffer(obs_dim, action_dim, cfg.steps_per_epoch, cfg.gamma, cfg.lam)

    obs, _ = env.reset()
    for epoch in trange(cfg.epochs, desc="TRPO"):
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
                last_value = 0.0 if done else float(critic(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)).item())
                buffer.finish_path(last_value)
                if done:
                    print(f"[TRPO] epoch={epoch} reward={episode_reward:.1f}")
                    obs, _ = env.reset()
                    episode_reward = 0.0

        batch = buffer.get(device)
        old_logp, _ = actor.log_prob(batch.obs, batch.actions)
        old_mean = actor.distribution(batch.obs).mean.detach()
        old_std = actor.distribution(batch.obs).stddev.detach()

        def surrogate_loss() -> torch.Tensor:
            logp, _ = actor.log_prob(batch.obs, batch.actions)
            ratio = (logp - old_logp).exp()
            return -(ratio * batch.advantages).mean()

        def kl_divergence() -> torch.Tensor:
            dist = actor.distribution(batch.obs)
            old_var = old_std.pow(2)
            new_var = dist.stddev.pow(2)
            kl = torch.log(dist.stddev / old_std) + (old_var + (old_mean - dist.mean).pow(2)) / (2.0 * new_var) - 0.5
            return kl.sum(dim=-1).mean()

        loss_pi = surrogate_loss()
        g = flat_grad(loss_pi, actor, retain_graph=True).detach()

        def hvp(v: torch.Tensor) -> torch.Tensor:
            kl = kl_divergence()
            grad_kl = flat_grad(kl, actor, retain_graph=True, create_graph=True)
            kl_v = (grad_kl * v).sum()
            hv = flat_grad(kl_v, actor, retain_graph=True).detach()
            return hv + cfg.damping * v

        step_dir = conjugate_gradient(hvp, -g, cfg.cg_iters)
        shs = 0.5 * (step_dir * hvp(step_dir)).sum()
        step_scale = torch.sqrt(torch.tensor(2 * cfg.max_kl, device=device) / (shs + 1e-8))
        full_step = step_scale * step_dir

        old_params = flat_params(actor)
        expected_improve = -(g * full_step).sum()
        success = False
        for backtrack in range(cfg.backtrack_iters):
            coeff = cfg.backtrack_coeff ** backtrack
            new_params = old_params + coeff * full_step
            set_flat_params(actor, new_params)
            new_loss = surrogate_loss()
            new_kl = kl_divergence()
            if new_loss < loss_pi and new_kl < cfg.max_kl:
                success = True
                break
        if not success:
            set_flat_params(actor, old_params)

        for _ in range(cfg.value_iters):
            value_loss = ((critic(batch.obs) - batch.returns) ** 2).mean()
            value_optimizer.zero_grad()
            value_loss.backward()
            value_optimizer.step()

        print(f"[TRPO] epoch={epoch} loss_pi={loss_pi.item():.4f} kl={kl_divergence().item():.4f} improve={expected_improve.item():.4f}")
