from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


def mlp(input_dim: int, hidden_dims: list[int], output_dim: int, activation: type[nn.Module] = nn.Tanh) -> nn.Sequential:
    layers: list[nn.Module] = []
    dims = [input_dim, *hidden_dims]
    for in_dim, out_dim in zip(dims[:-1], dims[1:]):
        layers.extend([nn.Linear(in_dim, out_dim), activation()])
    layers.append(nn.Linear(dims[-1], output_dim))
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: list[int]) -> None:
        super().__init__()
        self.net = mlp(obs_dim, hidden_dims, action_dim, activation=nn.ReLU)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class DeterministicActor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: list[int], action_scale: np.ndarray, action_bias: np.ndarray) -> None:
        super().__init__()
        self.net = mlp(obs_dim, hidden_dims, action_dim, activation=nn.ReLU)
        self.register_buffer("action_scale", torch.as_tensor(action_scale, dtype=torch.float32))
        self.register_buffer("action_bias", torch.as_tensor(action_bias, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raw = torch.tanh(self.net(obs))
        return raw * self.action_scale + self.action_bias


class Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden_dims: list[int]) -> None:
        super().__init__()
        self.net = mlp(obs_dim, hidden_dims, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class QCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: list[int]) -> None:
        super().__init__()
        self.net = mlp(obs_dim + action_dim, hidden_dims, 1, activation=nn.ReLU)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)


@dataclass
class PolicyOutput:
    action: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor


class GaussianActor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: list[int], log_std_init: float = -0.5) -> None:
        super().__init__()
        self.mean_net = mlp(obs_dim, hidden_dims, action_dim)
        self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)

    def distribution(self, obs: torch.Tensor) -> Normal:
        mean = self.mean_net(obs)
        std = self.log_std.exp().expand_as(mean)
        return Normal(mean, std)

    def sample(self, obs: torch.Tensor) -> PolicyOutput:
        dist = self.distribution(obs)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return PolicyOutput(action, log_prob, entropy, dist.mean, dist.stddev)

    def log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.distribution(obs)
        return dist.log_prob(action).sum(dim=-1), dist.entropy().sum(dim=-1)
