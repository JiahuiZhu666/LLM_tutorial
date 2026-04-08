from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, obs_dim: int, action_dim: int, size: int) -> None:
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((size, action_dim), dtype=np.float32)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.capacity = size

    def add(self, obs: np.ndarray, action: np.ndarray, reward: float, next_obs: np.ndarray, done: float) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[idx], device=device),
            "actions": torch.as_tensor(self.actions[idx], device=device),
            "rewards": torch.as_tensor(self.rewards[idx], device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], device=device),
            "dones": torch.as_tensor(self.dones[idx], device=device),
        }


@dataclass
class RolloutBatch:
    obs: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


class OnPolicyBuffer:
    def __init__(self, obs_dim: int, action_dim: int, size: int, gamma: float, lam: float) -> None:
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((size, action_dim), dtype=np.float32)
        self.log_probs = np.zeros(size, dtype=np.float32)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.values = np.zeros(size, dtype=np.float32)
        self.advantages = np.zeros(size, dtype=np.float32)
        self.returns = np.zeros(size, dtype=np.float32)
        self.gamma = gamma
        self.lam = lam
        self.ptr = 0
        self.path_start = 0
        self.capacity = size

    def add(self, obs: np.ndarray, action: np.ndarray, reward: float, done: float, value: float, log_prob: float) -> None:
        assert self.ptr < self.capacity
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.ptr += 1

    def finish_path(self, last_value: float = 0.0) -> None:
        path_slice = slice(self.path_start, self.ptr)
        rewards = np.append(self.rewards[path_slice], last_value)
        values = np.append(self.values[path_slice], last_value)
        deltas = rewards[:-1] + self.gamma * values[1:] - values[:-1]
        self.advantages[path_slice] = discount_cumsum(deltas, self.gamma * self.lam)
        self.returns[path_slice] = discount_cumsum(rewards, self.gamma)[:-1]
        self.path_start = self.ptr

    def get(self, device: torch.device) -> RolloutBatch:
        assert self.ptr == self.capacity
        adv = self.advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        batch = RolloutBatch(
            obs=torch.as_tensor(self.obs, device=device),
            actions=torch.as_tensor(self.actions, device=device),
            log_probs=torch.as_tensor(self.log_probs, device=device),
            rewards=torch.as_tensor(self.rewards, device=device),
            dones=torch.as_tensor(self.dones, device=device),
            values=torch.as_tensor(self.values, device=device),
            advantages=torch.as_tensor(adv, device=device),
            returns=torch.as_tensor(self.returns, device=device),
        )
        self.ptr = 0
        self.path_start = 0
        return batch


def discount_cumsum(values: np.ndarray, discount: float) -> np.ndarray:
    result = np.zeros_like(values, dtype=np.float32)
    running = 0.0
    for index in reversed(range(len(values))):
        running = values[index] + discount * running
        result[index] = running
    return result
