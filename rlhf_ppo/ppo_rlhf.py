from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import tyro
from torch import nn
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


@dataclass
class RLHFConfig:
    policy_model: str = "distilgpt2"
    reward_model_path: str = "outputs/reward_model"
    prompts_file: str = "rlhf_ppo/prompts.txt"
    rollout_batch_size: int = 4
    ppo_epochs: int = 2
    max_prompt_length: int = 64
    max_new_tokens: int = 48
    kl_coef: float = 0.02
    lr: float = 1e-5
    value_lr: float = 1e-5
    value_coef: float = 0.5
    seed: int = 42


class RewardScorer(nn.Module):
    def __init__(self, rm_path: str) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(rm_path)
        hidden_size = self.backbone.config.hidden_size
        self.head = nn.Linear(hidden_size, 1)
        self.head.load_state_dict(torch.load(Path(rm_path) / "reward_head.pt", map_location="cpu"))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        return self.head(pooled).squeeze(-1)


class ValueModel(nn.Module):
    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        return self.value_head(pooled).squeeze(-1)


def read_prompts(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def compute_log_probs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1]
    labels = input_ids[:, 1:]
    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    mask = attention_mask[:, 1:]
    return (token_log_probs * mask).sum(dim=-1)


def train(cfg: RLHFConfig) -> None:
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(cfg.policy_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    actor = AutoModelForCausalLM.from_pretrained(cfg.policy_model).to(device)
    ref_model = AutoModelForCausalLM.from_pretrained(cfg.policy_model).to(device)
    ref_model.eval()
    value_model = ValueModel(cfg.policy_model).to(device)
    reward_model = RewardScorer(cfg.reward_model_path).to(device)
    reward_model.eval()

    actor_optimizer = torch.optim.AdamW(actor.parameters(), lr=cfg.lr)
    value_optimizer = torch.optim.AdamW(value_model.parameters(), lr=cfg.value_lr)
    prompts = read_prompts(cfg.prompts_file)

    for epoch in range(cfg.ppo_epochs):
        batch_prompts = prompts[: cfg.rollout_batch_size]
        enc = tokenizer(
            batch_prompts,
            padding=True,
            truncation=True,
            max_length=cfg.max_prompt_length,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            generated = actor.generate(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=True,
                top_k=50,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )

        full_attention = (generated != tokenizer.pad_token_id).long()
        with torch.no_grad():
            reward = reward_model(generated, full_attention)
            actor_log_probs_old = compute_log_probs(actor, generated, full_attention)
            ref_log_probs = compute_log_probs(ref_model, generated, full_attention)
            old_values = value_model(generated, full_attention)

        shaped_reward = reward - cfg.kl_coef * (actor_log_probs_old - ref_log_probs)
        advantage = shaped_reward - old_values
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        actor.train()
        new_log_probs = compute_log_probs(actor, generated, full_attention)
        ratio = (new_log_probs - actor_log_probs_old).exp()
        clipped_ratio = torch.clamp(ratio, 0.8, 1.2)
        policy_loss = -torch.min(ratio * advantage, clipped_ratio * advantage).mean()

        value_pred = value_model(generated, full_attention)
        value_loss = ((value_pred - shaped_reward) ** 2).mean()
        loss = policy_loss + cfg.value_coef * value_loss

        actor_optimizer.zero_grad()
        value_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        nn.utils.clip_grad_norm_(value_model.parameters(), 1.0)
        actor_optimizer.step()
        value_optimizer.step()
        print(
            f"[RLHF-PPO] epoch={epoch} reward={reward.mean().item():.4f} "
            f"policy_loss={policy_loss.item():.4f} value_loss={value_loss.item():.4f}"
        )


if __name__ == "__main__":
    train(tyro.cli(RLHFConfig))
