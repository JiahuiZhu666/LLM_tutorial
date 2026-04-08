from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


@dataclass
class RewardBatch:
    chosen_input_ids: torch.Tensor
    chosen_attention_mask: torch.Tensor
    rejected_input_ids: torch.Tensor
    rejected_attention_mask: torch.Tensor


class PairwiseRewardModel(nn.Module):
    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        self.head = nn.Linear(hidden_size, 1)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        return self.head(pooled).squeeze(-1)

    def forward(self, batch: RewardBatch) -> tuple[torch.Tensor, torch.Tensor]:
        chosen_scores = self.encode(batch.chosen_input_ids, batch.chosen_attention_mask)
        rejected_scores = self.encode(batch.rejected_input_ids, batch.rejected_attention_mask)
        return chosen_scores, rejected_scores


def build_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token
    return tokenizer
