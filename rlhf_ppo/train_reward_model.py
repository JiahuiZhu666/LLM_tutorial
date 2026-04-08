from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import tyro
from torch.utils.data import DataLoader, Dataset
from tqdm import trange

from rlhf_ppo.data import PreferenceExample, load_preferences
from rlhf_ppo.reward_model import PairwiseRewardModel, RewardBatch, build_tokenizer


class PreferenceDataset(Dataset):
    def __init__(self, examples: list[PreferenceExample]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> PreferenceExample:
        return self.examples[index]


@dataclass
class RewardModelConfig:
    train_file: str = "rlhf_ppo/preference_demo.jsonl"
    model_name: str = "distilbert-base-uncased"
    output_dir: str = "outputs/reward_model"
    max_length: int = 256
    batch_size: int = 8
    lr: float = 2e-5
    epochs: int = 3
    seed: int = 42


def collate_fn_builder(tokenizer, max_length: int):
    def collate(batch: list[PreferenceExample]) -> RewardBatch:
        chosen_texts = [f"Prompt: {ex.prompt}\nResponse: {ex.chosen}" for ex in batch]
        rejected_texts = [f"Prompt: {ex.prompt}\nResponse: {ex.rejected}" for ex in batch]
        chosen = tokenizer(chosen_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        rejected = tokenizer(rejected_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        return RewardBatch(
            chosen_input_ids=chosen["input_ids"],
            chosen_attention_mask=chosen["attention_mask"],
            rejected_input_ids=rejected["input_ids"],
            rejected_attention_mask=rejected["attention_mask"],
        )

    return collate


def train(cfg: RewardModelConfig) -> None:
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    examples = load_preferences(cfg.train_file)
    dataset = PreferenceDataset(examples)
    tokenizer = build_tokenizer(cfg.model_name)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn_builder(tokenizer, cfg.max_length),
    )

    model = PairwiseRewardModel(cfg.model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    for epoch in trange(cfg.epochs, desc="RewardModel"):
        running_loss = 0.0
        for batch in dataloader:
            batch = RewardBatch(
                chosen_input_ids=batch.chosen_input_ids.to(device),
                chosen_attention_mask=batch.chosen_attention_mask.to(device),
                rejected_input_ids=batch.rejected_input_ids.to(device),
                rejected_attention_mask=batch.rejected_attention_mask.to(device),
            )
            chosen_scores, rejected_scores = model(batch)
            loss = -torch.nn.functional.logsigmoid(chosen_scores - rejected_scores).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / max(len(dataloader), 1)
        print(f"[RewardModel] epoch={epoch} loss={avg_loss:.4f}")

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    torch.save(model.head.state_dict(), output_dir / "reward_head.pt")


if __name__ == "__main__":
    train(tyro.cli(RewardModelConfig))
