from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import tyro


@dataclass
class VerlPPOConfig:
    train_data: str = "data/rlhf/train.parquet"
    val_data: str = "data/rlhf/val.parquet"
    actor_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    reward_model: str = "outputs/reward_model"
    save_dir: str = "outputs/verl_ppo"
    config_file: str = "rlhf_ppo/verl_ppo_example.yaml"


def main(cfg: VerlPPOConfig) -> None:
    config_path = Path(cfg.config_file)
    command = [
        "python3",
        "-m",
        "verl.trainer.main_ppo",
        "--config-path",
        str(config_path.parent),
        "--config-name",
        config_path.stem,
        f"data.train_files={cfg.train_data}",
        f"data.val_files={cfg.val_data}",
        f"actor_rollout_ref.model.path={cfg.actor_model}",
        f"actor_rollout_ref.actor.optim.lr=1e-6",
        f"reward_model.enable=True",
        f"reward_model.model.path={cfg.reward_model}",
        f"trainer.default_local_dir={cfg.save_dir}",
    ]
    print(" ".join(command))
    subprocess.run(command, check=False)


if __name__ == "__main__":
    main(tyro.cli(VerlPPOConfig))
