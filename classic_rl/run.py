from __future__ import annotations

from typing import Annotated

import tyro

from classic_rl.dqn import DQNConfig, train as train_dqn
from classic_rl.ppo import PPOConfig, train as train_ppo
from classic_rl.td3 import TD3Config, train as train_td3
from classic_rl.trpo import TRPOConfig, train as train_trpo


def main() -> None:
    command = tyro.extras.subcommand_type_from_defaults(
        {
            "dqn": DQNConfig(),
            "ppo": PPOConfig(),
            "trpo": TRPOConfig(),
            "td3": TD3Config(),
        }
    )
    cfg = tyro.cli(Annotated[command, tyro.conf.PositionalRequiredArgs])
    if isinstance(cfg, DQNConfig):
        train_dqn(cfg)
    elif isinstance(cfg, PPOConfig):
        train_ppo(cfg)
    elif isinstance(cfg, TRPOConfig):
        train_trpo(cfg)
    elif isinstance(cfg, TD3Config):
        train_td3(cfg)
    else:
        raise TypeError(f"Unsupported config type: {type(cfg)!r}")


if __name__ == "__main__":
    main()
