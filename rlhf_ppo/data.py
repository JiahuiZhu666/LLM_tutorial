from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PreferenceExample:
    prompt: str
    chosen: str
    rejected: str


def load_preferences(path: str | Path) -> list[PreferenceExample]:
    examples: list[PreferenceExample] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            examples.append(
                PreferenceExample(
                    prompt=record["prompt"],
                    chosen=record["chosen"],
                    rejected=record["rejected"],
                )
            )
    return examples
