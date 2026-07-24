"""Export only the reusable event descriptor, excluding SSL decoder and optimizer state."""

from __future__ import annotations
import argparse
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    checkpoint = torch.load(
        arguments.checkpoint, map_location="cpu", weights_only=False
    )
    state_dict = checkpoint.get("model", checkpoint)
    cleaned_state = {
        key.removeprefix("module."): value for key, value in state_dict.items()
    }
    descriptor_state = {
        key: value
        for key, value in cleaned_state.items()
        if key.startswith(("backbone.", "neck."))
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "event_descriptor_v1",
            "state_dict": descriptor_state,
            "components": ["backbone", "neck"],
        },
        arguments.output,
    )
    print(f"Exported {len(descriptor_state)} descriptor tensors to {arguments.output}")


if __name__ == "__main__":
    main()
