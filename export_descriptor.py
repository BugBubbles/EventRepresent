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
    checkpoint = torch.load(arguments.checkpoint, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("student", checkpoint.get("model", checkpoint.get("state_dict", checkpoint)))
    cleaned_state = {
        key.removeprefix("module."): value for key, value in state_dict.items()
    }
    descriptor_state = {}
    for key, value in cleaned_state.items():
        if key.startswith("student_encoder."):
            key = key.removeprefix("student_encoder.")
        if key.startswith(("backbone.", "neck.")):
            descriptor_state[key] = value
    if not descriptor_state:
        raise ValueError("checkpoint does not contain a compatible event encoder")
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "event_descriptor_v2",
            "model": descriptor_state,
            "state_dict": descriptor_state,
            "components": ["backbone", "neck"],
        },
        arguments.output,
    )
    print(f"Exported {len(descriptor_state)} descriptor tensors to {arguments.output}")


if __name__ == "__main__":
    main()
