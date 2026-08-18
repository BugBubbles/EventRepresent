"""Small, consistent run-directory layout shared by training entrypoints."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import yaml


@dataclass(frozen=True)
class RunLayout:
    root: Path
    checkpoints: Path
    tensorboard: Path
    artifacts: Path

    @classmethod
    def create(cls, root: str | Path) -> "RunLayout":
        root = Path(root)
        checkpoints = root / "checkpoints"
        tensorboard = root / "tensorboard"
        artifacts = root / "artifacts"
        for path in (root, checkpoints, tensorboard, artifacts):
            path.mkdir(parents=True, exist_ok=True)
        return cls(root, checkpoints, tensorboard, artifacts)

    def write_config(self, configuration: dict) -> None:
        (self.root / "config.yaml").write_text(
            yaml.safe_dump(configuration, sort_keys=False, allow_unicode=True)
        )


def resolve_run_layout(configuration: dict, *, task: str, default_name: str) -> RunLayout:
    """Resolve the new ``run`` schema, with a compatibility fallback for log_dir."""
    run = configuration.get("run", {})
    training = configuration.get("training", {})
    if run:
        root = Path(run.get("root", "runs")) / run.get("task", task) / run.get("name", default_name)
    elif training.get("log_dir"):
        root = Path(training["log_dir"])
    else:
        root = Path("runs") / task / default_name
    return RunLayout.create(root)


def prune_step_checkpoints(checkpoint_dir: str | Path, keep: int = 2) -> None:
    """Keep only the newest sparse step checkpoints; last/best are untouched."""
    if keep < 0:
        raise ValueError("keep must be non-negative")
    checkpoint_dir = Path(checkpoint_dir)
    step_files = sorted(checkpoint_dir.glob("step_*.ckpt"))
    for path in step_files[:-keep] if keep else step_files:
        path.unlink(missing_ok=True)


def clear_tensorboard_events(tensorboard_dir: str | Path) -> None:
    """Explicit helper for users who intentionally want to reset only TB event logs."""
    tensorboard_dir = Path(tensorboard_dir)
    if not tensorboard_dir.exists():
        return
    for path in tensorboard_dir.glob("events.out.tfevents.*"):
        path.unlink(missing_ok=True)
