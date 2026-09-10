"""MVSEC raw left-camera event/depth pairs for monocular depth fine-tuning."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

MVSEC_HW = (260, 346)


@dataclass
class MVSECDepthBatch:
    events: torch.Tensor
    event_ptr: torch.Tensor
    window_t0: torch.Tensor
    window_t1: torch.Tensor
    sensor_hw: torch.Tensor
    depth: torch.Tensor
    image: torch.Tensor
    valid: torch.Tensor

    def to(self, device, non_blocking=True):
        return MVSECDepthBatch(
            *[
                getattr(self, name).to(device, non_blocking=non_blocking)
                for name in self.__dataclass_fields__
            ]
        )


def mvsec_depth_collate(samples: list[dict]) -> MVSECDepthBatch:
    event_counts = torch.tensor([sample["events"].shape[0] for sample in samples])
    return MVSECDepthBatch(
        events=torch.cat([sample["events"] for sample in samples]),
        event_ptr=torch.cat((torch.zeros(1, dtype=torch.long), event_counts.cumsum(0))),
        window_t0=torch.tensor([sample["t0"] for sample in samples], dtype=torch.float32),
        window_t1=torch.tensor([sample["t1"] for sample in samples], dtype=torch.float32),
        sensor_hw=torch.tensor([sample["hw"] for sample in samples], dtype=torch.long),
        depth=torch.stack([sample["depth"] for sample in samples]),
        image=torch.stack([sample["image"] for sample in samples]),
        valid=torch.stack([sample["valid"] for sample in samples]),
    )


class MVSECDepthDataset(Dataset):
    """Worker-safe reader using only raw events and raw LiDAR depth.

    Every event inside the configured physical time window is preserved. The
    latest architecture has no downstream event-count cap and no rectified-data
    mode, so input/target geometry cannot be mixed accidentally.
    """

    def __init__(
        self,
        root: str | Path,
        sequences: Iterable[str],
        event_window_ms=50.0,
        min_events=512,
        frame_stride=1,
        min_depth=0.1,
        max_depth=80.0,
        max_open_files=4,
        sensor_hw=MVSEC_HW,
    ):
        self.root = Path(root)
        self.event_window_s = float(event_window_ms) / 1000.0
        self.event_window_us = float(event_window_ms) * 1000.0
        if self.event_window_s <= 0:
            raise ValueError("event_window_ms must be positive")
        self.min_events = int(min_events)
        self.min_depth, self.max_depth = float(min_depth), float(max_depth)
        self.sensor_hw = tuple(map(int, sensor_hw))
        if len(self.sensor_hw) != 2 or min(self.sensor_hw) <= 1:
            raise ValueError("sensor_hw must contain positive (H,W)")
        self.max_open_files = int(max_open_files)
        if self.min_events <= 0:
            raise ValueError("min_events must be positive")

        self.records = []
        for sequence in sequences:
            data_path, gt_path = self._paths(sequence)
            if not data_path.is_file() or not gt_path.is_file():
                raise FileNotFoundError(
                    f"missing MVSEC pair for {sequence}: {data_path}, {gt_path}"
                )
            with h5py.File(data_path, "r") as data, h5py.File(gt_path, "r") as gt:
                timestamps = data["davis/left/events"][:, 2]
                depth_timestamps = gt["davis/left/depth_image_raw_ts"][:]
                for frame_index in range(0, len(depth_timestamps), int(frame_stride)):
                    end_time = float(depth_timestamps[frame_index])
                    start = int(
                        np.searchsorted(
                            timestamps,
                            end_time - self.event_window_s,
                            side="left",
                        )
                    )
                    end = int(np.searchsorted(timestamps, end_time, side="right"))
                    if end - start >= self.min_events:
                        self.records.append(
                            (
                                str(data_path),
                                str(gt_path),
                                frame_index,
                                start,
                                end,
                                end_time,
                            )
                        )
        if not self.records:
            raise RuntimeError("MVSEC index has no depth frames with enough preceding events")
        self._handles = OrderedDict()

    def _paths(self, sequence):
        if sequence.startswith("indoor_flying"):
            group = "indoor_flying"
        elif sequence.startswith("outdoor_day"):
            group = "outdoor_day"
        elif sequence.startswith("outdoor_night"):
            group = "outdoor_night"
        else:
            raise ValueError(f"unknown MVSEC sequence {sequence}")
        return (
            self.root / group / f"{sequence}_data.hdf5",
            self.root / group / f"{sequence}_gt.hdf5",
        )

    def __len__(self):
        return len(self.records)

    def _file(self, path):
        if path in self._handles:
            self._handles.move_to_end(path)
            return self._handles[path]
        handle = h5py.File(path, "r")
        self._handles[path] = handle
        if len(self._handles) > self.max_open_files:
            _, old = self._handles.popitem(last=False)
            old.close()
        return handle

    def __getitem__(self, index):
        data_path, gt_path, frame_index, start, end, end_time = self.records[index]
        data, gt = self._file(data_path), self._file(gt_path)
        events = np.asarray(data["davis/left/events"][start:end], dtype=np.float64)
        events[:, 2] = (
            events[:, 2] - (end_time - self.event_window_s)
        ) * 1_000_000.0
        events[:, 2] = np.clip(events[:, 2], 0.0, self.event_window_us - 1.0)
        events[:, 3] = np.where(events[:, 3] > 0, 1.0, -1.0)

        depth = np.asarray(
            gt["davis/left/depth_image_raw"][frame_index],
            dtype=np.float32,
        )
        image_timestamps = data["davis/left/image_raw_ts"][:]
        image_index = max(
            0,
            int(np.searchsorted(image_timestamps, end_time, side="right")) - 1,
        )
        image = (
            np.asarray(data["davis/left/image_raw"][image_index], dtype=np.float32)
            / 255.0
        )
        valid = (
            np.isfinite(depth)
            & (depth >= self.min_depth)
            & (depth <= self.max_depth)
        )
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        return {
            "events": torch.from_numpy(events.astype(np.float32, copy=False).copy()),
            "t0": 0.0,
            "t1": self.event_window_us,
            "hw": self.sensor_hw,
            "depth": torch.from_numpy(depth)[None],
            "image": torch.from_numpy(image)[None],
            "valid": torch.from_numpy(valid)[None],
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = OrderedDict()
        return state

    def __del__(self):
        for handle in getattr(self, "_handles", {}).values():
            try:
                handle.close()
            except Exception:
                pass
