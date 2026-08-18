"""High-throughput, worker-safe GEN1 .dat reader.

The file header is parsed once while indexing.  Each worker keeps its own LRU
of numpy memmaps, so random event windows require one page-backed slice rather
than PSEELoader.seek_time's repeated binary searches and temporary allocations.
"""

from __future__ import annotations
import hashlib, os
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

RAW_DTYPE = np.dtype([("t", "<u4"), ("packed", "<i4")])


def _dat_header(path: str):
    with open(path, "rb") as file_handle:
        while True:
            header_position = file_handle.tell()
            header_line = file_handle.readline()
            if not header_line.startswith(b"% "):
                file_handle.seek(header_position)
                break
        event_type = np.frombuffer(file_handle.read(1), np.uint8)[0]
        event_size = np.frombuffer(file_handle.read(1), np.uint8)[0]
        if event_type != 0 or event_size != 8:
            raise ValueError(f"Unsupported GEN1 event layout: {path}")
        data_offset = file_handle.tell()
    return data_offset, (os.path.getsize(path) - data_offset) // 8


def _unwrap_timestamps_int64(raw_timestamps):
    """Unwrap uint32 timestamps into a monotonic int64 timeline."""
    timestamps = np.asarray(raw_timestamps, dtype=np.uint32).astype(np.int64)
    if not len(timestamps):
        return np.empty(0, dtype=np.int64)
    wraps = np.concatenate(([0], np.cumsum(np.diff(timestamps) < 0, dtype=np.int64)))
    return timestamps + wraps * (1 << 32)


def _relative_timestamps(raw_timestamps):
    """Unwrap uint32 timestamps and return a precision-safe float32 offset."""
    unwrapped = _unwrap_timestamps_int64(raw_timestamps)
    if not len(unwrapped):
        return np.empty(0, dtype=np.float32)
    return (unwrapped - unwrapped[0]).astype(np.float32)


class GEN1EventDataset(Dataset):
    def __init__(
        self,
        root,
        split="train",
        min_events=4096,
        future_min_events=512,
        max_events=30000,
        window_stride_events=30000,
        sensor_hw=(240, 304),
        cache_dir=".cache/gen1_indices",
        cache_indices=True,
        augment=None,
        max_open_files=8,
    ):
        self.root, self.split = Path(root), split
        self.min_events = min_events
        self.future_min_events = future_min_events
        self.max_events = max_events
        self.required_window_events = min_events + future_min_events
        if max_events < self.required_window_events:
            raise ValueError(
                "max_events must fit min_events + future_min_events"
            )
        self.stride, self.hw, self.max_open_files = (
            window_stride_events,
            tuple(sensor_hw),
            max_open_files,
        )
        self.augment = augment or {}
        self._maps = OrderedDict()
        event_files = sorted((self.root / split).glob("*_td.dat"))
        if not event_files:
            raise FileNotFoundError(f"No *_td.dat under {self.root / split}")
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha1(
            (
                "|".join(map(str, event_files))
                + f"/{min_events}/{future_min_events}/{max_events}/{window_stride_events}"
            ).encode()
        ).hexdigest()[:16]
        cache_file = cache / f"{split}_{key}.npz"
        if cache_indices and cache_file.exists():
            cached_index = np.load(cache_file, allow_pickle=True)
            self.files = list(cached_index["files"])
            self.offsets = cached_index["offsets"]
            self.windows = cached_index["windows"]
        else:
            self.files = np.asarray([str(event_file) for event_file in event_files], dtype=object)
            offsets = []; windows = []
            for file_index, event_file in enumerate(event_files):
                data_offset, event_count = _dat_header(str(event_file)); offsets.append(data_offset)
                # windows never exceed max_events; final partial windows are retained if valid.
                for event_start in range(
                    0,
                    max(0, event_count - self.required_window_events + 1),
                    window_stride_events,
                ):
                    window_count = min(max_events, event_count - event_start)
                    if window_count >= self.required_window_events:
                        windows.append((file_index, event_start, window_count))
            self.offsets = np.asarray(offsets, np.int64)
            self.windows = np.asarray(windows, np.int64)
            if cache_indices:
                np.savez_compressed(
                    cache_file,
                    files=self.files,
                    offsets=self.offsets,
                    windows=self.windows,
                )
        if not len(self.windows):
            raise RuntimeError("GEN1 index contains no valid event windows")

    def __len__(self):
        return len(self.windows)

    def _map(self, file_idx):
        file_path = str(self.files[file_idx])
        if file_path in self._maps:
            self._maps.move_to_end(file_path); return self._maps[file_path]
        event_memmap = np.memmap(
            file_path, mode="r", offset=int(self.offsets[file_idx]), dtype=RAW_DTYPE
        )
        self._maps[file_path] = event_memmap
        if len(self._maps) > self.max_open_files:
            self._maps.popitem(last=False)
        return event_memmap

    def __getitem__(self, sample_index):
        file_index, event_start, window_event_count = self.windows[sample_index]
        raw_events = self._map(int(file_index))[int(event_start) : int(event_start + window_event_count)]
        # Copy only this window; decode packed Event2D vectorially.
        packed_coordinates = raw_events["packed"].astype(np.int64, copy=False)
        decoded_events = np.empty((window_event_count, 4), np.float32)
        decoded_events[:, 0] = packed_coordinates & 0x3FFF
        decoded_events[:, 1] = (packed_coordinates >> 14) & 0x3FFF
        decoded_events[:, 2] = _relative_timestamps(raw_events["t"])
        decoded_events[:, 3] = ((packed_coordinates >> 28) & 1) * 2 - 1
        if np.random.random() < self.augment.get("horizontal_flip", 0):
            decoded_events[:, 0] = self.hw[1] - 1 - decoded_events[:, 0]
        time_scale_range = self.augment.get("time_scale")
        if time_scale_range:
            decoded_events[:, 2] *= np.random.uniform(*time_scale_range)
        return {
            "events": torch.from_numpy(decoded_events.copy()),
            "t0": float(decoded_events[0, 2]), "t1": float(decoded_events[-1, 2]),
            "hw": self.hw,
        }
