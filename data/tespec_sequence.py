"""Fixed-time, stream-contiguous GEN1 sequences for TESPEC-style pretraining."""
from __future__ import annotations

import hashlib
import math
import os
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .event_dataset import RAW_DTYPE, _dat_header, _relative_timestamps, _unwrap_timestamps_int64


@dataclass
class TESPECSequenceBatch:
    stage_events: list[torch.Tensor]
    stage_ptrs: list[torch.Tensor]
    stage_t0: torch.Tensor
    stage_t1: torch.Tensor
    sensor_hw: torch.Tensor
    continuation: torch.Tensor
    stream_ids: torch.Tensor
    # Host metadata mirrors constants already known by the collate function.
    # Keeping these as Python values avoids CUDA scalar reads for tensor shape
    # allocation; event data and packed pointers remain device tensors.
    sensor_size: tuple[int, int]
    stage_duration_us: float

    @property
    def sequence_length(self) -> int:
        return len(self.stage_events)

    @property
    def batch_size(self) -> int:
        return int(self.sensor_hw.shape[0])

    def pin_memory(self):
        """Make DataLoader(pin_memory=True) effective for this custom batch."""
        return TESPECSequenceBatch(
            [x.pin_memory() for x in self.stage_events],
            [x.pin_memory() for x in self.stage_ptrs],
            self.stage_t0.pin_memory(),
            self.stage_t1.pin_memory(),
            self.sensor_hw.pin_memory(),
            self.continuation.pin_memory(),
            self.stream_ids.pin_memory(),
            self.sensor_size,
            self.stage_duration_us,
        )

    def to(self, device, non_blocking=True):
        return TESPECSequenceBatch(
            [x.to(device, non_blocking=non_blocking) for x in self.stage_events],
            [x.to(device, non_blocking=non_blocking) for x in self.stage_ptrs],
            self.stage_t0.to(device, non_blocking=non_blocking),
            self.stage_t1.to(device, non_blocking=non_blocking),
            self.sensor_hw.to(device, non_blocking=non_blocking),
            self.continuation.to(device, non_blocking=non_blocking),
            self.stream_ids.to(device, non_blocking=non_blocking),
            self.sensor_size,
            self.stage_duration_us,
        )


class GEN1TESPECSequenceDataset(Dataset):
    """Index non-overlapping fixed-time sequences while preserving file continuity.

    Each item contains ``sequence_length`` consecutive stages of exactly
    ``stage_duration_ms``. Items from the same recording are also consecutive, so a
    stream-aware batch sampler can carry recurrent model/target state across optimizer
    steps.  Invalid chunks reset continuity rather than silently bridging a time gap.
    """

    def __init__(
        self,
        root,
        split="train",
        sensor_hw=(240, 304),
        stage_duration_ms=50.0,
        sequence_length=15,
        min_events_per_stage=64,
        max_events_per_stage=30000,
        cache_dir=".cache/gen1_tespec_indices",
        cache_indices=True,
        augment=None,
        max_open_files=8,
    ):
        self.root = Path(root)
        self.split = str(split)
        self.hw = tuple(map(int, sensor_hw))
        self.stage_duration_us = int(round(float(stage_duration_ms) * 1000.0))
        self.sequence_length = int(sequence_length)
        self.min_events_per_stage = int(min_events_per_stage)
        self.max_events_per_stage = int(max_events_per_stage)
        self.augment = augment or {}
        self.max_open_files = int(max_open_files)
        self._maps = OrderedDict()
        if self.stage_duration_us <= 0 or self.sequence_length <= 0:
            raise ValueError("stage duration and sequence length must be positive")
        if self.min_events_per_stage <= 0 or self.max_events_per_stage < self.min_events_per_stage:
            raise ValueError("invalid per-stage event limits")

        event_files = sorted((self.root / self.split).glob("*_td.dat"))
        if not event_files:
            raise FileNotFoundError(f"No *_td.dat under {self.root / self.split}")
        self.files = np.asarray([str(p) for p in event_files], dtype=object)
        self.offsets = np.asarray([_dat_header(str(p))[0] for p in event_files], dtype=np.int64)

        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        signature = "|".join(map(str, event_files)) + f"/{self.stage_duration_us}/{self.sequence_length}/{self.min_events_per_stage}"
        key = hashlib.sha1(signature.encode()).hexdigest()[:16]
        cache_file = cache / f"{self.split}_{key}.npz"
        self.cache_file = cache_file
        if cache_indices and cache_file.exists():
            cached = np.load(cache_file, allow_pickle=False)
            self.record_file = cached["record_file"]
            self.boundaries = cached["boundaries"]
            self.first_offsets_us = cached["first_offsets_us"]
            self.continuation = cached["continuation"].astype(bool)
        else:
            record_file, boundaries, first_offsets, continuation = [], [], [], []
            for file_index, event_file in enumerate(event_files):
                data_offset, event_count = _dat_header(str(event_file))
                raw = np.memmap(str(event_file), mode="r", offset=data_offset, dtype=RAW_DTYPE, shape=(event_count,))
                unwrapped = _unwrap_timestamps_int64(raw["t"])
                if not len(unwrapped):
                    continue
                relative = unwrapped - unwrapped[0]
                complete_stages = int(relative[-1] // self.stage_duration_us)
                previous_end_stage = None
                for start_stage in range(0, max(0, complete_stages - self.sequence_length + 1), self.sequence_length):
                    edge_times = (start_stage + np.arange(self.sequence_length + 1, dtype=np.int64)) * self.stage_duration_us
                    edge_indices = np.searchsorted(relative, edge_times, side="left").astype(np.int64)
                    counts = np.diff(edge_indices)
                    valid = bool(np.all(counts >= self.min_events_per_stage))
                    if not valid:
                        previous_end_stage = None
                        continue
                    offsets = np.asarray([
                        int(relative[edge_indices[j]] - edge_times[j])
                        for j in range(self.sequence_length)
                    ], dtype=np.int64)
                    record_file.append(file_index)
                    boundaries.append(edge_indices)
                    first_offsets.append(offsets)
                    continuation.append(previous_end_stage == start_stage)
                    previous_end_stage = start_stage + self.sequence_length
            if not record_file:
                raise RuntimeError("GEN1 TESPEC index contains no valid fixed-time sequences")
            self.record_file = np.asarray(record_file, dtype=np.int32)
            self.boundaries = np.asarray(boundaries, dtype=np.int64)
            self.first_offsets_us = np.asarray(first_offsets, dtype=np.int64)
            self.continuation = np.asarray(continuation, dtype=bool)
            if cache_indices:
                # Write atomically so an interrupted process never leaves a partial
                # cache under the final filename. DDP additionally serializes cache
                # construction to rank 0 in ``train_pretrain.py``.
                temporary = cache_file.parent / f".{cache_file.name}.{os.getpid()}.tmp.npz"
                try:
                    np.savez_compressed(
                        temporary,
                        record_file=self.record_file,
                        boundaries=self.boundaries,
                        first_offsets_us=self.first_offsets_us,
                        continuation=self.continuation.astype(np.uint8),
                    )
                    os.replace(temporary, cache_file)
                finally:
                    if temporary.exists():
                        temporary.unlink()

        self.records_by_file = [[] for _ in self.files]
        for record_index, file_index in enumerate(self.record_file.tolist()):
            self.records_by_file[int(file_index)].append(record_index)

    def __len__(self):
        return len(self.record_file)

    def _map(self, file_index: int):
        path = str(self.files[file_index])
        if path in self._maps:
            self._maps.move_to_end(path)
            return self._maps[path]
        event_map = np.memmap(path, mode="r", offset=int(self.offsets[file_index]), dtype=RAW_DTYPE)
        self._maps[path] = event_map
        if len(self._maps) > self.max_open_files:
            self._maps.popitem(last=False)
        return event_map

    @staticmethod
    def _decode(raw_events, first_offset_us, stage_duration_us, hw, max_events):
        count = len(raw_events)
        if count > max_events:
            selection = np.linspace(0, count - 1, max_events, dtype=np.int64)
            raw_events = raw_events[selection]
            count = len(raw_events)
        packed = raw_events["packed"].astype(np.int64, copy=False)
        events = np.empty((count, 4), dtype=np.float32)
        events[:, 0] = packed & 0x3FFF
        events[:, 1] = (packed >> 14) & 0x3FFF
        events[:, 2] = _relative_timestamps(raw_events["t"]) + float(first_offset_us)
        events[:, 2] = np.clip(events[:, 2], 0.0, float(stage_duration_us) - 1e-3)
        events[:, 3] = ((packed >> 28) & 1) * 2 - 1
        return events

    def __getitem__(self, index):
        file_index = int(self.record_file[index])
        event_map = self._map(file_index)
        bounds = self.boundaries[index]
        flip = np.random.random() < float(self.augment.get("horizontal_flip", 0.0))
        stages = []
        for stage in range(self.sequence_length):
            raw = event_map[int(bounds[stage]) : int(bounds[stage + 1])]
            decoded = self._decode(
                raw,
                self.first_offsets_us[index, stage],
                self.stage_duration_us,
                self.hw,
                self.max_events_per_stage,
            )
            if flip:
                decoded[:, 0] = self.hw[1] - 1 - decoded[:, 0]
            stages.append(torch.from_numpy(decoded.copy()))
        return {
            "stages": stages,
            "t0": 0.0,
            "t1": float(self.stage_duration_us),
            "hw": self.hw,
            "continuation": bool(self.continuation[index]),
            "stream_id": file_index,
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_maps"] = OrderedDict()
        return state


class TESPECStreamBatchSampler(Sampler[list[int]]):
    """Keep one recording per batch lane and advance every lane sequentially."""

    def __init__(self, dataset: GEN1TESPECSequenceDataset, batch_size: int, *, rank=0, world_size=1, shuffle_streams=True, seed=3407, drop_last=True):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.shuffle_streams = bool(shuffle_streams)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def _file_order(self):
        files = [i for i, records in enumerate(self.dataset.records_by_file) if records]
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle_streams:
            rng.shuffle(files)
        return files[self.rank :: self.world_size]

    def __iter__(self):
        file_order = self._file_order()
        next_file = 0
        lanes = []
        for _ in range(self.batch_size):
            if next_file >= len(file_order):
                break
            file_index = file_order[next_file]
            next_file += 1
            lanes.append([file_index, 0])
        while lanes:
            if self.drop_last and len(lanes) < self.batch_size:
                return
            batch = [self.dataset.records_by_file[file_index][position] for file_index, position in lanes]
            yield batch
            new_lanes = []
            for file_index, position in lanes:
                position += 1
                if position < len(self.dataset.records_by_file[file_index]):
                    new_lanes.append([file_index, position])
                elif next_file < len(file_order):
                    replacement = file_order[next_file]
                    next_file += 1
                    new_lanes.append([replacement, 0])
            lanes = new_lanes

    def __len__(self):
        local_records = sum(len(self.dataset.records_by_file[i]) for i in self._file_order())
        if self.drop_last:
            return local_records // self.batch_size
        return math.ceil(local_records / self.batch_size)


def tespec_sequence_collate(samples: list[dict]) -> TESPECSequenceBatch:
    if not samples:
        raise ValueError("cannot collate an empty TESPEC batch")
    sequence_length = len(samples[0]["stages"])
    if any(len(sample["stages"]) != sequence_length for sample in samples):
        raise ValueError("all TESPEC samples must have the same sequence length")
    stage_events, stage_ptrs = [], []
    for stage in range(sequence_length):
        values = [sample["stages"][stage] for sample in samples]
        counts = torch.tensor([len(value) for value in values], dtype=torch.long)
        stage_events.append(torch.cat(values, dim=0))
        stage_ptrs.append(torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0))))
    return TESPECSequenceBatch(
        stage_events=stage_events,
        stage_ptrs=stage_ptrs,
        stage_t0=torch.tensor([sample["t0"] for sample in samples], dtype=torch.float32),
        stage_t1=torch.tensor([sample["t1"] for sample in samples], dtype=torch.float32),
        sensor_hw=torch.tensor([sample["hw"] for sample in samples], dtype=torch.long),
        continuation=torch.tensor([sample["continuation"] for sample in samples], dtype=torch.bool),
        stream_ids=torch.tensor([sample["stream_id"] for sample in samples], dtype=torch.long),
        sensor_size=(
            max(int(sample["hw"][0]) for sample in samples),
            max(int(sample["hw"][1]) for sample in samples),
        ),
        stage_duration_us=float(samples[0]["t1"] - samples[0]["t0"]),
    )
