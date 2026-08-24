# MVSEC 10k-vs-random A/B comparison

The repository includes a controlled downstream comparison for the 10k TESPEC
checkpoint against random encoder initialization.

## Scientific control

Within each protocol, the two configurations are identical except for:

- `pretrained_backbone`;
- `depth.pretrained_components`;
- run/variant names.

The pretrained branch loads `backbone + neck` from the configured TESPEC 10k
checkpoint. The random branch constructs the same M architecture without loading
SSL tensors. Both branches use the same training seed (`3407`) and explicit
encoder/adapter/DPT initialization seeds, the same MVSEC split, DPT head,
optimizer, schedule, event window and event cap.

Two protocols are provided:

- `finetune`: backbone, neck, adapter and DPT head are trainable. This measures
  final downstream benefit after full fine-tuning.
- `probe`: backbone+neck and DPT head are frozen; only the spatial adapter is
  trained. This is intentionally more sensitive to representation quality.

## Four-GPU parallel runner

The default command now runs **all four training jobs concurrently**, one child
process per GPU:

```text
GPU 0 -> finetune / pretrained_10k
GPU 1 -> finetune / random
GPU 2 -> probe    / pretrained_10k
GPU 3 -> probe    / random
```

Recommended launch:

```bash
./scripts/run_mvsec_10k_vs_random.sh --gpus 0,1,2,3
```

`--gpus` accepts comma-separated physical GPU IDs or GPU UUIDs. If it is omitted,
the runner uses the current `CUDA_VISIBLE_DEVICES` list; when that variable is
unset it defaults to `0,1,2,3`. Each child receives a single-entry
`CUDA_VISIBLE_DEVICES`, so `train_mvsec_depth.py` continues to use its normal
`cuda:0` logic while being isolated to one physical card.

For schedulers that already expose exactly four devices, this is also sufficient:

```bash
CUDA_VISIBLE_DEVICES=2,3,6,7 ./scripts/run_mvsec_10k_vs_random.sh
```

The four child processes are all spawned before the runner starts polling them.
If any training child exits non-zero, the runner terminates the remaining active
children and propagates the failure. Evaluation/report generation begins only
after all selected training jobs finish successfully.

To run only one protocol, select it explicitly; its pretrained/random pair still
runs concurrently on the first two selected GPUs:

```bash
./scripts/run_mvsec_10k_vs_random.sh --protocol finetune --gpus 0,1
./scripts/run_mvsec_10k_vs_random.sh --protocol probe --gpus 2,3
```

If MVSEC, the TESPEC checkpoint, or the KITTI DPT checkpoint are stored elsewhere,
pass `--mvsec-root PATH`, `--pretrained-checkpoint PATH`, and/or
`--dpt-checkpoint PATH`.

## Pipeline smoke

Before spending time on the full experiment, run the same four-way scheduling
with small train/validation limits:

```bash
./scripts/run_mvsec_10k_vs_random.sh \
  --gpus 0,1,2,3 --smoke --overwrite
```

`--smoke` is only an execution/checkpoint/evaluation test. Its metric ranking is
not a scientific result.

A command/config/GPU mapping check that does not open the MVSEC dataset can be
run with:

```bash
./scripts/run_mvsec_10k_vs_random.sh --gpus 0,1,2,3 --dry-run
```

## Outputs

Training runs are written under `runs/depth_ablation/`. The comparison runner
writes to `runs/depth_ablation/comparison_10k_vs_random/`:

- generated effective YAMLs;
- full-validation evaluation JSON;
- comparison CSV;
- comparison JSON;
- `summary.json` (including dry-run GPU mappings).

For RMSE/AbsRel/SILog lower is treated as better; for delta1/delta2/delta3
higher is treated as better. `relative_improvement_percent` is signed so that a
positive value always favors the 10k pretrained encoder.

## Lightweight shared readout bottleneck

The active downstream configs use `depth.adapter_readout_bottleneck_channels: 128`.
`DPTSpatialAdapter` keeps four independent spatial channel adapters, but the four
old full-width readout projections have been removed.  Each adapted map is mean
pooled and passed through the *same* `1024 -> 128 -> 1024` bottleneck.  The DPT
receives the same four `[B,1024]` readout tokens and the same native spatial
shapes as before, so no KITTI DPT tensor/key layout changes are required.

For the M configuration (`in=96`, spatial hidden width `192`) this reduces the
adapter from about 5.064M parameters to about 1.129M; the shared readout itself
is 263,296 parameters.

Convenience launchers:

```bash
# Two concurrent full-finetune branches on two GPUs.
./scripts/run_mvsec_bottleneck_finetune.sh --gpus 0,1 [other runner args]

# Four concurrent finetune/probe x pretrained/random branches.
./scripts/run_mvsec_bottleneck_suite.sh --gpus 0,1,2,3 [other runner args]
```

The wrappers use the existing process-level GPU isolation runner: every child
receives one distinct `CUDA_VISIBLE_DEVICES`, so experiments run concurrently
without changing the single-GPU numerical path inside `train_mvsec_depth.py`.
