# MVSEC Experiment 3: ViT-S/14 DPT size/interface ablation

Experiment 3 keeps the strongest aggressive discriminative-LR recipe from
Experiment 2 and changes the downstream DPT interface from ViT-L/14 to
ViT-S/14.  The controlled pair is:

```text
pretrained_10k: TESPEC-M 10k backbone+neck -> 384-wide adapter -> ViT-S/14 DPT
random:         random TESPEC-M encoder    -> 384-wide adapter -> ViT-S/14 DPT
```

Both branches use the same dataset, optimizer settings, adapter/DPT
initialization seeds and ViT-S/14 KITTI DPT checkpoint.  They differ only in
whether backbone+neck are loaded from the TESPEC checkpoint.

## One-command two-GPU run

The shell wrapper matches the Experiment-2 runner style:

```bash
./scripts/run_mvsec_experiment3_vits14.sh \
  --overwrite --gpus 2,3
```

GPU mapping is deterministic:

```text
GPU 2 -> vits14_aggressive / pretrained_10k
GPU 3 -> vits14_aggressive / random
```

Asset overrides are available when the server paths differ from the checked-in
configs:

```bash
./scripts/run_mvsec_experiment3_vits14.sh \
  --overwrite --gpus 2,3 \
  --mvsec-root /path/to/MVSEC \
  --pretrained-checkpoint /path/to/tespec_m_10k_best.ckpt \
  --dpt-checkpoint /path/to/dinov2_vits14_kitti_dpt_head.pth
```

## Four GPUs / multiple controlled repetitions

`--seeds` expands the study into independent A/B pairs while preserving strict
control inside each pair.  For each explicit seed `S`, the runner uses:

```text
training.seed                  = S
encoder_initialization_seed    = S
adapter_initialization_seed    = S + 1
dpt_initialization_seed        = S + 2
```

For example, two repetitions occupy four GPUs concurrently:

```bash
./scripts/run_mvsec_experiment3_vits14.sh \
  --overwrite \
  --seeds 3407,3417 \
  --gpus 2,3,4,5
```

The mapping is:

```text
GPU 2 -> seed3407 / pretrained_10k
GPU 3 -> seed3407 / random
GPU 4 -> seed3417 / pretrained_10k
GPU 5 -> seed3417 / random
```

Explicit-seed run names receive `_seed<S>` so repetitions cannot overwrite one
another.  Omitting `--seeds` preserves the original Experiment-3 run names.

## Validation and smoke

Configuration/checkpoint/GPU mapping only:

```bash
./scripts/run_mvsec_experiment3_vits14.sh \
  --dry-run --gpus 2,3
```

Small real-data pipeline smoke:

```bash
./scripts/run_mvsec_experiment3_vits14.sh \
  --smoke --overwrite --gpus 2,3 \
  --mvsec-root /path/to/MVSEC
```

`--smoke` appends `_smoke` to the generated run names and is only an execution
check; its metrics must not be treated as scientific results.

Before any training process is launched, the runner strict-loads the configured
DPT file into a ViT-S/14 decoder and requires:

```text
feature_dim          = 384
reassembly channels  = [48, 96, 192, 384]
decode tensors       = 56
```

After training, every `best.ckpt` is checked again.  The runner rejects stale
legacy adapters, non-`vits14` effective configs, adapter output widths other
than 384, and ViT-L-shaped DPT readout/reassembly tensors before evaluation.

## Reports

Default reports are written to:

```text
runs/depth_ablation/experiment3_vits14_dpt/
```

The directory contains generated effective configs, per-pair evaluation JSON,
comparison CSV/JSON and a top-level `summary.json`.  For a multi-seed run, each
seed gets a separate protocol key such as `vits14_aggressive_seed3417`.
