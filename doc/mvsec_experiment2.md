# MVSEC Experiment 2: discriminative learning rates

Experiment 1 established the controlled TESPEC-10k-vs-random comparison with a
single `1e-4` learning rate for every trainable module. Experiment 2 tests the
hypothesis that full fine-tuning updates the pretrained event encoder too
aggressively and that a smaller encoder LR preserves transferable structure.

## Experimental design

Experiment 2 keeps the Experiment-1 finetune data split, model, seeds, DPT
checkpoint, event window, event cap, optimizer family, weight decay, batch size,
precision and six-epoch schedule. Only the optimizer learning-rate grouping is
changed. Within each recipe, pretrained and random branches are still identical
except for loading TESPEC weights into `backbone + neck`.

Two recipes are evaluated in one four-GPU launch:

| recipe | backbone + neck | spatial adapter | DPT head |
| --- | ---: | ---: | ---: |
| conservative | `1e-5 -> 1e-7` | `1e-4 -> 1e-6` | `2e-5 -> 2e-7` |
| moderate | `2e-5 -> 2e-7` | `1e-4 -> 1e-6` | `5e-5 -> 5e-7` |

Each arrow is the initial LR to its group-specific cosine minimum over six
epochs. This keeps the same 100:1 LR decay ratio used by Experiment 1 while
allowing different modules to start at different scales.

The four default jobs are:

```text
GPU 0 -> conservative / pretrained_10k
GPU 1 -> conservative / random
GPU 2 -> moderate     / pretrained_10k
GPU 3 -> moderate     / random
```

For the server layout previously used for Experiment 1:

```bash
python scripts/run_mvsec_experiment2_discriminative_lr.py \
  --overwrite --gpus 2,3,4,5
```

Equivalent shell wrapper:

```bash
./scripts/run_mvsec_experiment2_discriminative_lr.sh \
  --overwrite --gpus 2,3,4,5
```

If assets are not at the configured paths, use the same overrides as Experiment
1:

```bash
./scripts/run_mvsec_experiment2_discriminative_lr.sh \
  --gpus 2,3,4,5 --overwrite \
  --mvsec-root /path/to/MVSEC \
  --pretrained-checkpoint /path/to/tespec_m_10k.ckpt \
  --dpt-checkpoint /path/to/dinov2_vitl14_kitti_dpt_head.pth
```

A two-job run for one recipe is also supported:

```bash
./scripts/run_mvsec_experiment2_discriminative_lr.sh \
  --recipe conservative --gpus 2,3 --overwrite
```

## Validation before a full run

Configuration/checkpoint/GPU mapping only:

```bash
./scripts/run_mvsec_experiment2_discriminative_lr.sh \
  --gpus 2,3,4,5 --dry-run
```

Small pipeline smoke using the real dataset and checkpoints:

```bash
./scripts/run_mvsec_experiment2_discriminative_lr.sh \
  --gpus 2,3,4,5 --smoke --overwrite
```

`--smoke` is not a scientific comparison; it only exercises data loading,
forward/backward, checkpoint creation and evaluation.

## Outputs

Runs are stored under `runs/depth_ablation/` with unique Experiment-2 names. The
runner writes reports to:

```text
runs/depth_ablation/experiment2_discriminative_lr/
```

including generated effective configs, per-recipe evaluation JSON, comparison
CSV/JSON, and a top-level `summary.json` containing LR recipes and GPU mapping.
TensorBoard also logs each optimizer group's learning rate under `lr/encoder`,
`lr/adapter`, and `lr/dpt`.

## Interpretation

The main comparison is not simply which recipe gives the smallest RMSE. Check
whether pretrained continues to beat random under the same recipe and whether
the pretrained best epoch moves later than Experiment 1. A larger and more
stable pretrained-vs-random gap under reduced encoder LR supports the hypothesis
that Experiment 1 was partially erasing the pretrained representation during
full fine-tuning.
