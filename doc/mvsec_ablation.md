# MVSEC 10k-vs-random A/B comparison

The repository includes a controlled downstream comparison for the 10k TESPEC
checkpoint against random encoder initialization.

## Scientific control

Within each protocol, the two configurations are identical except for:

- `pretrained_backbone`;
- `depth.pretrained_components`;
- run/variant names.

The pretrained branch loads `backbone + neck` from
`pretrained/tespec_m_10k_best.ckpt`. The random branch constructs the same M
architecture without loading SSL tensors. Both branches use the same training
seed (`3407`) and explicit encoder/adapter/DPT initialization seeds, the same
MVSEC split, DPT head, optimizer, schedule, event window and event cap.

Two protocols are provided:

- `finetune`: backbone, neck, adapter and DPT head are trainable. This measures
  final downstream benefit after full fine-tuning.
- `probe`: backbone+neck and DPT head are frozen; only the spatial adapter is
  trained. This is intentionally more sensitive to representation quality.

The default one-command experiment is the requested full-finetuning A/B pair:

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/run_mvsec_10k_vs_random.sh --protocol finetune
```

Run the representation probe with:

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/run_mvsec_10k_vs_random.sh --protocol probe
```

Run both protocols sequentially with `--protocol both`.

If MVSEC or the KITTI DPT checkpoint are stored elsewhere, pass
`--mvsec-root PATH` and/or `--dpt-checkpoint PATH`. The uploaded 10k TESPEC
checkpoint is included at the default path; `--pretrained-checkpoint PATH` can
override it.

## Pipeline smoke

Before spending time on the full experiment, the same A/B pipeline can be
executed on two train/validation batches:

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/run_mvsec_10k_vs_random.sh \
  --protocol finetune --smoke --overwrite
```

`--smoke` is only an execution/checkpoint/evaluation test. Its metric ranking is
not a scientific result.

## Outputs

Training runs are written under `runs/depth_ablation/`. The comparison runner
writes to `runs/depth_ablation/comparison_10k_vs_random/`:

- generated effective YAMLs;
- full-validation evaluation JSON;
- comparison CSV;
- comparison JSON;
- `summary.json`.

For RMSE/AbsRel/SILog lower is treated as better; for delta1/delta2/delta3
higher is treated as better. `relative_improvement_percent` is signed so that a
positive value always favors the 10k pretrained encoder.
