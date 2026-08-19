# 日志、checkpoint 与实验目录

所有主训练入口统一使用 `utils/run_layout.py`。

## 目录规范

```text
runs/<task>/<experiment>/
  config.yaml
  checkpoints/
  tensorboard/
  artifacts/
```

示例：

```text
runs/pretrain/tespec_m/
runs/depth/mvsec_tespec_m/
```

## Checkpoint 规则

### TESPEC pretraining

- `checkpoints/last.ckpt`：按 `checkpoint_every_steps` 覆盖；
- `checkpoints/best.ckpt`：validation loss 改善时覆盖；
- `checkpoints/step_XXXXXXX.ckpt`：稀疏 milestone，主配置每 100k 一次；
- `keep_milestones` 控制最多保留多少个 step checkpoint。

### MVSEC depth

只保留：

- `last.ckpt`
- `best.ckpt`

不再每个 epoch 保留重复 checkpoint。

## TensorBoard

TensorBoard event 只写入 `tensorboard/`。当前环境若没有安装 tensorboard，训练入口使用 no-op SummaryWriter 并打印一次 warning；这只影响可视化，不影响训练 forward/backward/checkpoint。

## 清理原则

- `runs/`、`.cache/`、`.pytest_cache/`、`__pycache__/` 不进入版本控制；
- 不在模型/数据源码目录生成临时 profile 文件；
- 不自动删除 `best.ckpt`、`last.ckpt`；
- 清理 TensorBoard 时只删除对应 experiment 的 `tensorboard/events.out.tfevents.*`，不要混删 checkpoint。

## DDP collective invariants

- metric `all_reduce` is executed by every rank before rank-0-only TensorBoard I/O;
- validation forward uses the underlying module rather than the DDP wrapper and
  only globally reduces final metric sums/counts;
- checkpoint files are written by rank 0, followed by an all-rank barrier before
  training resumes;
- `best_validation` is serialized/restored with checkpoints.
