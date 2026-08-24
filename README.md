# EventRepresent: causal event pretraining + DPT depth

当前工程以 raw-event DGA backbone 为主体，主预训练入口已经重构为**因果、流连续的 TESPEC 风格 masked intensity reconstruction**，下游 MVSEC 使用保留原生 P2/P4/P8/P16 的 DPT adapter。

开始阅读/修改工程时请按顺序查看：

1. `record.md`：当前修改状态、限制、测试结果；
2. `doc/framework.md`：模型数据流；
3. `doc/ssl.md`：当前预训练协议；
4. `doc/logging.md`：日志目录；
5. `AGENTS.md`：后续 agent/开发规则。

## 当前主配置

```text
configs/backbone_s.yaml       configs/pretrain_s.yaml       configs/mvsec_depth_s.yaml
configs/backbone_m.yaml       configs/pretrain_m.yaml       configs/mvsec_depth_m.yaml
configs/backbone_l.yaml       configs/pretrain_l.yaml       configs/mvsec_depth_l.yaml
```

请先把配置中的 `/tmp/gen1`、`/tmp/MVSEC` 和 DPT checkpoint 路径替换为实际数据/权重位置。

## 预训练

```bash
python train_pretrain.py --config configs/pretrain_m.yaml
```

多卡：

```bash
torchrun --standalone --nproc_per_node=4 train_pretrain.py --config configs/pretrain_m.yaml
```

输出：

```text
runs/pretrain/tespec_m/
  config.yaml
  checkpoints/{last.ckpt,best.ckpt,step_*.ckpt}
  tensorboard/
  artifacts/
```

## MVSEC depth

```bash
python train_mvsec_depth.py --config configs/mvsec_depth_m.yaml
```

当前 DPT event adapter 保留 P2/P4/P8/P16 原生空间尺度，不再把四层压到统一 P16 token grid。四层空间特征各自做 channel adaptation，但 global readout 现在共享一个 `1024→128→1024` bottleneck，不再包含四个独立的 `1024→1024` Linear。`depth.adapter_readout_bottleneck_channels` 可调整 bottleneck 宽度，默认 128。

两卡并行完成 pretrained-vs-random 全量微调：

```bash
./scripts/run_mvsec_bottleneck_finetune.sh \
  --gpus 0,1 \
  --mvsec-root /path/to/MVSEC \
  --pretrained-checkpoint /path/to/step_0010000.ckpt \
  --dpt-checkpoint /path/to/dinov2_vitl14_kitti_dpt_head.pth
```

四卡并行完成 finetune/probe × pretrained/random 全套实验：

```bash
./scripts/run_mvsec_bottleneck_suite.sh --gpus 0,1,2,3 \
  --mvsec-root /path/to/MVSEC \
  --pretrained-checkpoint /path/to/step_0010000.ckpt \
  --dpt-checkpoint /path/to/dinov2_vitl14_kitti_dpt_head.pth
```

先做一键回归测试：

```bash
./scripts/test_bottleneck_adapter.sh
# 如需额外跑预训练 Gloo multiprocessing bookkeeping：
RUN_DDP_TESTS=1 ./scripts/test_bottleneck_adapter.sh
```

## Debug

```bash
python -m compileall -q .
EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests
```

CUDA/DGA 的最终性能与显存必须在目标 GPU 上额外验证；CPU/reference 测试不等价于 CUDA kernel 验证。

## MVSEC Experiment 2: discriminative LR

完整说明见 `doc/mvsec_experiment2_discriminative_lr.md`。四卡 smoke：

```bash
python scripts/run_mvsec_experiment2_discriminative_lr.py \
  --smoke --overwrite --gpus 2,3,4,5 \
  --mvsec-root /path/to/MVSEC \
  --pretrained-checkpoint /path/to/tespec_m_10k_best.ckpt \
  --dpt-checkpoint /path/to/dinov2_vitl14_kitti_dpt_head.pth
```

正式实验去掉 `--smoke`。runner 会在评估前验证新 checkpoint 必须使用
`spatial_adapter.readout_bottleneck.*`，防止历史四路 readout checkpoint 混入结果。
