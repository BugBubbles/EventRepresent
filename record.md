# Project modification record

> **阅读顺序**：任何后续开发/调试先读本文件，再读 `doc/`。本记录描述的是当前有效实现；旧 stage1/stage2/stage3 配置代表历史实验，不应反向推断当前预训练代码。

## 2026-08-18：TESPEC 因果预训练、DPT 原生金字塔与工程清理

### 1. 修改目标

本轮针对以下问题重构：

1. 旧工程测试/日志过多且运行目录无统一层级；
2. P2/P4/P8/P16 在进入 DPT 前全部被 resize 到 P16，真实空间金字塔被破坏；
3. 旧预训练一次性读取整个 visible interval，再同时预测多个较早时间目标，存在非因果信息泄露；
4. 旧实现并没有形成逐 stage 的 recurrent TESPEC 学习，也没有跨 optimizer step 保存流状态；
5. MVSEC dataloader 存在 20 ms 时间窗硬编码；
6. 缺少当前统一的 S/M/L backbone + TESPEC + DPT 配置；
7. 缺少可持续维护的工程修改记录和 agent 工作规范。

---

## 2. 当前有效预训练机制

### 2.1 固定时间 stage 与流连续 batch

新增 `data/tespec_sequence.py`：

- `GEN1TESPECSequenceDataset` 不再按固定事件数构造预训练窗口，而按 **固定时间**建立 stage；主配置为 `stage_duration_ms: 50.0`。
- 一个训练 sample 包含 `sequence_length: 15` 个连续、非重叠 stage。
- `TESPECStreamBatchSampler` 给每个 batch lane 固定一条 recording，并按时间顺序推进。当前 recording 用完后才换下一条流。
- 每个 sample 返回 `continuation`；若中间出现事件不足的无效 stage 或换流，recurrent/DynamicImage state 必须 reset，禁止跨时间缺口传播状态。
- 为控制显存，允许对单 stage 的事件数做**按时间顺序的均匀下采样**，但 stage 的物理时长仍保持 50 ms。
- GEN1 timestamp 先以 int64 解绕，再转换为 stage-local 微秒时间，避免 uint32 wrap 和大绝对时间戳转 float32 的精度问题。

### 2.2 因果约束

`train_pretrain.py` 现在逐 stage 调用一次模型：

```text
stage i full events ──► DynamicImage target update
        │
        └─ spatial tube mask 删除 masked-patch events
                         │
                         ▼
                  EventBackbone(stage i)
                         │ recurrent latent
                         ▼
                  EventBackbone(stage i+1)
```

重要不变量：

- 预测 stage `i` 的图像时，模型只能看到 stage `i` 的未遮挡事件以及过去传来的 recurrent state；
- stage `i+1` 的事件在 stage `i` forward 结束前不会被读取；
- 同一个 15-stage sequence 使用同一个 patch tube mask；
- target 可由当前 stage 的完整事件更新，但 mask 区域事件不会进入 backbone，因此被遮挡区域只能通过上下文和历史状态恢复。

旧的 `visible/future + 一次输出 10 帧 DynamicImage + future voxel` 主预训练路径已被新的因果重建主路径替代。

### 2.3 跨 stage / 跨 optimizer step 的长状态

`models/event_backbone.py` 增加 `recurrent_state` / `recurrent_reset`：

- learned latent tokens 仍是新流初始状态；
- 当前 50 ms stage 的最后一组 global latent `Z4` 作为下一 stage 的初始 latent；
- `BackboneOutput.recurrent_state` 显式返回该状态；
- 相邻 optimizer step 若 `continuation=True`，trainer 继续使用上一步的 state；若换流/有时间缺口则 reset。

DynamicImage target state 也以相同规则跨 stage、跨 optimizer step 延续。

**显存折中**：S/M/L 主配置默认 `tbptt_stages: 1`。也就是数值状态长期延续，但计算图每 50 ms detach；这样可在有限显存下保留长期 memory，而不会把 15×50 ms 乃至跨 step 的整个 autograd graph 留在显存。若在更大显存设备上研究跨 stage 梯度，可提高 `tbptt_stages`，但需要重新测显存和训练稳定性。

### 2.4 TESPEC DynamicImage target

重写 `strategies/tespec.py`：

- 每个 50 ms stage 内按 `bin_size_ms: 5.0` 更新状态；
- decay 使用 bin 中**实际事件数量 `n`**，而不是 signed accumulation 抵消后的幅值；
- 主配置：`cutoff_frequency=5.0`、`normalization_factor=5000.0`、`contrast_threshold=1.0`；
- state 直接跨 stage/sequence step 保留；只有 stream reset 时清零。

因此正负事件在同一像素完全抵消时，状态仍会因为该 bin 确实发生了事件而按 `n` 衰减。对应行为由 `tests/test_tespec_pretraining.py` 固定。

### 2.5 tube mask 与重建 loss

- spatial patch 默认 `32×32`，mask ratio 0.50；
- 同一 sequence 复用同一随机 mask；
- raw-event 输入在 backbone 前真正删除 masked patch 中的事件；
- `SpatialPyramidNeck` 在 masked spatial cells 使用 trainable mask embedding，避免把零密度误当成普通可见特征；
- `TESPECImageDecoder` 从原生 P2/P4/P8/P16 做轻量 top-down fusion，只输出**当前 stage 的一个 intensity image**；
- `TESPECMAELoss` 对 target patch 做局部均值/方差标准化，只在 masked patch 计算 MSE。

当前 pretraining decoder 设计为明显小于 encoder，用于降低“强 decoder 吞掉 representation gap”的风险。

---

## 3. DPT 原生 P2/P4/P8/P16 接口

### 3.1 已删除的错误数据流

旧逻辑：

```text
P2 ┐
P4 ├─ 全部 resize 到 P16 token grid ─► DPT 再 ×4/×2/×1/÷2 重建尺度
P8 ┤
P16┘
```

该路径会先抹掉 P2/P4/P8 的真实高分辨率信息。

### 3.2 当前数据流

`models/event_depth.py::DPTSpatialAdapter`：

- 四层分别只做 channel adaptation 到 1024；
- **不做空间 resize**；
- 返回每层 tokens、learned global readout token、以及 `spatial_shapes=[(H2,W2),(H4,W4),(H8,W8),(H16,W16)]`。

`models/kitti_dpt.py`：

- 保留原 KITTI DPT 的 parameter layout（`state_dict` 仍为 56 个 tensors），因此原 DPT checkpoint 可 strict load；
- legacy equal-grid ViT path 仍保留原 reassemble resize layers；
- event native-pyramid path 使用每层真实 `(H,W)` reshape，并**跳过**为同尺度 ViT token 准备的 ×4/×2/÷2 resize；
- readout/project/convs/fusion/depth head 继续使用；
- coarse-to-fine fusion 显式指定下一层尺寸，兼容奇数空间尺寸。

`tests/test_dpt_native_pyramid.py` 固定以下不变量：

- Adapter 后 P2/P4/P8/P16 空间 token 数不改变；
- DPT reassembly 后仍保持四层原生尺寸；
- 完整 native DPT forward 能从 P2=16×20 合理输出 32×40。

---

## 4. MVSEC dataloader 硬编码修复

`data/mvsec_depth.py`：

- `event_window_ms` 同时决定 HDF5 时间搜索区间、本地 `event_window_us`、event timestamp clipping 和 batch 的 `window_t1`；
- 不再固定写死 20,000 us；
- `sensor_hw` 也可由 config 显式传入，默认仍是 MVSEC DAVIS 260×346；
- collate 从 sample 读取 `t0/t1/hw`，不再重新构造固定值。

因此配置 20/50/100 ms 时，时间归一化路径会真正收到对应物理窗口。

---

## 5. S/M/L 主模型配置

当前有效 backbone：

| 型号 | embed dim | local layers/stage | 总 local layers | heads | latent tokens | DGA (d,l) | 预训练单-stage event cap |
|---|---:|---:|---:|---:|---:|---|---:|
| S | 64 | 1 | 4 | 8 | 32 | (4,4) | 20,000 |
| M | 96 | 2 | 8 | 8 | 48 | (4,8) | 16,000 |
| L | 160 | 3 | 12 | 8 | 80 | (4,8) | 10,000 |

配置文件：

- `configs/backbone_s.yaml`, `backbone_m.yaml`, `backbone_l.yaml`
- `configs/pretrain_s.yaml`, `pretrain_m.yaml`, `pretrain_l.yaml`
- `configs/mvsec_depth_s.yaml`, `mvsec_depth_m.yaml`, `mvsec_depth_l.yaml`

所有 backbone 都输出 P2/P4/P8/P16 并通过同一个 native DPT adapter。预训练 micro batch 默认 1、BF16、50 ms × 15 stage、400k optimizer steps、2k warmup、peak lr `2e-4`。

本地统计的当前参数量（不含 DPT downstream head）：

- S pretraining model ≈ **1.23 M**；backbone ≈ 0.63 M；
- M pretraining model ≈ **3.12 M**；backbone ≈ 1.75 M；
- L pretraining model ≈ **9.52 M**；backbone ≈ 5.75 M。

DPT 本身约 34.19 M 参数，downstream 显存主要还会由 DPT feature maps、事件数量和 CUDA DGA workspace 决定。

### 关于 4090 / RTX PRO 6000

这些配置通过 `batch_size/micro_batch_size=1`、BF16、`tbptt_stages=1` 和逐型号 event cap 主动控制显存，目的是让 L 也处于单卡可训练的保守范围。但当前交付环境**没有 CUDA GPU**，因此不能把“应可放入 24 GB 4090”冒充为已经实测的显存保证。正式训练前应在 4090 上先跑 1~5 step，并观察 `system/max_memory_gb`；若 DGA CUDA workspace 超预期，首先降低 `max_events_per_stage`，不要改变 50 ms 物理 stage。

---

## 6. 日志与 checkpoint 清理

新增 `utils/run_layout.py`，所有主训练入口使用统一结构：

```text
runs/
  pretrain/
    tespec_m/
      config.yaml
      checkpoints/
        last.ckpt
        best.ckpt
        step_0100000.ckpt   # 稀疏 milestone
      tensorboard/
        events.out.tfevents.*
      artifacts/
  depth/
    mvsec_tespec_m/
      config.yaml
      checkpoints/{last.ckpt,best.ckpt}
      tensorboard/
      artifacts/
  distill/
    <experiment>/...
```

策略：

- 预训练：周期覆盖 `last.ckpt`；验证更优覆盖 `best.ckpt`；默认只每 100k 保存 milestone，并最多保留 4 个；
- MVSEC depth：只保留 `last.ckpt` 和 `best.ckpt`，不再每 epoch 生成一个 checkpoint；
- distillation：`last.ckpt` + 稀疏 milestone；
- TensorBoard 与 checkpoint 分目录；
- 若环境未安装 tensorboard，`utils/tensorboard.py` 提供 no-op writer，使 Python/debug/smoke 不因为可选日志依赖直接失败。

附件源工程没有打包实际 `runs/` 大日志，因此本轮没有删除不存在的历史训练结果；清理发生在**写盘策略、缓存和测试文件**层面。

---

## 7. 测试文件清理

删除了旧 SSL 设计专用、重复或 profile 型 tests：

- `ddp_bf16_smoke.py`
- `profile_model.py`
- `test_multiscale_masked_reconstruction.py`
- `test_spatial_mae.py`
- `test_ssl_correctness.py`
- `test_ssl_loss_smoke.py`
- `test_training_logic.py`

当前保留/新增 8 个核心 test 文件：

```text
tests/test_cuda_ops.py
tests/test_depth_metrics.py
tests/test_depth_tail.py
tests/test_distillation.py
tests/test_dpt_native_pyramid.py
tests/test_mvsec_window.py
tests/test_smoke.py
tests/test_tespec_pretraining.py
```

测试职责按 CUDA 核心、深度 metric/head、蒸馏兼容、DPT 原生金字塔、MVSEC 可配置窗口、基础模型 smoke、TESPEC 因果/target/loss 分开。

`.gitignore` 同步忽略 Python cache、pytest cache、`.cache/`、`runs/` 和 `pretrained/`。

---

## 8. 已完成的调试

在当前无 CUDA 环境已完成：

- `python -m compileall -q .`；
- `EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests`：**18 passed, 2 skipped**；
- synthetic GEN1-format 数据上的 **1 optimizer step 因果 TESPEC pretraining**，成功创建统一 run layout 和 checkpoint；
- DPT native pyramid 的 adapter/reassemble/full-forward CPU test；
- S/M/L 配置可解析并可构建模型、参数量可统计。

CUDA extension 测试在没有 GPU 时会 skip；4090/RTX PRO 6000 的真实峰值显存仍需在目标机器验证。

---

## 9. 当前明确保留的限制 / 后续重点

1. **不是逐层复刻 TESPEC 的 Swin recurrent architecture。** 本工程保留自己的 raw-event DGA backbone，只把 TESPEC 的 fixed-time sequence、tube masking、causal stage reconstruction、DynamicImage target 与长期 recurrent-state 训练原则适配进现有网络。这里的 recurrence 是 global latent state recurrence。
2. 默认 `tbptt_stages=1` 只传播单 stage 内梯度；长期状态数值持续但跨 stage graph detach。这是为 4090 显存做的明确折中，不应写成“完整长序列 BPTT”。
3. 当前 MVSEC downstream 默认每个 depth sample 仍独立 forward，没有跨 depth frame 携带 recurrent latent。若预训练长期 memory 被证明有效，下一阶段应单独设计 sequential MVSEC fine-tuning，而不是在本轮静默改变 benchmark protocol。
4. 历史 `configs/legacy/stage1/`, `stage2/`, `stage3/`, `stage3_replicates/` 记录旧实验协议。它们与新 `backbone_m.yaml`/新 TESPEC 入口不保证 checkpoint 结构兼容；当前正式实验应从新的 S/M/L 配置开始。
5. resume checkpoint 当前恢复模型/optimizer/scheduler/global step，但不会序列化 DataLoader lane 位置和长期 DynamicImage state；resume 会从流边界重新建立 recurrent target state。该行为会打印提示。

## 10. 文献基准说明

TESPEC 依据：Mohammadi, Wu, Gilitschenski, *TESPEC: Temporally-Enhanced Self-Supervised Pretraining for Event Cameras*, ICCV 2025 / arXiv:2508.00913，官方实现 `MhdMohammadi/TESPEC`。论文的 Eq.(7) 明确用整个 temporal bin 的事件数 `n` 控制历史衰减；Temporal MAE 按 stage 顺序喂 recurrent backbone、同一步使用 tube mask、只在 masked normalized patches 做 MSE；Appendix 给出 50 ms、sequence length 15、mask 50%、N=5000、400k、warmup 2000 等实现设置。本工程在这些训练原则上对齐，但仍是 raw-event DGA 架构适配，而非 Swin/ConvLSTM 的逐层复制。
