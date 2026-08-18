# 当前 TESPEC 风格自监督预训练

本文件描述 `train_pretrain.py` 的当前实现。旧的 visible/future 多任务 SSL 已不再是主预训练路径。精确修改历史见 `record.md`。

## 1. 时间组织

预训练数据由 `GEN1TESPECSequenceDataset` 按物理时间建立：

- 50 ms / stage；
- 15 stages / training sample；
- stage 不重叠；
- stream sampler 保持同一 batch lane 在同一 recording 上连续推进；
- 无效时间段或换 recording 时显式 reset state。

事件数量过高时只对事件做按序均匀下采样，**不改变 50 ms 的物理 stage 时长**。

## 2. 因果 forward

一个 optimizer step 对 15 个 stage 做顺序 forward。stage `i` 的模型调用结束后，才会读取 stage `i+1`：

```text
state_(i-1) + visible events_i → backbone_i → state_i → backbone_(i+1)
```

`state_i` 是当前 EventBackbone 的最终 global latent。默认 `tbptt_stages=1`：state 数值延续，但每个 stage 后 detach autograd graph。

## 3. Tube masking

每个 sequence 生成一个 `[B,patch_h,patch_w]` 随机 mask，并在 15 个 stage 中完全复用。默认 patch=32、mask ratio=0.5。

每个 stage 有两条数据路径：

- **target path**：完整当前-stage events 更新 DynamicImage；
- **model path**：先删除落在 masked patch 的原始 events，再送 backbone。

若某个极端稀疏 stage 的所有事件恰好都处于 masked patch，代码只最小化地 unmask 一个有事件 patch，以保证 raw-event encoder 有有效输入。

## 4. DynamicImage state

`strategies/tespec.py::update_dynamic_image_state` 在一个 50 ms stage 内按 5 ms bin 递推。

对每个 bin：

1. 统计 bin 的真实事件数 `n`；
2. 用 `n` 控制全局 intensity state 的指数衰减；
3. 将该 bin 的正负极性事件按像素累加到 state；
4. 当前 50 ms stage 全部 bin 更新完成后的 state 作为图像 target。

主配置：

```yaml
dynamic_image:
  bin_size_ms: 5.0
  cutoff_frequency: 5.0
  normalization_factor: 5000.0
  contrast_threshold: 1.0
```

DynamicImage state 与 recurrent latent 使用同一 `continuation` reset 规则，因此同一 recording 可以跨 optimizer step 延续很长时间。

## 5. Reconstruction loss

`TESPECMAELoss`：

1. prediction/target 按 32×32 patchify；
2. 每个 target patch 独立计算 mean/std，并标准化；
3. prediction 直接回归 normalized target；
4. 只选择 `patch_mask=True` 的 patch 计算 MSE。

当前不再使用旧的 occupancy focal、future voxel、动态 spatial/temporal loss balancing。DGA regularizer 可通过 `ssl.dga_regularizer_weight` 重新启用，主配置默认 0。

## 6. 训练超参数

当前 S/M/L 主配置共同采用：

```text
optimizer        Adam
precision        BF16 (CUDA)
micro batch      1
stage            50 ms
sequence length  15
mask ratio       0.50
patch             32
steps             400,000
warmup            2,000
peak LR           2e-4
TBPTT             1 stage (默认显存折中)
```

单 stage 最大事件数按模型大小分别限制为 S=20k、M=16k、L=10k。

## 7. Resume 语义

checkpoint 保存 model/optimizer/scheduler/global step；不序列化 DataLoader 当前 lane 位置与 DynamicImage/recurrent in-memory state。因此 resume 后从新的流边界重新开始长期 state。不要把 resume 后第一个 sequence 当作上一进程最后一个 sequence 的连续延伸。

## 8. 与 TESPEC 原论文的对应与差异

参考：Mohammadi, Wu, Gilitschenski, **TESPEC: Temporally-Enhanced Self-Supervised Pretraining for Event Cameras**, ICCV 2025 / arXiv:2508.00913；官方代码仓库 `MhdMohammadi/TESPEC`。

本工程有意对齐的部分：固定 50 ms stage、sequence 内 tube masking、50% mask、32×32 patch、Eq.(7) intensity-state target、5 ms target update bin、normalized masked-patch MSE、轻量 decoder、跨连续 training step 延续灰度历史、400k steps，以及 Appendix implementation table 给出的 Adam/linear schedule/N=5000 等核心协议。

不能写成“逐层复现”的部分：原 TESPEC 使用 20-channel event histogram + recurrent Swin/ConvLSTM，并默认在 1Mpx 预训练；本工程保留 raw-event DGA + SpatialPyramidNeck，以 final global latent 作为 recurrent state，并继续使用 GEN1。该差异是架构适配，不是论文等价复现。
