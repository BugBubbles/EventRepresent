# 自监督预训练、损失与验证

## Step 驱动的监督流程

训练只使用 global step。每个完整窗口同时产生两个任务：

```text
E_full ──► TESPEC long-accumulated DynamicImage ──► masked patch target
   │
   └──► time-ratio cut ──► E_visible → encoder → future voxel prediction
                       └──► E_future  → voxel targets
```

未来时间比例课程按总 step 等比例缩放：前 `1/30` 训练过程 `r_max=0.20`，随后线性增长，在 `1/2` 总 step 达到 0.50；每个训练样本采样 `r_f~Uniform(0.10,r_max)`。切点按时间而不是事件序号计算，再用 `searchsorted` 分割。始终保留至少 4096 个 visible 和 512 个 future 事件。验证使用同一区间中点，避免随机切点污染纵向比较。

## TESPEC DynamicImage

`strategies/tespec.py` 复现本地 TESPEC 的 `DynamicImage.update_long_accumulated()`：

```text
signed_k = count_positive_k - count_negative_k
n_k = abs(signed_k).sum()
beta_k = exp(-cutoff_frequency * (n_k / events_per_frame) * time_step)
state_k = clip(beta_k * state_(k-1) + signed_k, -max_abs_value, max_abs_value)
```

GEN1 配置为：

```yaml
mode: long_accumulated
time_step: 0.005
timestamp_scale: 1.0e-6
cutoff_frequency: 5.0
events_per_frame: 1500.0
max_abs_value: 10.0
low_percentile: 0.01
high_percentile: 0.99
```

事件按真实 5 ms 时间宽度分组，只遍历非空 bin；空 bin 的更新是恒等映射。状态和 signed accumulation 使用 FP32。loss 直接使用 `[-10,10]` 原始状态，随后逐 patch 标准化，不进行旧实现的全图 0.5%/99.5% 归一化。

真实 GEN1 50 ms/10-bin 子窗口与本地 TESPEC 源码逐像素对照，最大和平均绝对误差均为 0。完整 30,000 事件窗口状态范围也满足 `[-10,10]`。

边界说明：TESPEC streaming loader 可把 state 带到连续的下一样本；当前数据集使用 shuffled 独立窗口，跨窗口传递 state 会把无关样本混合，因此每个窗口从零初始化。窗口内部更新核与 TESPEC 一致，但不宣称复现 streaming state 生命周期。DynamicImage 表达的是事件触发的对数亮度变化结构，不等于普通相机绝对灰度图。

## 空间 MAE

mask 与事件内容和 DynamicImage target 独立采样，默认精确遮挡 50% 的 16×16 patch。mask 在 CNN 混合前施加，防止目标区域事件特征泄露。多尺度 deformable decoder 仅输出 masked patches。

目标 patch 使用：

```text
(target_patch - patch_mean) / sqrt(patch_variance + 1e-6)
```

image MSE 只在 mask=True 的 patch 上取 mean。由于标准化后每个非恒定 patch 方差约为 1，初始 image loss 约为 1 是合理量级；权重在 step 0–20000 为 0.5，随后到 66667 线性增至 1.0。

## 未来体素目标

默认网格为 16 像素×8 个未来时间 bin，通道顺序统一为 `[positive,negative]`：

- hard integer count：每个事件只进入一个主体素，供 occupancy/NB；
- trilinear density：质量分配到相邻八体素，供 SmoothL1；
- centroid：每种极性在非空体素内的 `(dx,dy,dt)`。

三线性 density 已测试质量守恒；末端和空间边界通过 clamp 合并权重，不丢失事件质量。

## 损失设置审查

```text
L_time = L_occ + L_NB + 0.25 L_density + 2.0 L_centroid
L_total = L_time + lambda_image L_image
        + lambda_regularizer (L_offset + L_repulsion)
```

- `L_occ`：正负极性分别使用 weighted BCE 后相加，`pos_weight=empty/nonempty` 并裁剪到 `[1,20]`。
- `L_NB`：仅在对应极性非空体素计算，正负极性取平均。mean/dispersion 通过 softplus 保证为正并裁剪到 `1e4`。
- `L_density`：预测先 softplus，预测和目标均 `log1p` 后对两极性分别 SmoothL1 并相加；空体素也参与，约束虚假密度。
- `L_centroid`：只使用独立的 centroid-valid mask，两极性 MSE 相加。
- `L_image`：只在 masked patch 上计算，预测/目标 shape 不一致立即报错。
- offset/repulsion：配置 step 前权重为 0，之后均为 `1e-4`。repulsion 排除点与自身的对角距离。

这些权重与 `plan.md` 一致。BF16 下普通 BCE、density、centroid 和 image 运算允许 autocast；loss 累加器、NB 的 `softplus/log/lgamma` 保持 FP32，避免计数分布数值不稳定。回归测试验证 BF16 backward 有限、两个 centroid 通道均有梯度、空体素不会进入 NB、总 loss 权重恒等式成立。

运动冻结不仅把输出置零，还在 optimizer step 前把 motion gradients 设为 `None`；否则 AdamW 即使面对零梯度也会通过 weight decay 改变参数。

## TensorBoard

训练和验证均记录各 loss 与：future ratio、visible/future event 数、nonempty voxel ratio、预测/真实平均计数、运动幅值、各金字塔 splat occupied ratio、regularizer/image 权重和 empty sample ratio。

图像统一使用 `val/`：

- `val/dynamic_image_prediction`：可见位置使用标准化 target、masked 位置使用预测的组合图；
- `val/dynamic_image_target`：实际参与 image MSE 的逐 patch 标准化原图；
- `val/dynamic_image_raw_target`：仅用于观察的 TESPEC 1%/99% 分位数显示；
- `val/spatial_mask`：原图尺度 mask。

标准化图在写入前把 `[-3,3]` 映射到 `[0,1]`，零值显示为中灰。BF16 prediction 在组合图阶段显式转换为 FP32 target dtype，避免只在验证写图时出现 dtype mismatch。新日志不再沿用旧 `pseudo_gray` 标签。

## 验证覆盖和恢复

验证 iterator 跨调用持续推进，到 loader 末尾才重建；每次 batch 数会根据剩余验证次数自动提高，以覆盖每个 rank 的完整验证分片。所有标量跨 rank 求和后按实际样本数归一化，避免最后一个不满 batch 的权重偏大。验证空间 mask 固定 seed，便于跨 step 比较。

checkpoint 保存每个 rank 的 Python、NumPy、CPU Torch 和 CUDA RNG 状态。`RANK` 管理 sampler、writer 和保存者，`LOCAL_RANK` 只管理 GPU。由于 DynamicImage、Global Latent 和两个 SSL decoder 的参数结构已经改变，旧 checkpoint 不可严格 resume。

## 验证记录

- CPU 全测试：31 项通过；
- 真实 GEN1 M/BF16 完整训练一步：通过，32 个 TensorBoard 标量全部有限；
- 单 GPU BF16 验证写图：通过，四个 `val/` 图像标签均实际写出；
- 双 GPU NCCL/BF16 两 step：通过，无 missing/nonfinite gradient，temporal pool 梯度非零，冻结 step 参数保持不变，checkpoint 收集两个 rank 的 RNG；
- TESPEC 源码真实数据逐像素对照：最大误差 0；
- descriptor 导出：通过，仅包含 356 个 `backbone.*`/`neck.*` tensor。

## 现有训练日志结论

指定的 `runs/pretrain_m` event 文件覆盖 step 10–3210，共 321 个记录点。所有已记录标量均有限；最近 20 点平均总损失为 4.462，低于最初 20 点的 6.559。同期 `time_nb` 从 3.724 降至 2.329、`time_density` 从 0.423 降至 0.280、`image_mse` 从 1.102 降至 0.753，没有看到数值发散。

该日志只包含 12 个旧版训练标量，没有任何 `val/*` 标量或图像，也缺少当前新增的 future ratio、计数、运动和 splat 健康指标，因此不能用于验证当前可视化或最终架构。现有 `last.ckpt`/`step_0005000.ckpt` 属于结构调整前的训练产物，不应严格 resume；当前实现应新开日志目录从头训练。
