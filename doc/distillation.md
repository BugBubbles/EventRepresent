# GEN1 教师–学生时空潜变量自蒸馏

> **状态说明（2026-08-18）**：本文件描述独立的 teacher-student distillation 分支，不是当前 `train_pretrain.py` 的主 TESPEC 预训练协议。开始修改前请先阅读根目录 `record.md` 与 `doc/ssl.md`；文中旧日志路径/旧预训练对照仅用于历史实验。


本实现对应 `plan.md` 的最小可行版本。入口为 `train_distill.py`，配置为 `configs/distill_m.yaml`；它与原有的 DynamicImage/未来体素预训练并列，不会复用其像素重建或事件计数损失。

## 数据流

每个 GEN1 样本保持原始 packed 事件格式 `events[N,4] = [x,y,t,p]` 和 `event_ptr[B+1]`。

```text
完整事件 E ──► EMA teacher encoder ──► teacher temporal tokens + P2/P4/P8/P16
      │
      └─ 时间 bin 删除 ──► student encoder ──► predictor ──► temporal/spatial predictions
                                                    │
                   删除事件仅在 loss 中构造权重/occupancy target ─┘
```

教师输入完整窗口。学生按 16 个等时长 bin 删除连续时间段；默认 70% 为 suffix 删除、30% 为 middle 删除。学生只接收保留下来的原始事件、删除类型 embedding 和固定时间 query；删除区域的空间图或未来 occupancy 不会作为学生输入，因此没有空间掩码泄漏。

## 网络

`EventTeacherStudentModel` 包含：

- `student_encoder`：`EventBackbone + SpatialPyramidNeck`，参与反向和下游导出；
- `teacher_encoder`：学生编码器的 EMA 副本，始终 eval、无梯度；
- `TemporalSpatialPredictor`：用学生的 16 个 temporal token、全局 latent context、时间 query 和删除类型 embedding 预测 temporal token，并以 FiLM 调制四层空间金字塔；
- `student_head/teacher_head`：L2-normalized projection 与 prototype 的 cosine head，教师头同样 EMA；
- `teacher_center`：旧 centered-softmax 模式的兼容 buffer；默认 Sinkhorn 模式不更新。

EMA 在每个 optimizer step 后更新：

$$
\theta_T\leftarrow\mu\theta_T+(1-\mu)\theta_S,
$$

其中 momentum 从 `0.996` 余弦上升到 `0.9999`。

## 损失

默认总损失为：

$$
L=L_{patch}+L_{temporal}+0.1L_{visible}+0.05L_{occ}+0.1L_{proto}
 +0.1L_{var}+0.05L_{cov}+0.1L_{repr-var}+5.0L_{repulsion}.
$$

- `patch`：各尺度预测空间特征与教师特征的 channel-LN SmoothL1。权重由被删除事件数、删除比例和 `log(1+n)` 构造，仅用于 loss；
- `temporal`：仅在被删除时间 bin 上，对齐预测 temporal token 与教师 temporal token；
- `visible`：低权重地对齐未被删除事件覆盖位置的学生/教师空间特征，避免可见区域退化；
- `occupancy`：在最粗尺度预测被删除事件的时空二值 occupancy，作为轻量事件物理锚点；
- `prototype`：仅在被删除时间 bin 上计算 CE；默认 target 是对跨 rank teacher cosine logits 执行 `epsilon=0.05`、5 次迭代的 Sinkhorn 均衡分配；
- `projection variance/covariance`：直接约束 student projected token 的逐维方差和维度间相关性，避免低秩投影；
- `representation variance`：以跨 rank 全局方差直接约束学生最终 temporal 与 P2/P4/P8/P16 的样本均值，防止 backbone/neck 样本表征趋同；
- `prototype repulsion`：惩罚归一化 prototype Gram 矩阵的非对角平方，避免 prototype 权重聚合；
- `context`：已实现的可选多尺度 pooled context SmoothL1，默认权重为零。

所有教师目标均 `detach`，teacher 参数不进入优化器。

## 训练、验证与日志

```bash
python train_distill.py --config configs/distill_m.yaml
torchrun --standalone --nproc_per_node=4 train_distill.py --config configs/distill_m.yaml
```

验证 iterator 与原预训练一致：跨验证调用持续推进；每次验证的随机生成器由 `global_step + rank` 决定，因此可复现且不会长期复用同一时间删除模板。

TensorBoard 标量使用 `train/` 和 `val/` 前缀，包括 `total_loss`、`patch`、`temporal`、`visible`、`occupancy`、`prototype`、`teacher_entropy`、`prototype_perplexity`、`teacher_logit_std`、`teacher_max_probability`、`active_prototypes`、`teacher_target_epsilon`、`projection_variance`、`projection_covariance`、`representation_variance`、`prototype_repulsion`、`masked_bin_ratio`、`student_event_ratio` 和 DGA 健康统计。验证还记录：

- `val/deleted_event_weight`；
- `val/occupancy_target`；
- `val/student_feature_norm`；
- `val/teacher_feature_norm`；
- `val/predicted_feature_norm`。

## 安全 checkpoint、恢复和导出

蒸馏 checkpoint 使用 `event_teacher_student_v1`，保存 student、teacher、optimizer、scheduler、global step 和配置。加载统一使用 `torch.load(..., weights_only=True)`，不反序列化任意 Python pickle 对象。

```bash
python train_distill.py --config configs/distill_m.yaml --resume runs/distill_m/last.ckpt
python train_distill.py --config configs/distill_m.yaml --weights exports/event_descriptor.pt
python export_descriptor.py --checkpoint runs/distill_m/last.ckpt --output exports/distill_encoder.pt
```

导出文件为 `event_descriptor_v2`，只含 `backbone.*` 和 `neck.*`。predictor、prototype 头、教师和优化器均不导出；下游深度、光流等任务只加载学生编码器。

## v2 训练诊断与 v3 使用说明

10k v2 检查点在真实 GEN1 batch 上已出现 prototype/投影分支崩塌：perplexity 10.46/256、活跃 prototype 17、projected effective rank 4.60/64、prototype 最大余弦相似度 0.918；backbone token 与二维特征仍有非零方差，并非全网络常数化。 但深层 stage 与金字塔的样本均值相对离散率偏低，已是需要修复的早期征兆。v3 默认写到 `runs/distill_m_v3`，并以 Sinkhorn、投影统计约束、backbone/neck 样本方差约束和 prototype repulsion 对应修复上述三类问题。请从头训练，不要用 v2 checkpoint 执行 `--resume`。

诊断命令：

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python tests/inspect_distill_checkpoint.py \
  --checkpoint runs/distill_m_v3/step_0010000.ckpt --device cuda --batch-size 4
```
