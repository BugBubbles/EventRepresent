# 当前事件模型框架

本文件只描述 2026-08-18 之后的当前实现。修改历史、限制与测试结果见仓库根目录 `record.md`。

## 1. 预训练主链路

```text
GEN1 recording
   │ fixed 50 ms stages
   ▼
[stage 1, ..., stage 15]  ── same 32×32 tube mask ───────────────┐
   │                                                             │
   ├─ full current-stage events ─► persistent DynamicImage target│
   │                                                             │
   └─ remove masked-patch events                                 │
             │                                                   │
             ▼                                                   │
       EventEmbedding                                            │
             ▼                                                   │
   4 × {DGA local stage + GlobalLatentBlock}                     │
             │                    │                              │
             │                    └─ final latent Z4 ─────────────┼─► next stage
             ▼                                                   │
        F1,F2,F3,F4                                              │
             ▼                                                   │
      SpatialPyramidNeck                                         │
             ▼                                                   │
       P2,P4,P8,P16                                              │
             ▼                                                   │
     TESPECImageDecoder                                          │
             ▼                                                   │
 current intensity prediction ─► masked patch normalized MSE ◄───┘
```

模型在 stage `i` forward 时没有 stage `i+1` 的数据，因此不会再出现“较早目标读取后续事件”的非因果捷径。

## 2. EventBackbone

事件格式仍为 packed `[x,y,t,p]`，batch 使用 `event_ptr` 隔离样本。每个 stage 内：

- `(x,y,t)` 归一化到约 `[-1,1]`；
- EventEmbedding 编码位置与极性；
- 每个 local stage 使用 DGA 做稀疏事件邻域聚合；
- 每个 stage 末尾由 `GlobalLatentBlock` 让事件 token 与全局 latent 双向交互；
- 四个 stage 的 event features 分别作为 F1~F4；
- 最后的 Z4 作为 `recurrent_state` 返回。

当下一时间 stage 属于同一连续 recording 时，Z4 作为下一次 forward 的初始 global latent；换流/时间缺口时重新使用 learned latent tokens。

## 3. SpatialPyramidNeck

F1~F4 都仍是事件 token。Neck 使用事件的真实 `(x,y)` 坐标 forward-splat 到四个二维尺度：

- P2: `ceil(H/2) × ceil(W/2)`
- P4: `ceil(H/4) × ceil(W/4)`
- P8: `ceil(H/8) × ceil(W/8)`
- P16: `ceil(H/16) × ceil(W/16)`

pretraining 时被 tube mask 遮挡的 spatial cells 使用 trainable mask embedding。这样 decoder 能知道“这里是被遮挡区域”，又不能从该区域读取原始事件。

## 4. TESPEC pretraining decoder

`models/tespec_decoder.py` 从 P16 开始 coarse-to-fine：

```text
P16 → upsample+P8 → upsample+P4 → upsample+P2 → current intensity image
```

它只预测当前 50 ms stage 更新后的 intensity state，不再一次输出未来/过去多个 frame channel。

## 5. DPT downstream 原生金字塔接口

下游 `DPTSpatialAdapter` 不再把四层统一缩放到 P16：

```text
P2  ─► channel adapter ─► tokens @ (H2,W2)  ┐
P4  ─► channel adapter ─► tokens @ (H4,W4)  ├─► KittiDPTHead native path
P8  ─► channel adapter ─► tokens @ (H8,W8)  ┤
P16 ─► channel adapter ─► tokens @ (H16,W16)┘
```

每层同时产生一个 DPT readout token。当前实现不再从 spatial feature 做 global mean pooling，而是对同一 stage 的 within-window `latent_features` 做 learned-query attention pooling，再投影到 DPT feature width 并经过共享 bottleneck（主配置 `B=128`）。四层分别得到 `[B,C_dpt]` readout token；不使用任何跨窗口 recurrent state。`KittiDPTHead` 只接受显式 `spatial_shapes` 的 native P2/P4/P8/P16 event pyramid，并跳过 ViT equal-grid reassembly 的尺度制造层。

因此事件 neck 的空间金字塔在进入 DPT 后仍保持真实 P2/P4/P8/P16 几何。

## 6. S/M/L

当前 backbone 主配置：

- S: dim 64, 1 local layer/stage, latent 32, DGA `(d=4,l=4)`；
- M: dim 96, 2 local layers/stage, latent 48, DGA `(d=4,l=8)`；
- L: dim 160, 3 local layers/stage, latent 80, DGA `(d=4,l=8)`。

四个 stage 均输出给 P2/P4/P8/P16，所有 `embed_dim` 均满足当前 GroupNorm/head divisibility 要求。

## 7. CUDA event/KD data path

For CUDA pretraining, once a `TESPECSequenceBatch` is transferred to the GPU,
coordinate normalization, tube masking/filtering, DynamicImage updates, KD-tree
build/query, DGA, splatting, decoding and loss/backward remain on-device. The KD
extension dispatches CUDA points directly to `kd_build_cuda`; it no longer
stages points or tree tensors through CPU memory. Each 50 ms backbone forward
builds one packed KD forest and every DGA layer reuses that same forest through
`KDTree.query_neighbors()`. Runtime brute-force neighbor search and the old
`knn_query` fallback have been removed. CUDA querying dispatches to
`kd_query_kernel`, which traverses `roots/left/right/axis` with split-plane
pruning. Low-frequency TensorBoard scalar extraction and checkpoint filesystem
I/O remain intentional host boundaries.
