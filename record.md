## 2026-08-24 — MVSEC latest-only full-event DGA upgrade

- 按人工审核后的 `MVSEC_depth_framework_issue_tracker.xlsx` 落地 E04/E06/D01/D03/D04/D05/D06/N05/A03/O03/O05：MVSEC 固定 raw-events + raw-depth、下游不再截断窗口事件；DGA 增加逐层可学习 `(x,y,t)` metric、real-neighbor relative attention、group-specific offsets，并将 S/M/L sampling capacity 更新为 `(4,4,1)/(8,12,2)/(8,16,4)`。
- DPT readout token 改由每层 within-window global latent attention pooling 产生；下游仍是 stateless 单窗口推理。metric depth 输出统一为 `min_depth + ReLU(raw)`；gradient loss 默认权重改为 `0.1`。
- 增加 `linear/log/inverse` 三种 loss-space 的受控短训练 runner：`scripts/run_mvsec_loss_space_ablation.py/.sh`。
- 按要求取消全部向下兼容：删除旧 DGA checkpoint 迁移、旧 adapter/output 分支、旧 geometry/max_events 下游接口、历史 `configs/legacy`、`configs/ablation`、对应旧 runners/tests/docs，以及未使用的旧 `models/dpt_head/`。当前 SSL checkpoint 必须与对应最新 S/M/L backbone 配置严格同构。
- 验证：`python -m compileall -q .` 通过；`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests` 为 **34 passed, 2 skipped**（两项 CUDA-only）；最新 M TESPEC synthetic forward/backward 通过；最新 M + ViT-S DPT 在 synthetic raw-MVSEC 上完成 1 train batch + 1 val batch、保存 best/last checkpoint，并通过 standalone/shared evaluation。当前容器 `torch.cuda.is_available()==False`，因此 CUDA extension 仍需训练服务器运行 `tests/test_cuda_ops.py`。
- 最新参数规模（backbone+neck）：S `1,081,984`，M `2,811,932`，L `8,741,064`；sampling 分别为 `(d,l,groups)=(4,4,1)/(8,12,2)/(8,16,4)`。

# Project modification record

## 2026-08-24：Experiment 3 ViT-S/14 多卡一键 runner

- 新增 `scripts/run_mvsec_experiment3_vits14.py/.sh`，调用风格与 Experiment 2 runner 一致。默认使用两张独立 GPU 并发运行 ViT-S/14 `pretrained_10k` 与 `random` 受控 A/B；`--gpus 2,3` 映射为 10k->GPU2、random->GPU3。
- 新增可选 `--seeds` 多重复模式。例如 `--seeds 3407,3417 --gpus 2,3,4,5` 会并发启动 4 个单卡训练进程；每个 seed 内 pretrained/random 保持严格受控，显式 seed 同时派生 encoder/adapter/DPT 初始化 seed，并为 run name 添加 `_seed<S>` 防止覆盖。
- runner 在训练前 strict-load ViT-S DPT 并校验 `feature_dim=384`、reassembly=`48/96/192/384`、56 个 decoder tensors；训练完成后还检查 `best.ckpt` 的 shared bottleneck adapter、`dpt_variant=vits14`、384-channel adapter 输出以及 ViT-S readout/reassembly tensor shape，拒绝 ViT-L/legacy/stale checkpoint 混入。
- 新增 `tests/test_mvsec_experiment3.py` 与 `doc/mvsec_experiment3_vits14.md`。定向 Experiment-2/3/checkpoint 测试：10 passed；现有 `scripts/test_bottleneck_adapter.sh`：**40 passed, 3 skipped**，并使用真实 `pretrained/dinov2_vits14_kitti_dpt_head.pth` 完成 strict-load + forward/backward smoke。
- 两卡 dry-run 和四卡双-seed dry-run 均通过。完整 `pytest -q tests` 仍在仓库已记录的 `test_pretrain_ddp_bookkeeping.py` Gloo multiprocessing 环境问题处挂起；本轮新增普通回归无失败。当前交付环境未进行真实 CUDA/NCCL 多卡训练，因此服务器仍需先跑 `--dry-run` / `--smoke` 再进行正式实验。

---

## 2026-08-24：Experiment-3 ViT-S 多卡一键 runner

- 新增 `scripts/run_mvsec_experiment3_vits14.py` 与同名 `.sh` wrapper，调用方式和 Experiment-2 runner 保持一致。默认把 ViT-S `pretrained_10k` / `random` 两个 controlled jobs 同时放到两张独立 GPU；`--seeds a,b,...` 可在 `2*N` 张卡上同时运行 N 组独立 A/B pairs。
- runner 启动前验证 TESPEC checkpoint `global_step`，并真实 strict-load ViT-S/14 DPT 权重，要求 feature width `384`、reassembly `[48,96,192,384]`。训练完成后再次验证 `best.ckpt` 的 shared readout adapter、384-channel adapter output 和 ViT-S DPT tensor shape，防止 stale ViT-L/legacy checkpoint 混入比较。
- 支持与 Experiment 2 相同的 `--gpus`、`--mvsec-root`、`--pretrained-checkpoint`、`--dpt-checkpoint`、`--overwrite`、`--skip-training`、`--dry-run`、`--smoke` 参数；任一训练子进程失败时复用现有并发 runner 终止其他 active jobs。
- 验证：`python -m compileall -q .` 通过；Experiment-2/3 targeted tests `8 passed`；排除既有 multiprocessing bookkeeping 用例后全套 CPU/reference tests `40 passed, 3 skipped`；完整 `pytest -q tests` 仍在既有 `test_pretrain_ddp_bookkeeping.py` 阶段发生容器级超时，无新增断言失败。真实 ViT-S M (`96 -> 192 -> 384`) strict-load + forward/backward smoke 通过。多 seed dry-run 已验证 `--seeds 3407,3417 --gpus 2,3,4,5` 正确产生四个并行 GPU-mapped jobs。当前环境未实测 CUDA/NCCL。

---

## 2026-08-24：ViT-S/14 KITTI DPT 深度初始化支持

- `KittiDPTHead` 参数化支持 `vitl14`（1024；128/256/512/1024）和 `vits14`（384；48/96/192/384），默认仍为 `vitl14`，旧配置行为不变。
- `EventDepthModel` 的 adapter 输出宽度自动跟随 DPT variant；M + ViT-S 为 `96 -> 192 -> 384`。
- `load_kitti_dpt_head()` 在 strict load 前校验 checkpoint feature width 和四层 reassembly channels，禁止 ViT-S/ViT-L 静默错配。
- 训练 CLI 新增 `--dpt-variant`，评估从 checkpoint 保存的 effective config 重建正确 variant。
- 新增 `configs/mvsec_depth_m_vits14.yaml`、Experiment-3 10k/random 配置和真实权重 smoke。
- 用户提供的 `pretrained/dinov2_vits14_kitti_dpt_head.pth` 已 strict-load 验证：56 个 decoder tensors，DPT 参数 `13,961,377`。M 配置 synthetic forward/backward 通过，输出 `[1,1,32,40]`，adapter 参数 `470,528`。
- 当前 CPU/reference 环境验证：`python -m compileall -q .` 通过；排除既有 multiprocessing bookkeeping 用例后 `36 passed, 3 skipped`；完整 `pytest -q tests` 在 `test_pretrain_ddp_bookkeeping.py` 所在阶段超时，无新增断言失败。真实 ViT-S S/M smoke 均通过。当前环境未实测 CUDA/NCCL。

---


> **阅读顺序**：任何后续开发/调试先读本文件，再读 `doc/`。本记录描述的是当前有效实现；旧 stage1/stage2/stage3 配置代表历史实验，不应反向推断当前预训练代码。

## 2026-08-18：KD-tree 查询路径强制化与命名清理

### 1. 运行时邻域查询现在只能走 KD-tree

对 `models/deformable_graph_attention.py` 与 `ops/reference.py` 的调用链重新核对后确认：旧的 `knn_query(...)` 名称容易被误解为独立 KNN/暴力近邻实现；同时 CPU/reference 分支确实保留了 `_brute_knn` fallback。当前实现已改为：

```text
EventBackbone.normalize
  -> build_kd_forest(coords, event_ptr)
  -> KDTree (one tree per 50 ms model stage)
  -> every DGA layer reuses the same tree
  -> KDTree.query_neighbors(...)
  -> CUDA kd_query_kernel tree traversal
```

DGA 不再接收 points 后自行选择查询实现；若没有显式传入已构建的 `kd_forest` 会直接报错。运行时代码中已删除 `knn_query` 和 `_brute_knn`，因此不存在暴力 pairwise neighbor-search fallback。CPU smoke/reference 也实现为真实 KD-tree build + split-plane-pruned traversal，而不是全点距离排序。

注意：DGA 的结构定义仍要求每个 deformable sampling point 最多返回 `l` 个距离最近、且落在 support radius 内的邻居。这里的“返回若干最近邻”是查询结果定义，不是查询算法；实际搜索算法现在统一为 KD-tree traversal。若改为“radius 内所有点”会改变 DGA 张量形状与模型语义，本轮没有这样修改。

### 2. CUDA binding/kernel 统一为 KD-tree query 命名

CUDA 扩展接口从容易混淆的 `knn`/`kd_knn_*` 改为：

- pybind：`query`；
- C++ dispatch：`kd_query_cuda`；
- CUDA kernel：`kd_query_kernel`。

查询内核显式从 `roots[batch]` 开始遍历 `left/right/axis`，优先访问 near child，并仅在分割平面距离满足当前搜索界时压入 far child；因此这是标准 KD-tree branch-and-bound traversal，而不是全量 `cdist/argsort/topk` 搜索。

### 3. 验证

当前交付环境为 CPU-only PyTorch (`torch.cuda.is_available() == False`, `torch.version.cuda is None`)，因此不能在本机编译/运行 CUDA extension，也不能声称已在 4090 实测。已完成：

- `python -m compileall -q .`：通过；
- `tests/test_smoke.py`：5 passed，包括已知点集 KD-tree 邻居结果、backbone forward/backward、CUDA source dispatch 静态约束、runtime 无 brute/KNN fallback 约束；
- 其余普通 CPU/reference 测试拆分运行：13 passed；
- DPT native pyramid：3 passed；
- 2-process Gloo logging/3-stage training/validation/checkpoint collective smoke 在本轮 KD 修改后曾单独运行通过（1 passed, 13.47 s）；当前容器中将该 multiprocessing 用例与其他 pytest 用例合并运行会出现测试运行器级挂起，因此采用独立进程验证。

服务器 CUDA 最终 smoke 仍应执行 `PYTHONPATH=. python tests/test_cuda_ops.py`，验证 GPU build/query 与 CPU KD-tree reference 的输出一致。

## 2026-08-18：DDP reducer 修复、索引并发修复与自蒸馏分支移除

### 1. 服务器多卡报错定位

4 卡 TESPEC 训练在第 2 个 causal stage 前触发：

```text
RuntimeError: Expected to have finished reduction in the prior iteration ...
Parameter indices which did not receive grad: 400 401
```

对 `configs/pretrain_m.yaml` 实例化后的参数顺序进行核对，原 parameter 400/401 精确对应：

```text
backbone.pool_proj.weight
backbone.pool_proj.bias
```

该 `pool_proj` 只服务旧自蒸馏分支的 16-bin `temporal_features`，当前 TESPEC 图像重建 loss 完全不消费这条支路。因此第一个 50 ms stage backward 后这两个参数没有梯度，`DistributedDataParallel(find_unused_parameters=False)` 在下一 stage forward 前检测到上一轮 reduction 不完整并报错。

由于自蒸馏已经明确废弃，本轮不使用 `find_unused_parameters=True` 掩盖问题，而是从 `EventBackbone` 删除 `pool_proj`、`_pool()` 和 `BackboneOutput.temporal_features`，彻底移除无效计算和参数。

同时修复第二个 recurrent DDP 隐患：当 stage > 0 直接使用 carried latent state 时，learned `backbone.latents` 在原实现中也会从计算图消失。现在 carried-stage 初始化采用：

```python
z = carried_latents + base_latents * 0.0
```

数值上 recurrent state 完全不变，但 learned initializer 仍留在 autograd graph 中并得到零梯度而不是 `None`，因此每个 stage 的 DDP parameter participation 保持稳定。新流/reset 时仍按原语义使用 learned latents。

### 2. GEN1 索引与多卡启动

用户提供的已构建索引已检查：

- train：112,541 个 sequence，1,459 个 recording；
- val：33,483 个 sequence，429 个 recording；
- 每个 sequence 的 `boundaries` 为 16 个边界、`first_offsets_us` 为 15 个 stage offset，`continuation` 字段完整。

没有发现索引损坏。

`train_pretrain.py` 现在在 DDP 下只允许 rank 0 构建 train/val cache，其余 rank 在 barrier 后只加载完成的 `.npz`，避免 4 个进程重复扫描 GEN1 并竞争写同一个文件。`data/tespec_sequence.py` 的 cache 写入也改为临时文件 + `os.replace()` 原子替换，避免中断时留下半写入缓存。

训练启动阶段新增 rank-0 可见日志，依次报告 distributed 初始化、train/val index 状态、sequence/recording 数量、模型构建与参数量、正式开始训练。这样服务器上不会再出现长时间只有 CUDA context 占用却完全没有可观察状态的情况。

### 3. 自蒸馏完整移除

已删除不再使用的 teacher-student 自蒸馏分支及其专属资源：

- `train_distill.py`；
- `models/distillation.py`；
- `losses/distillation.py`；
- `strategies/distillation.py`；
- `configs/distill_*.yaml`；
- 所有仅引用 distillation checkpoint 的 legacy depth/stage1 配置；
- `tests/test_distillation.py`；
- `doc/distillation.md`；
- `export_descriptor.py`（原实现只服务 distillation checkpoint 导出）；
- `models/losses/strategies __init__` 中对应导出。

`EventBackbone` 中唯一由自蒸馏消费的 temporal pooling 分支也随之删除。后续不得重新依赖 `temporal_features`、teacher EMA、prototype/Sinkhorn 等已删除接口。

### 4. checkpoint 兼容性说明

移除 `backbone.pool_proj.*` 后，旧自蒸馏 checkpoint 与本次 DDP 修复之前保存的 TESPEC checkpoint 不再保证 strict state-dict 兼容。当前正式 TESPEC 训练应从本次代码重新开始；本项目已经不再承诺加载已废弃自蒸馏 checkpoint。

### 5. 本轮验证

当前交付环境无 CUDA，因此不能直接执行服务器上的 NCCL/CUDA DGA 路径；已完成以下 backend-independent / CPU-reference 验证：

- `python -m compileall -q .`：通过；
- `EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests`：**15 passed, 2 skipped**；
- 以正式 `configs/pretrain_m.yaml` 构建 M 模型，使用 2-process Gloo `DistributedDataParallel(find_unused_parameters=False)` 连续执行 4 个 causal stage 的 `forward -> backward -> carried recurrent state`：两个 rank 均通过，未再触发 reducer unfinished/unused-parameter 错误；
- synthetic GEN1 `.dat` 通过真实 `train_pretrain.py` 完成 1 optimizer step（3×50 ms），成功执行 index build/cache、startup logging、DataLoader、TESPEC target、模型前向/反向、optimizer/scheduler 与 checkpoint；
- 用户上传的 train/val `.npz` index 已能正常 `np.load(..., allow_pickle=False)` 并通过基本 shape/count 完整性检查。

服务器重新运行时仍需用 NCCL/CUDA 做最终 smoke；若仍报 DDP unused parameter，应使用 `TORCH_DISTRIBUTED_DEBUG=DETAIL` 获取新的参数名，不能重新用 `find_unused_parameters=True` 掩盖结构问题。

---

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
```

策略：

- 预训练：周期覆盖 `last.ckpt`；验证更优覆盖 `best.ckpt`；默认只每 100k 保存 milestone，并最多保留 4 个；
- MVSEC depth：只保留 `last.ckpt` 和 `best.ckpt`，不再每 epoch 生成一个 checkpoint；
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

当前保留/新增 7 个核心 test 文件：

```text
tests/test_cuda_ops.py
tests/test_depth_metrics.py
tests/test_depth_tail.py
tests/test_dpt_native_pyramid.py
tests/test_mvsec_window.py
tests/test_smoke.py
tests/test_tespec_pretraining.py
```

测试职责按 CUDA 核心、深度 metric/head、DPT 原生金字塔、MVSEC 可配置窗口、基础模型 smoke、TESPEC 因果/target/loss/DDP 参数参与回归分开。

`.gitignore` 同步忽略 Python cache、pytest cache、`.cache/`、`runs/` 和 `pretrained/`。

---

## 8. 已完成的调试

在当前无 CUDA 环境已完成：

- `python -m compileall -q .`；
- `EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests`：**15 passed, 2 skipped**；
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

## 2026-08-19：MVSEC 10k-vs-random controlled A/B runner

Added a reproducible downstream comparison for the uploaded 10k TESPEC M
checkpoint. Four configs under `configs/ablation/` cover full fine-tuning and a
frozen representation probe, each paired with an otherwise-identical random
encoder configuration. Explicit encoder/adapter/DPT initialization seeds ensure
that the encoder source is the intended controlled variable.

`./scripts/run_mvsec_10k_vs_random.sh` now runs the requested pair sequentially,
evaluates both `best.ckpt` files on the full validation split, and emits JSON/CSV
metric comparisons. A `--smoke` mode limits epochs/train/validation batches for
pipeline verification only. `train_mvsec_depth.py` therefore accepts explicit
epoch/train-batch/validation-batch overrides. `evaluate_mvsec_depth.py` now
constructs only the architecture and strict-loads the complete depth checkpoint,
so evaluation no longer depends on the original SSL source checkpoint remaining
at its historical path.

The user-provided 10k checkpoint is included at
`pretrained/tespec_m_10k_best.ckpt` and strict-loads into the current M
`backbone+neck` implementation.

### A/B runner validation status

Validation performed in the current CPU-only container:

- `python -m compileall -q .`: passed;
- controlled A/B tests (`tests/test_mvsec_ablation.py`): 3 passed;
- depth/KD/TESPEC/ablation regression subset: 21 passed;
- runner `--dry-run`: verifies the included checkpoint reports `global_step=10000`
  and emits the two expected training commands/configs.

The full `pytest -q tests` invocation reaches the repository's existing
multiprocessing Gloo test and exceeds the container timeout; rerunning that test
alone also times out in this container session. This is recorded as an
environment/test-runner limitation rather than a pass. The current environment
has no CUDA and no MVSEC/KITTI-DPT assets, so the actual end-to-end A/B
`--smoke` must be run on the user's GPU server before the full experiment.

## 2026-08-20：MVSEC ablation four-GPU parallel scheduling

`./scripts/run_mvsec_10k_vs_random.sh` has been changed from nested serial
execution to process-level parallel scheduling. The default `--protocol` is now
`both`: the finetune/pretrained, finetune/random, probe/pretrained and
probe/random training commands are prepared and validated first, then all four
children are launched before waiting. Each child receives a single distinct
`CUDA_VISIBLE_DEVICES` value, so the existing single-GPU `train_mvsec_depth.py`
continues to see only `cuda:0` while the four experiments occupy four different
physical cards.

GPU selection is configurable with `--gpus`; when omitted, the runner preserves
the caller's `CUDA_VISIBLE_DEVICES` list, or falls back to `0,1,2,3`. Duplicate
GPU selections and too few GPUs are rejected before training starts. Selecting
only `finetune` or `probe` still launches that protocol's two A/B branches in
parallel on the first two selected GPUs. If one training child fails, the runner
terminates the remaining active children and propagates the non-zero exit.
Evaluation remains after successful training so report aggregation still reads
complete `best.ckpt` pairs.

Regression coverage was extended in `tests/test_mvsec_ablation.py` to assert the
four job/GPU mapping, distinct-GPU validation, the new default protocol, and the
critical scheduling invariant that all four `Popen` calls happen before the
runner begins polling any child.

### 2026-08-20 parallel-runner validation status

Validation in the current delivery container:

- `python -m compileall -q .`: passed;
- parallel-runner regression subset: **5 passed**;
- four-way real child-process probe: all four processes received distinct
  `CUDA_VISIBLE_DEVICES=0/1/2/3`, and their one-second execution intervals
  overlapped for approximately one second, confirming concurrent launch rather
  than serial waiting;
- full runner `--dry-run` with temporary validation-only checkpoint placeholders:
  both protocol configs passed controlled-pair validation, the temporary SSL
  checkpoint reported `global_step=10000`, and the generated mapping was
  finetune/pretrained->0, finetune/random->1, probe/pretrained->2,
  probe/random->3;
- `EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests`: **24 passed,
  2 skipped, 1 failed**. The sole failure is the pre-existing
  `test_included_10k_checkpoint_matches_current_m_backbone`, because the uploaded
  source archive contains no `pretrained/` directory and therefore no
  `pretrained/tespec_m_10k_best.ckpt`. No synthetic/fake model weight is added to
  the deliverable to conceal that missing external asset.

This container has no CUDA GPU, MVSEC dataset, KITTI DPT checkpoint, or TESPEC
10k weight file from the original archive. Therefore the actual four-GPU
`--smoke` training/evaluation cannot be truthfully claimed as executed here.
The verified portion covers command/config preparation, controlled-variable
checks, GPU isolation environment assignment, concurrent process scheduling,
failure-safe launcher logic via regression tests, and all CPU/reference tests
not blocked by the missing checkpoint asset.


## 2026-08-22：DPT adapter shared bottleneck readout 与并行微调脚本

### 1. Adapter readout 降参

`models/event_depth.py::DPTSpatialAdapter` 已删除四个独立的
`Linear(1024,1024)` readout。P2/P4/P8/P16 的 spatial channel adapter 和原生空间
尺寸保持不变；每层 adapted feature 先做 global mean pooling，再复用同一个
`1024 -> 128 -> 1024` bottleneck 产生 `[B,1024]` readout token。bottleneck 宽度由
`depth.adapter_readout_bottleneck_channels` 配置，当前主配置与 ablation 配置均为 128。

M 配置 (`in=96`, spatial hidden=192) 的 adapter 参数量由约 5.064M 降到
**1,129,088**，其中共享 readout 为 **263,296**。`KittiDPTHead` 源码与 56-tensor
state-dict layout 未改，backbone/neck 数据流未改。

### 2. 评估接口回归修复

`evaluate_mvsec_depth_shared.py` 的 adapter 调用从遗留的
`(tokens, patch_h, patch_w)` 修正为当前 native-pyramid 的
`(tokens, readout_tokens, spatial_shapes)`，并继续通过 DPT 的
`readout_tokens=` / `spatial_shapes=` keyword path；同时补齐配置中的 `sensor_hw`。

### 3. 一键脚本

新增：

- `scripts/test_bottleneck_adapter.sh`：compileall 与除独立 Gloo multiprocessing
  bookkeeping 用例外的完整 CPU/reference regression；如宿主支持稳定的 Gloo spawn，
  可用 `RUN_DDP_TESTS=1` 额外执行该预训练 DDP 用例；
- `scripts/run_mvsec_bottleneck_finetune.sh`：默认运行 finetune pretrained/random 两个
  分支，可用 `--gpus 0,1` 两卡并行；
- `scripts/run_mvsec_bottleneck_suite.sh`：运行 finetune/probe × pretrained/random 四个
  分支，可用 `--gpus 0,1,2,3` 四卡并行。

并行方式保持 process-level experiment parallelism：每个训练 child 只看到一个
独立 `CUDA_VISIBLE_DEVICES`，不改变现有单实验训练数值路径。

### 4. 本轮验证状态

当前交付容器为 CPU-only，未声称实测 CUDA/NCCL 或 4090 显存。已完成：

- `python -m compileall -q .`：通过；
- adapter/DPT/ablation targeted tests：**13 passed, 1 skipped**；
- 一次完整 `EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests`：
  **27 passed, 3 skipped**；
- `scripts/test_bottleneck_adapter.sh` 默认稳定回归集：**26 passed, 3 skipped**；
- M 模型实际构建参数：backbone **1,735,232**，neck **991,012**，adapter
  **1,129,088**（其中共享 readout **263,296**），DPT **34,190,017**，总计
  **38,045,349**；DPT state dict 仍为 **56 tensors**；
- 两卡 finetune wrapper dry-run 映射为 pretrained->GPU0、random->GPU1；
- 四卡 suite wrapper dry-run 映射为 finetune/pretrained->0、finetune/random->1、
  probe/pretrained->2、probe/random->3。

当前容器中重复单独运行 `tests/test_pretrain_ddp_bookkeeping.py` 时存在 Gloo spawn
偶发挂起，因此一键 adapter 测试脚本默认不执行该与 downstream adapter 无关的
预训练 multiprocessing 用例；需要时显式设置 `RUN_DDP_TESTS=1`。

## 2026-08-22：MVSEC legacy adapter checkpoint 评估兼容

`evaluate_mvsec_depth.py` 现在会根据 state-dict key 自动区分两种 downstream adapter：
当前 shared bottleneck (`spatial_adapter.readout_bottleneck.*`) 与历史四路 full-width readout
(`spatial_adapter.readout.{0..3}.2.*`)。历史 checkpoint 会使用仅用于评估的
`LegacyDPTSpatialAdapter` strict-load，避免用 `strict=False` 静默丢弃 readout 权重；新训练路径仍只构建
`DPTSpatialAdapter` shared bottleneck，不回退到旧结构。若一个 checkpoint 同时包含两套 key，会直接报错。

## 2026-08-22：Experiment 2 discriminative-LR 完整 runner 与 stale-checkpoint 防护

新增 `scripts/run_mvsec_experiment2_discriminative_lr.py/.sh` 与四份显式 Experiment-2
配置。默认同时运行 conservative/aggressive 两个 profile，每个 profile 都包含
TESPEC-10k 与 random 两个受控分支，因此 `--gpus 2,3,4,5` 会并发启动四个单卡训练。
`train_mvsec_depth.py` 新增可选 `training.lr_multipliers`：backbone/neck/adapter/DPT
分别建 AdamW parameter group；存在 multipliers 时使用保持组间 LR 比例不变的 cosine
ratio scheduler。没有该字段的既有配置仍沿用原 AdamW + CosineAnnealingLR 行为。

Experiment-2 runner 的 `--overwrite` 会删除解析后的准确 run directory；训练完成后、
评估开始前还会 strict 检查 `best.ckpt` 的保存 run name、bottleneck 配置和 state-dict
adapter key。新实验只接受 `spatial_adapter.readout_bottleneck.*`，因此旧
`spatial_adapter.readout.{0..3}.*` 文件不能再混入新结果。`--smoke` 额外使用 `_smoke`
run name，避免 smoke 覆盖正式实验。standalone evaluator 的 legacy strict-load 兼容仍保留，
仅用于历史 checkpoint 评估。

### 2026-08-22 Experiment-2 本轮交付验证

- `python -m compileall -q .`：通过；
- Experiment-2 / adapter / DPT / ablation 定向回归：**17 passed, 1 skipped**；
- `EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests --ignore=tests/test_pretrain_ddp_bookkeeping.py`：**32 passed, 3 skipped**；
- 完整 `pytest -q tests` 在既有 `tests/test_pretrain_ddp_bookkeeping.py` Gloo multiprocessing 用例处超时；该文件单独运行 30 秒同样超时，与 `record.md` 已记录的容器级偶发/持续 Gloo spawn 挂起一致；
- 使用临时 TESPEC metadata checkpoint 与 DPT placeholder 做 Experiment-2 `--smoke --overwrite --dry-run --gpus 2,3,4,5`：通过，映射为 conservative/10k->2、conservative/random->3、aggressive/10k->4、aggressive/random->5，且 smoke run 自动添加 `_smoke`；
- 当前交付环境仍为 CPU-only，未运行真实 MVSEC、CUDA KD extension 或四卡训练，因此最终 GPU smoke 必须在用户服务器执行。

## 2026-08-24：按 MVSEC issue tracker 落地 stateless 全事件流 DGA 深度改造

本轮只实现用户在 `MVSEC_depth_framework_issue_tracker.xlsx` 最后一列明确标记为“修改”的
E04、E06、D01、D03、D04、D05、D06、N05、A03、O03、O05；明确“不修改”的评估协议、
RMSNorm、DPT resize、低 LR、batch size、multiscale GT 等项目保持现状。研究硬约束继续为：
**stateless 单次前向、全 raw-event DGA、无 recurrent state、无 voxel/temporal grid/bin**。

### 数据与几何

- `data/mvsec_depth.py` 增加显式 `geometry="raw"` 契约；主 MVSEC 配置继续使用 raw event +
  `depth_image_raw`，错误的 rectified 请求直接报错，避免坐标系静默混用（E04）。
- active MVSEC 配置将 `depth.max_events` 设为 `null`，标准训练/评估路径不再对单窗口事件
  做 `np.linspace` 截断，保留窗口内全部事件（E06）。历史/debug 有限 cap 仍可显式配置。
- 因 all-event 会增加局部聚合内存，DGA 改为按 query chunk 处理邻居张量；不会把事件先
  栅格化或分 temporal bin。

### DGA 几何与 sampling

- 每个 DGA layer 新增独立可学习 `(x,y,t)` metric scale，初始化为 1，并按配置上下界约束；
  用于局部 relative distance/kernel（D01）。
- KD 邻居不再先被 radial kernel 直接平均：每个真实 neighbor 保留到 learned aggregation，
  同时编码 `neighbor-sample` 与 `neighbor-center` 两组三维相对坐标；radial kernel 保留为
  attention prior，新 score/value residual 分支 zero-init（D03/D04）。
- S/M/L sampling capacity 改为 S=`d4/l4/groups1`、M=`d8/l12/groups2`、
  L=`d8/l16/groups4`；group-specific residual offset 允许不同 head group 学不同采样几何
  （D05/D06）。
- 新增旧 checkpoint 迁移：历史 d=4 offset 的四组参数复制到新 d=8 对应 sampling corner，
  新 sampling rows 与 group residual offset 保持零初始化；其它未知 shape mismatch 仍严格报错。
- 当前实际构建 backbone 参数量：S **622,940**，M **1,864,984**，L **6,230,388**。

### Depth interface / loss

- active depth config 使用 `depth.readout_source: latent`：P2/P4/P8/P16 spatial feature 路径不变，
  DPT readout token 改由当前窗口四层 `latent_features` attention-pool 后投影得到；不使用跨帧
  recurrent state（N05）。
- 新训练使用 `depth.output_activation: relu` 的原生 metric-depth 参数化；历史 checkpoint 若
  无该 metadata，standalone evaluator 仍按旧 Softplus 语义加载（A03）。
- active config 的 `gradient_weight` 从 1.0 改为 **0.1**（O03）。
- `losses/depth.py` 与训练 CLI 支持 `linear/log/inverse` 三种 **loss space**；三者模型输出均
  保持 metric depth，验证指标始终在 meter space 计算（O05）。
- 新增 `scripts/run_mvsec_loss_space_ablation.py/.sh`：默认三 GPU 并发运行
  linear/log/inverse、3 epoch，并汇总 `comparison.csv` / `summary.json`；支持
  `--smoke`、`--dry-run`、`--skip-training`。

### 回归测试与交付环境

新增 `tests/test_mvsec_depth_upgrades.py`，覆盖 all-event raw dataset、非 raw geometry 拒绝、
learnable DGA metric/group/neighbor branches 梯度、新 S/M/L sampling 配置、旧 d=4 checkpoint
到新 M d=8 的 offset 迁移、latent readout、native ReLU metric-depth 解码、三种 loss space、
loss-space runner 配置控制。

当前交付环境为 **CPU-only**，因此没有声称完成 CUDA extension / 4090 实测。已完成：

- `python -m compileall -q .`：通过；
- `scripts/test_bottleneck_adapter.sh` CPU/reference 回归：**49 passed, 3 skipped**；
- 新增升级测试：**9 passed**；
- pretraining + backbone reference 回归：**10 passed**；
- MVSEC/DPT/ablation 定向回归：**17 passed, 1 skipped**；
- synthetic MVSEC 一步端到端训练/验证：真实执行
  `Dataset -> KD-tree/DGA(d8,l12,groups2) -> neck -> latent readout -> DPT -> log loss -> backward -> optimizer -> validation -> checkpoint`，通过；
- loss-space runner 三分支 `--dry-run`：linear->GPU0、log->GPU1、inverse->GPU2，命令生成通过。

完整 `pytest -q tests` 在已记录的 `tests/test_pretrain_ddp_bookkeeping.py` Gloo multiprocessing
容器级挂起处会超时；仓库提供的稳定 smoke wrapper 默认排除该独立预训练 DDP bookkeeping
用例，和此前记录保持一致。由于本轮修改了 DGA Python 路径，正式长训练前仍需在 CUDA 主机
执行 CUDA KD-query / one-step GPU smoke；`l` 最大为 16，未超过现有 CUDA 查询上限。
