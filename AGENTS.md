# AGENTS.md

本文件是本仓库所有后续修改、调试和代码审阅的强制入口。

## 开始任何工作之前

1. **必须先完整阅读仓库根目录的 `record.md`**，确认当前已经完成的修改、仍存在的限制、最近一次测试结果和正在验证的假设。
2. **必须列出并阅读 `doc/` 目录下全部 `*.md` 文档**，不能只挑当前任务看起来相关的文件；目的是先获得完整的框架、预训练、日志和历史分支上下文。
3. 在完成以上两步前，不得根据旧实验配置、旧日志命名或历史实现自行推断当前代码行为。

## 修改约束

- 所有代码、配置、测试或训练协议的实质性修改，都必须同步追加到 `record.md`，包括修改原因、关键不变量、验证方式和仍未解决的问题。
- 当前 TESPEC 预训练必须保持因果性：第 `i` 个 50 ms stage 的模型输入不得包含任何第 `i+1` 个及以后 stage 的事件；跨 stage/跨 optimizer step 只能通过显式 recurrent state 与 DynamicImage state 延续。
- 同一训练 sequence 使用同一 spatial tube mask。构造监督目标时可读取当前 stage 的完整事件，但被 mask patch 内的事件不得进入当前 stage 的 backbone。
- 当前 DPT event adapter 必须保留 P2/P4/P8/P16 原生空间尺度。禁止在进入 DPT 前把四层统一 resize 到 P16；若要修改接口，必须保持 `spatial_shapes` 的显式传递并增加对应测试。
- `configs/backbone_{s,m,l}.yaml` 与 `configs/pretrain_{s,m,l}.yaml` 是当前主配置。历史 stage1/stage2/stage3 配置只用于对照旧实验，不应覆盖当前训练协议。
- 不允许重新引入 MVSEC 的固定 20 ms 时间硬编码；时间窗和 sensor shape 必须从 dataset/config 传递到 batch。
- 日志统一使用 `runs/<task>/<experiment>/{checkpoints,tensorboard,artifacts}`，不要在源码目录散落 checkpoint、TensorBoard event 或临时 profile 文件。

## 提交修改前的最低验证

至少执行：

```bash
python -m compileall -q .
EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests
```

若修改预训练数据流，还应运行一个 synthetic one-step pretraining smoke；若修改 CUDA/DGA，应在有 CUDA 的机器上额外运行 `tests/test_cuda_ops.py`。若修改 S/M/L 模型尺寸，应重新打印参数量并检查配置可构建。

若当前机器没有 CUDA，必须在 `record.md` 和交付说明中明确：仅完成 CPU/reference-path 调试，不能声称已经实测 4090/RTX PRO 6000 的显存峰值。
