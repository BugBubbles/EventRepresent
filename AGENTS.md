# AGENTS.md

本文件是本仓库所有后续修改、调试和代码审阅的强制入口。

## 开始任何工作之前

1. **必须先完整阅读仓库根目录的 `record.md`**，确认当前已经完成的修改、仍存在的限制、最近一次测试结果和正在验证的假设。
2. **必须列出并阅读 `doc/` 目录下全部 `*.md` 文档**，不能只挑当前任务看起来相关的文件；目的是先获得完整的框架、预训练、日志和历史分支上下文。
3. 在完成以上两步前，不得根据旧实验配置、旧日志命名或历史实现自行推断当前代码行为。

## 提交修改前的最低验证

至少执行：

```bash
python -m compileall -q .
EVENT_SSL_DISABLE_CUDA_EXT=1 PYTHONPATH=. pytest -q tests
```

若修改预训练数据流，还应运行一个 synthetic one-step pretraining smoke；若修改 CUDA/DGA，应在有 CUDA 的机器上额外运行 `tests/test_cuda_ops.py`。若修改 S/M/L 模型尺寸，应重新打印参数量并检查配置可构建。

若当前机器没有 CUDA，必须在 `record.md` 和交付说明中明确：仅完成 CPU/reference-path 调试，不能声称已经实测 4090/RTX PRO 6000 的显存峰值。
