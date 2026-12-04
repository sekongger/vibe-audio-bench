# AV-CodeBench

面向 Coding Agent 的音视频同步与多轨音频工程基准（V2A / A2V / T2AV），基于 [Harbor](https://github.com/harbor-framework/harbor) 的调度与沙盒底座。完整设计见 [DESIGN.md](DESIGN.md)。

## 准备

`pyproject.toml` 将 Harbor 作为本地路径依赖（`./harbor`），Harbor 的源码不随本仓库分发。首次使用请先克隆上游：

```bash
git clone https://github.com/harbor-framework/harbor.git harbor
uv sync
```

## 使用

```bash
uv run pytest            # 运行测试
uv run av-bench --help   # CLI（run / regrade / aggregate）
```

`cache/`、`jobs/`、`trials/`、`.venv/` 为本地运行产物，已在 `.gitignore` 中排除。
