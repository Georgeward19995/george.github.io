# 运行时产物目录

本目录由流水线自动生成，无需手工维护。

| 子目录 | 内容 |
|---|---|
| `processed/` | 清洗数据、训练/验证/测试样本与特征表、词表、切分记录 |
| `recall/` | ItemCF/热度/向量各路候选、RRF 融合候选、双塔模型与 FAISS 索引 |
| `rank/` | LightGBM 粗排模型、特征重要性、PyTorch 精排 checkpoint |
| `rerank/` | 最终推荐列表与重排原因 |
| `reports/` | `metrics.csv`、`ablation.csv`、`experiment_report.md`、`metrics.json` |
| `logs/` | 主流程与消融实验日志 |
| `ablation/` | 各消融实验的独立召回/排序/重排/报告产物 |

重跑 `python scripts/run_pipeline.py` 会覆盖主流程产物；`python scripts/run_experiments.py` 会写入 `ablation/` 并更新 `reports/ablation.csv` 与实验报告。
