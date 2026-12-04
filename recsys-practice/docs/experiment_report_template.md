# 淘宝用户行为推荐系统实验报告

## 1. 实验概述

{{SUMMARY}}

## 2. 实验设置

- 数据集：天池 UserBehavior.csv（2017-11-25 至 2017-12-03）。
- 时间切分：训练 11-25 至 12-01，验证 12-02，测试 12-03。
- 正样本：预测日发生 `buy` 行为的用户-商品对；负样本按热门比例采样。
- 固定随机种子：`configs/base.yaml` 中的 `seed`。
- 消融开关：`configs/recall.yaml`、`configs/rank.yaml`、`configs/rerank.yaml` 中的 `enabled` 字段。

## 3. 指标体系

| 阶段 | 指标 | 含义 |
|---|---|---|
| 召回 | Recall@K / HitRate@K / NDCG@K / Coverage | 候选集能否覆盖真实购买、覆盖商品广度 |
| 粗排 | AUC / GAUC / LogLoss | 轻量模型对候选的区分能力 |
| 精排 | AUC / GAUC / LogLoss | 深度模型对候选的区分能力 |
| 重排 | Recall@K / NDCG@K / Diversity / RuleViolationRate | 最终列表的准确率、多样性与规则合规度 |

GAUC 按用户分组计算并以分组样本数加权，缓解用户间正样本率差异带来的偏差。

## 4. 主实验结果

{{METRICS_TABLE}}

## 5. 消融实验

{{ABLATION_TABLE}}

## 6. 结论与后续优化

- 对比各消融实验，分析向量召回、精排与重排对最终 HitRate/NDCG 的边际贡献。
- 若覆盖率或多样性下降，可调大 MMR 的 `lambda` 或降低 `max_per_category`。
- 全量数据下建议将 FAISS 索引切换为 HNSW，并对粗排候选数做延迟-效果权衡。
