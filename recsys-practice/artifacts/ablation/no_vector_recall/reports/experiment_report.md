# 淘宝用户行为推荐系统实验报告

## 1. 实验概述

本实验按时间切分（训练至 2017-12-01，验证 2017-12-02，测试 2017-12-03），依次评估召回、粗排、精排与重排阶段的离线指标。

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

| metric | value |
|---|---|
| coarse.auc | 0.5406107862248213 |
| coarse.gauc | 0.5053763440860215 |
| coarse.logloss | 0.4899845840607166 |
| coarse.samples | 141.0 |
| fine.auc | 0.3333333333333333 |
| fine.gauc | 0.0 |
| fine.logloss | 0.5209937647037287 |
| fine.samples | 38.0 |
| recall.coverage | 0.61 |
| recall.hit_rate@10 | 0.004608294930875576 |
| recall.hit_rate@20 | 0.03686635944700461 |
| recall.hit_rate@5 | 0.0 |
| recall.map@10 | 0.0007680491551459293 |
| recall.map@20 | 0.003087906716938975 |
| recall.map@5 | 0.0 |
| recall.mrr@10 | 0.0007680491551459293 |
| recall.mrr@20 | 0.003087906716938975 |
| recall.mrr@5 | 0.0 |
| recall.ndcg@10 | 0.0016415077746913464 |
| recall.ndcg@20 | 0.009898374342990648 |
| recall.ndcg@5 | 0.0 |
| recall.precision@10 | 0.0004608294930875576 |
| recall.precision@20 | 0.0018433179723502304 |
| recall.precision@5 | 0.0 |
| recall.recall@10 | 0.004608294930875576 |
| recall.recall@20 | 0.03686635944700461 |
| recall.recall@5 | 0.0 |
| rerank.coverage | 0.09375 |
| rerank.diversity | 0.9503632228750712 |
| rerank.hit_rate@10 | 0.0 |
| rerank.hit_rate@20 | 0.0 |
| rerank.hit_rate@5 | 0.0 |
| rerank.map@10 | 0.0 |
| rerank.map@20 | 0.0 |
| rerank.map@5 | 0.0 |
| rerank.mrr@10 | 0.0 |
| rerank.mrr@20 | 0.0 |
| rerank.mrr@5 | 0.0 |
| rerank.ndcg@10 | 0.0 |
| rerank.ndcg@20 | 0.0 |
| rerank.ndcg@5 | 0.0 |
| rerank.precision@10 | 0.0 |
| rerank.precision@20 | 0.0 |
| rerank.precision@5 | 0.0 |
| rerank.recall@10 | 0.0 |
| rerank.recall@20 | 0.0 |
| rerank.recall@5 | 0.0 |
| rerank.rule_violation_rate | 0.015207373271889401 |

## 5. 消融实验

| - | - |
|---|---|

## 6. 结论与后续优化

- 对比各消融实验，分析向量召回、精排与重排对最终 HitRate/NDCG 的边际贡献。
- 若覆盖率或多样性下降，可调大 MMR 的 `lambda` 或降低 `max_per_category`。
- 全量数据下建议将 FAISS 索引切换为 HNSW，并对粗排候选数做延迟-效果权衡。
