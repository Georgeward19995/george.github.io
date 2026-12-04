# 系统架构设计

## 1. 设计目标

- **模块解耦**：召回、粗排、精排、重排、评估各自独立，通过统一 DataFrame 契约连接。
- **配置驱动**：所有策略开关、模型超参、路径与种子集中在 `configs/*.yaml`。
- **可复现**：固定随机种子、按时间切分、中间结果落盘、依赖版本锁定。
- **可评估**：每个阶段单独产出指标，支持消融实验与参数敏感性分析。

## 2. 总体架构

```mermaid
flowchart LR
  A[UserBehavior.csv] --> B[下载/抽样/合成 demo]
  B --> C[清洗 + 时间切分 + 负采样]
  C --> D[特征表 + 词表]
  D --> E[多路召回]
  E --> F[RRF 融合]
  F --> G[LightGBM 粗排]
  G --> H[PyTorch 精排]
  H --> I[重排规则/多样性/打散]
  I --> J[分阶段离线评估]
  J --> K[metrics.csv / ablation.csv / report.md]
```

## 3. 模块职责与接口契约

统一候选契约：`user_id, item_id, score, source, rank_in_source`。排序阶段额外透传 `category_id` 与 `sources`（召回来源列表），供重排与归因使用。

### 3.1 召回模块（`src/recsys/recall/`）

| 分支 | 实现 | 特征/信号 | 输出 |
|---|---|---|---|
| ItemCF | 行为加权共现矩阵，余弦归一化 + TopK 邻居剪枝 | `pv/fav/cart/buy` 权重 1/2/3/5 | 用户历史商品的相似商品 |
| 热度召回 | 全局热度 0.5 + 近期热度 0.3 + 类目归一化热度 0.2 | 时间衰减与类目频次 | 排除已交互后的热门商品 |
| 向量召回 | 双塔 Embedding + BCE 训练，FAISS `IndexFlatIP` 检索 | 用户/商品 ID 与购买标签 | 语义/协同近似商品 |

**融合方式**：默认使用 RRF（Reciprocal Rank Fusion）：

\[
\text{score}(i)=\sum_{b\in B} \frac{w_b}{k+\text{rank}_b(i)}
\]

其中 \(k=60\)，权重来自 `recall.yaml`，`itemcf=1.0, hot=0.8, vector=1.2`。RRF 对分支分数尺度不敏感，适合异构召回。另支持 `weighted` 模式：各分支用户内 min-max 归一化后按权重求和。融合后按用户取 Top500 进入粗排。

### 3.2 粗排模块（`src/recsys/coarse/`）

- 模型：LightGBM 二分类，`objective=binary`，早停 20 轮。
- 特征（16 维统计 + 类目）：
  - 用户：`user_all_cnt`, `user_item_cnt`, `user_pv/fav/cart/buy_cnt`, `user_buy_rate`
  - 商品：`item_all_cnt`, `item_user_cnt`, `item_pv/fav/cart/buy_cnt`, `item_buy_rate`
  - 交叉：`user_cat_cnt`, `user_cat_ratio`
  - 类目：`cat_idx`（类别特征）
- 输出：每用户 Top120；保留召回来源与类目，供下游使用。
- 设计理由：特征可解释、训练秒级、推理成本低，适合对数百候选快速降维。

### 3.3 精排模块（`src/recsys/fine/`）

- 模型结构：
  1. 用户/商品/类目 Embedding（默认 32 维）。
  2. 用户最近 50 个商品序列 → 共享商品 Embedding → 投影层 → 加性注意力池化。
  3. 16 维稠密特征 → MLP（64 维 + ReLU + Dropout）。
  4. 拼接四类向量 → MLP → logit。
- 训练：BCEWithLogitsLoss + AdamW，验证集 AUC 早停（patience=2），保存最佳 checkpoint。
- 输出：每用户 Top30。
- 特征工程：训练/验证样本使用**时间点特征**（仅使用该 `stat_date` 之前的行为）；候选打分使用训练期截止的静态特征表。

### 3.4 重排模块（`src/recsys/rerank/`）

按以下顺序执行：

1. **业务规则**：过滤已购买商品、黑名单、低于最低分的候选。
2. **多样性**：MMR 选择，目标函数 `λ·score - (1-λ)·redundancy`，`λ=0.7`，同类目最多 3 个。
3. **打散**：滑动窗口 `window=3`，避免窗口内同类目连续出现。
4. **探索流量**：尾部 10% 位置从剩余候选随机替换，标记为 `exploration`。

最终每用户 Top10，并记录 `reason`（如 `mmr+scatter`）用于解释。

### 3.5 评估模块（`src/recsys/evaluation/`）

| 阶段 | 指标 | 说明 |
|---|---|---|
| 召回 | Recall@K、HitRate@K、Precision@K、MAP@K、MRR@K、NDCG@K、Coverage | 以测试日购买为正样本 |
| 粗排/精排 | AUC、GAUC、LogLoss | 在召回候选与标签交集上计算 |
| 重排 | Recall@K、NDCG@K、Diversity、Coverage、RuleViolationRate | 评估最终列表质量与规则合规 |

GAUC 按用户分组计算，以组内样本数加权，避免用户正样本率差异扭曲整体 AUC。

## 4. 数据流转

1. `scripts/download_userbehavior.py` 或 `make_demo_data.py` → `data/raw/*.csv`。
2. `preprocess.prepare_datasets()` 分块读取、清洗、按天切分，构建购买正样本与热门负样本 → `artifacts/processed/{train,valid,test}_samples.parquet`。
3. `features.prepare_features()` 为每个样本生成时间点特征与序列 → `*_features.parquet`；同时生成静态用户/商品/类目特征表与 `vocab.json`。
4. `RecallPipeline.fit()` 使用训练期行为与训练样本拟合三路召回；`build()` 对测试用户生成候选并 RRF 融合 → `artifacts/recall/*`。
5. 粗排训练并打分 → Top120；精排训练并打分 → Top30。
6. 重排生成最终 Top10 → `artifacts/rerank/final_recommendations.parquet`。
7. `evaluate_all()` 逐阶段计算指标，`write_report()` 输出 CSV 与 Markdown 报告。

## 5. 扩展点

- 新增召回分支：继承 `RecallStrategy`，实现 `fit`/`recall`，在 `RecallPipeline` 注册并配置权重。
- 替换排序模型：实现 `fit`/`predict` 接口，保持候选 DataFrame 契约即可。
- 新业务规则：在 `rerank/rules.py` 增加过滤函数并插入 `ReRankPipeline`。
- 全量数据：将 FAISS 索引替换为 HNSW，调大 `runtime.chunksize`，并对序列特征做离线预计算。
