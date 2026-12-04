# 数据处理流程说明

## 1. 数据源

天池淘宝用户行为公开数据集 `UserBehavior.csv`，无表头，字段为：

```text
user_id,item_id,category_id,behavior,timestamp
```

行为类型：`pv`（浏览）、`fav`（收藏）、`cart`（加购）、`buy`（购买）。时间范围 2017-11-25 至 2017-12-03。

若未放置真实数据，`scripts/make_demo_data.py` 会：

- 真实文件存在时：蓄水池抽样 `demo_rows` 行；
- 否则：生成 schema 兼容的合成数据（2000 用户、800 商品、50 类目、相同时间范围）。

## 2. 清洗规则（`data/preprocess.py`）

1. 强制 5 列 schema，数值列转为数值并丢弃非法值。
2. 行为类型限定为 `pv/fav/cart/buy`，用户/商品/类目 ID 必须为正。
3. 时间戳限定在 2017-11-25 ~ 2017-12-03。
4. 按 `(user_id, item_id, behavior, timestamp)` 去重。
5. 增加 `date` 列（YYYY-MM-DD）用于时间切分。

全量数据使用 `chunksize=200000` 分块读取，避免一次性加载上亿行。

## 3. 时间切分与标签构建

- 训练：2017-11-25 ~ 2017-12-01（7 天）
- 验证：2017-12-02
- 测试：2017-12-03

对每个目标日期 `d`：

- 历史：所有 `date < d` 的行为；
- 正样本：日期 `d` 发生 `buy` 的 `(user_id, item_id)` 去重对；
- 负样本：按 `negative_ratio=4` 从历史商品池采样，默认按商品热度平方根加权（`popular`），并排除该用户历史交互与当日正样本；
- 样本列：`user_id, item_id, label, stat_date, date`。

购买作为强正样本，收藏/加购用于召回权重与统计特征，不直接作为训练标签。

## 4. 特征口径与防泄漏

### 4.1 时间点特征

`features.attach_features(samples, history)` 对每个 `stat_date` 单独聚合 `date < stat_date` 的历史，生成：

- 用户统计：总行为数、交互商品数、各行为计数、购买率；
- 商品统计：总行为数、交互用户数、各行为计数、购买率、类目；
- 用户-类目统计：该类目行为数与占用户总行为的比例。

因此测试日特征绝不使用 12-03 及之后的信息，验证日同理。

### 4.2 序列特征

`build_sequences()` 取用户在该 `stat_date` 之前最近 50 个商品，映射到商品索引（0 为 padding），左填充/截断为定长列表，供精排注意力层使用。

### 4.3 静态推理特征

`build_static_features(clean_df, cutoff=valid_date)` 生成用户/商品/类目特征表，用于候选打分。该表仅使用训练期行为，避免验证/测试信息进入在线特征。

### 4.4 词表

`build_vocab()` 为用户、商品、类目建立从 1 开始的连续索引，索引 0 保留给 unknown/padding。词表保存为 `vocab.json`，读取时通过 `read_vocab()` 恢复整数键。

## 5. 模块间数据契约

| 数据 | 主要字段 | 生产者 | 消费者 |
|---|---|---|---|
| samples | `user_id,item_id,label,stat_date` | preprocess | features |
| features | samples + 16 维数值特征 + `hist_seq` + 索引 | features | coarse/fine 训练 |
| static features | `user_id/item_id + 统计列` | features | 候选打分 |
| recall candidates | `user_id,item_id,score,source,rank_in_source` | recall | coarse |
| coarse scores | 候选契约 + `category_id,sources` | coarse | fine |
| fine scores | 同上 | fine | rerank |
| final recommendations | 精排分数 + `final_rank,reason` | rerank | evaluation |

## 6. 复查清单

- 任意候选的 `item_id` 必须为整数且存在于商品词表；
- 同一用户同一 `stat_date` 的样本不重复；
- 验证/测试特征的最大值应小于等于训练期末尾时间；
- 负样本不能与同日正样本或用户历史商品重复；
- 各阶段候选数单调不增：召回 500 → 粗排 120 → 精排 30 → 重排 10。
