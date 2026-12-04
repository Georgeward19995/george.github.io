# 淘宝用户行为推荐系统原型

基于天池 `UserBehavior.csv`（2017-11-25 ~ 2017-12-03）的可复现工业级推荐系统原型，覆盖**召回 → 粗排 → 精排 → 重排 → 评估**完整链路。技术栈为 Python + PyTorch + LightGBM + FAISS，所有参数由 YAML 配置驱动，随机种子固定，支持一键端到端运行与消融实验。

## 快速开始

```powershell
# 1. 安装依赖（当前环境 Python 3.14）
pip install -r requirements.txt

# 2. 若无真实数据集，生成小样本 demo（真实数据存在时自动抽样）
python scripts/make_demo_data.py

# 3. 端到端运行完整链路
python scripts/run_pipeline.py

# 4. 运行消融实验（基线 / 去向量召回 / 去精排 / 去重排 / 向量权重加倍）
python scripts/run_experiments.py

# 5. 单元测试
python -m pytest -q
```

产物位置：

- `artifacts/processed/`：清洗数据、正负样本、特征表、词表。
- `artifacts/recall/`：各路召回候选与融合候选。
- `artifacts/rank/`：LightGBM 粗排模型、PyTorch 精排 checkpoint、特征重要性。
- `artifacts/rerank/`：最终推荐列表。
- `artifacts/reports/`：`metrics.csv`、`ablation.csv`、`experiment_report.md`。

## 目录结构

```text
configs/          # 分层 YAML 配置
scripts/          # 数据下载、demo 生成、主流程、消融实验
src/recsys/
  data/           # 清洗、切分、负采样、特征、PyTorch Dataset
  recall/         # ItemCF、热度、双塔向量召回、RRF 融合
  coarse/         # LightGBM 粗排训练与打分
  fine/           # PyTorch 精排模型、训练与打分
  rerank/         # 规则、MMR 多样性、类目打散、探索流量
  evaluation/     # 指标、分阶段评估、报告生成
docs/             # 架构与数据流程文档、实验报告模板
tests/            # 核心模块单元测试
```

## 模块链路

| 阶段 | 输入 | 输出 | 关键实现 |
|---|---|---|---|
| 数据处理 | `UserBehavior.csv` | 时间点样本、特征表、词表 | 按天切分、购买正样本+热门负采样、避免未来信息泄漏 |
| 召回 | 训练历史 + 请求用户 | 每用户数百候选 | ItemCF / 热度 / 双塔向量 + FAISS；RRF 融合 |
| 粗排 | 融合候选 | 每用户 Top120 | LightGBM 二分类，16 维统计特征 + 类目 |
| 精排 | 粗排候选 | 每用户 Top30 | Embedding + 历史序列注意力 + 稠密特征 MLP |
| 重排 | 精排候选 | 每用户 Top10 | 已购过滤、MMR 多样性、类目打散、探索流量 |
| 评估 | 各阶段分数 | 指标表 + 实验报告 | Recall/HitRate/NDCG/AUC/GAUC/覆盖率/多样性/规则违反率 |

详细设计见 `docs/architecture.md` 与 `docs/data_pipeline.md`。

## 配置与复现

- 所有随机过程读取 `configs/base.yaml` 的 `seed`。
- 时间切分、行为权重、负采样比例在 `configs/data.yaml`。
- 各模块开关在 `configs/recall.yaml`、`configs/rank.yaml`、`configs/rerank.yaml`，关闭某模块即可做消融。
- 全量数据请放置于 `data/raw/UserBehavior.csv`（无表头，5 列：`user_id,item_id,category_id,behavior,timestamp`）；下载脚本支持配置 `data.download_url`。

## 说明

合成 demo 数据仅用于跑通全链路，指标数值不代表真实业务效果；替换为真实公开数据集后，流程与指标口径保持一致。
