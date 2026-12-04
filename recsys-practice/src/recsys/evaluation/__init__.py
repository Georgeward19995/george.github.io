"""离线评估子包：常用指标、分阶段评估函数和报告输出。"""

from .metrics import (  # 指标函数
    recall_at_k,  # TopK 召回率
    hit_rate_at_k,  # TopK 命中率
    precision_at_k,  # TopK 准确率
    map_at_k,  # MAP
    mrr_at_k,  # MRR
    ndcg_at_k,  # NDCG
    auc,  # AUC
    gauc,  # GAUC
    logloss,  # LogLoss
    coverage,  # 覆盖率
    diversity,  # 多样性
    rule_violation_rate,  # 规则违反率
)
from .stages import evaluate_recall, evaluate_rank, evaluate_rerank, evaluate_all  # 分阶段评估
from .report import write_report  # 报告输出

__all__ = [  # 对外暴露的接口
    "recall_at_k",  # 召回率
    "hit_rate_at_k",  # 命中率
    "precision_at_k",  # 准确率
    "map_at_k",  # MAP
    "mrr_at_k",  # MRR
    "ndcg_at_k",  # NDCG
    "auc",  # AUC
    "gauc",  # GAUC
    "logloss",  # LogLoss
    "coverage",  # 覆盖率
    "diversity",  # 多样性
    "rule_violation_rate",  # 规则违反率
    "evaluate_recall",  # 召回评估
    "evaluate_rank",  # 排序评估
    "evaluate_rerank",  # 重排评估
    "evaluate_all",  # 全阶段评估
    "write_report",  # 报告输出
]
