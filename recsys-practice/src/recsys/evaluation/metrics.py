"""离线评估指标：TopK 排序指标、分类指标和推荐集合指标。"""

from __future__ import annotations  # 延迟解析类型注解

import math  # 对数计算
from typing import Dict, Iterable, List, Sequence, Set  # 类型注解

import numpy as np  # 数组处理
import pandas as pd  # 表格处理
from sklearn.metrics import log_loss, roc_auc_score  # sklearn 指标


def recall_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    """TopK 召回率：预测前 k 个商品中命中真实商品的比例。"""
    if not truth:  # 没有真实正样本
        return 0.0  # 返回 0
    return len(set(pred[:k]) & truth) / len(truth)  # 命中数 / 真实数


def hit_rate_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    """TopK 命中率：前 k 个商品是否至少命中一个真实商品。"""
    return 1.0 if set(pred[:k]) & truth else 0.0  # 命中返回 1，否则 0


def precision_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    """TopK 准确率：前 k 个位置中命中商品占 k 的比例。"""
    if k <= 0:  # k 非法
        return 0.0  # 返回 0
    return len(set(pred[:k]) & truth) / k  # 命中数 / k


def average_precision_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    """TopK 平均准确率：按命中位置加权，越早命中分数越高。"""
    if not truth:  # 没有真实正样本
        return 0.0  # 返回 0
    hits = 0  # 命中计数
    score = 0.0  # 累计分数
    for pos, item in enumerate(pred[:k], start=1):  # 遍历 TopK 预测
        if item in truth:  # 命中
            hits += 1  # 命中数加 1
            score += hits / pos  # 累加命中位置的 precision
    return score / min(len(truth), k)  # 除以真实数或 k 的较小值


def map_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    """Mean Average Precision，这里单个用户即 AP@K。"""
    return average_precision_at_k(pred, truth, k)  # 委托给 AP@K


def mrr_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    """Mean Reciprocal Rank：第一个命中商品排名的倒数。"""
    for pos, item in enumerate(pred[:k], start=1):  # 遍历 TopK
        if item in truth:  # 找到第一个命中
            return 1.0 / pos  # 返回排名倒数
    return 0.0  # 没有命中返回 0


def dcg_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    """计算折现累计收益：越靠前的命中贡献越大。"""
    return sum(  # 求和
        1.0 / math.log2(pos + 1)  # 折现权重
        for pos, item in enumerate(pred[:k], start=1)  # 遍历 TopK
        if item in truth  # 只统计命中的位置
    )  # DCG 值


def ndcg_at_k(pred: Sequence[int], truth: Set[int], k: int) -> float:
    """归一化折现累计收益：DCG 除以理想排序下的 IDCG。"""
    if not truth:  # 没有真实正样本
        return 0.0  # 返回 0
    ideal = sum(1.0 / math.log2(pos + 1) for pos in range(1, min(len(truth), k) + 1))  # 理想 DCG
    return dcg_at_k(pred, truth, k) / ideal if ideal > 0 else 0.0  # 归一化


def auc(labels: Sequence[float], scores: Sequence[float]) -> float:
    """AUC；只有一个类别时返回 0.5。"""
    labels_arr = np.asarray(labels)  # 标签转数组
    if len(np.unique(labels_arr)) < 2:  # 只有一个类别
        return 0.5  # 返回中性值
    return float(roc_auc_score(labels_arr, np.asarray(scores)))  # 计算 AUC


def gauc(df: pd.DataFrame, score_col: str = "score", label_col: str = "label", group_col: str = "user_id") -> float:
    """Group AUC：按用户分组计算 AUC，再按样本量加权平均。"""
    total, weight = 0.0, 0.0  # 加权 AUC 和总权重
    for _, group in df.groupby(group_col):  # 按分组列遍历
        if group[label_col].nunique() < 2:  # 组内只有一个类别
            continue  # 跳过
        weight += len(group)  # 累加样本数
        total += auc(group[label_col], group[score_col]) * len(group)  # 累加组内 AUC × 样本数
    return total / weight if weight else 0.5  # 加权平均，无有效组返回 0.5


def logloss(labels: Sequence[float], probs: Sequence[float]) -> float:
    """二元交叉熵；概率裁剪到 (0, 1) 防止 log(0)。"""
    labels_arr = np.clip(np.asarray(labels, dtype=float), 0.0, 1.0)  # 标签裁剪
    probs_arr = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)  # 概率裁剪
    if len(np.unique(labels_arr)) < 2:  # 只有一个类别
        return float(-(labels_arr * np.log(probs_arr) + (1 - labels_arr) * np.log(1 - probs_arr)).mean())  # 手动计算
    return float(log_loss(labels_arr, probs_arr, labels=[0, 1]))  # sklearn 计算


def coverage(recommendations: pd.DataFrame, item_pool: int, item_col: str = "item_id") -> float:
    """覆盖率：推荐结果中出现过的商品数占商品池大小的比例。"""
    if item_pool <= 0:  # 商品池为空
        return 0.0  # 返回 0
    return recommendations[item_col].nunique() / item_pool  # 不同商品数 / 商品池


def diversity(recommendations: pd.DataFrame, category_col: str = "category_id") -> float:
    """多样性：每个用户推荐列表中的类目种类占比，再取平均。"""
    values: List[float] = []  # 保存每个用户的多样性
    for _, group in recommendations.groupby("user_id"):  # 按用户分组
        if len(group) == 0:  # 空组
            continue  # 跳过
        values.append(group[category_col].nunique() / len(group))  # 类目种类 / 推荐数
    return float(np.mean(values)) if values else 0.0  # 取平均


def rule_violation_rate(
    recommendations: pd.DataFrame,  # 最终推荐表
    bought_items: Dict[int, Set[int]] | None = None,  # 用户已购商品
    blacklist: Iterable[int] = (),  # 黑名单商品
    window: int = 3,  # 类目重复检查窗口
) -> float:
    """规则违反率：推荐已购/黑名单商品，或 window 内重复类目的比例。"""
    bought_items = bought_items or {}  # 空字典
    blacklist = set(blacklist)  # 转集合
    violations = 0  # 违反计数
    for user, group in recommendations.groupby("user_id"):  # 按用户分组
        seen_bought = bought_items.get(int(user), set())  # 用户已购商品
        cats = group["category_id"].tolist() if "category_id" in group.columns else []  # 类目列表
        for pos, item in enumerate(group["item_id"]):  # 遍历推荐商品
            bad = int(item) in seen_bought or int(item) in blacklist  # 命中已购或黑名单
            recent = cats[max(0, pos - window) : pos]  # 最近 window 个类目
            if cats and pos > 0 and cats[pos] in recent:  # 类目重复
                bad = True  # 标记违反
            violations += int(bad)  # 累加违反数
    return violations / max(len(recommendations), 1)  # 违反率
