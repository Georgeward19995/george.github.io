"""分阶段评估：召回、粗排/精排、重排，并提供汇总入口。"""

from __future__ import annotations  # 延迟解析类型注解

from typing import Any, Dict, Iterable, Set  # 类型注解

import numpy as np  # 数组处理
import pandas as pd  # 表格处理

from ..data.schema import ITEM_ID, LABEL, USER_ID  # 字段常量
from .metrics import (  # 指标函数
    coverage,  # 覆盖率
    diversity,  # 多样性
    gauc,  # GAUC
    hit_rate_at_k,  # 命中率
    logloss,  # LogLoss
    map_at_k,  # MAP
    mrr_at_k,  # MRR
    ndcg_at_k,  # NDCG
    precision_at_k,  # 准确率
    recall_at_k,  # 召回率
    rule_violation_rate,  # 规则违反率
)


def _truth_map(labels_df: pd.DataFrame) -> Dict[int, Set[int]]:
    """从标签表中提取每个用户的正样本商品集合。"""
    positives = labels_df[labels_df[LABEL] == 1]  # 只保留正样本
    return positives.groupby(USER_ID)[ITEM_ID].apply(set).to_dict()  # 用户到正样本集合


def _ranking_metrics(ranked: pd.DataFrame, truth: Dict[int, Set[int]], ks: Iterable[int]) -> Dict[str, float]:
    """按用户计算各个 K 下的排序指标，再对用户取平均。"""
    out: Dict[str, float] = {}  # 保存结果
    for k in ks:  # 遍历 K
        recalls, hits, precisions, maps, mrrs, ndcgs = [], [], [], [], [], []  # 各指标列表
        for user, group in ranked.groupby(USER_ID):  # 按用户分组
            target = truth.get(int(user), set())  # 该用户真实正样本
            pred = [int(i) for i in group[ITEM_ID].tolist()]  # 预测商品列表
            recalls.append(recall_at_k(pred, target, k))  # 召回率
            hits.append(hit_rate_at_k(pred, target, k))  # 命中率
            precisions.append(precision_at_k(pred, target, k))  # 准确率
            maps.append(map_at_k(pred, target, k))  # MAP
            mrrs.append(mrr_at_k(pred, target, k))  # MRR
            ndcgs.append(ndcg_at_k(pred, target, k))  # NDCG
        out[f"recall@{k}"] = float(np.mean(recalls)) if recalls else 0.0  # 平均召回率
        out[f"hit_rate@{k}"] = float(np.mean(hits)) if hits else 0.0  # 平均命中率
        out[f"precision@{k}"] = float(np.mean(precisions)) if precisions else 0.0  # 平均准确率
        out[f"map@{k}"] = float(np.mean(maps)) if maps else 0.0  # 平均 MAP
        out[f"mrr@{k}"] = float(np.mean(mrrs)) if mrrs else 0.0  # 平均 MRR
        out[f"ndcg@{k}"] = float(np.mean(ndcgs)) if ndcgs else 0.0  # 平均 NDCG
    return out  # 返回指标字典


def _to_probability(scores: pd.Series) -> np.ndarray:
    """把模型分数转成概率：已在 [0,1] 则裁剪，否则用 sigmoid。"""
    values = scores.to_numpy(dtype=float)  # 转数组
    if values.size and np.nanmin(values) >= 0 and np.nanmax(values) <= 1:  # 分数已在 [0,1]
        return np.clip(values, 1e-6, 1 - 1e-6)  # 裁剪到开区间
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))  # sigmoid 转换


def evaluate_recall(
    candidates: pd.DataFrame,  # 召回候选
    labels_df: pd.DataFrame,  # 标签表
    ks: Iterable[int],  # K 列表
    item_pool_size: int = 0,  # 商品池大小
) -> Dict[str, float]:
    """评估召回结果：排序指标 + 商品覆盖率。"""
    truth = _truth_map(labels_df)  # 真实正样本映射
    ranked = candidates.sort_values([USER_ID, "score"], ascending=[True, False])  # 按用户、分数排序
    result = _ranking_metrics(ranked, truth, ks)  # 计算排序指标
    result["coverage"] = coverage(candidates, item_pool_size)  # 计算覆盖率
    return result  # 返回结果


def evaluate_rank(
    scored_df: pd.DataFrame,  # 打分候选
    labels_df: pd.DataFrame,  # 标签表
    group_col: str = USER_ID,  # 分组列
) -> Dict[str, float]:
    """评估粗排/精排打分：AUC、GAUC 和 LogLoss。"""
    merged = scored_df.merge(  # 关联标签
        labels_df[[USER_ID, ITEM_ID, LABEL]],  # 标签列
        on=[USER_ID, ITEM_ID],  # 关联键
        how="inner",  # 内连接
    )  # 合并表
    if merged.empty:  # 没有可评估样本
        return {"auc": 0.5, "gauc": 0.5, "logloss": 1.0, "samples": 0}  # 返回默认值

    merged["prob"] = _to_probability(merged["score"])  # 分数转概率
    labels = merged[LABEL].to_numpy(dtype=float)  # 标签数组
    from .metrics import auc  # 导入 AUC 函数

    return {  # 返回指标
        "auc": auc(labels, merged["prob"]),  # AUC
        "gauc": gauc(merged, score_col="prob", label_col=LABEL, group_col=group_col),  # GAUC
        "logloss": logloss(labels, merged["prob"]),  # LogLoss
        "samples": float(len(merged)),  # 样本数
    }  # 指标字典


def evaluate_rerank(
    final_df: pd.DataFrame,  # 最终推荐表
    labels_df: pd.DataFrame,  # 标签表
    ks: Iterable[int],  # K 列表
    item_pool_size: int = 0,  # 商品池大小
    bought_items: Dict[int, Set[int]] | None = None,  # 用户已购商品
    blacklist: Iterable[int] = (),  # 黑名单
    window: int = 3,  # 类目窗口
) -> Dict[str, float]:
    """评估重排结果：排序指标 + 覆盖率 + 多样性 + 规则违反率。"""
    truth = _truth_map(labels_df)  # 真实正样本
    ranked = final_df.sort_values([USER_ID, "final_rank"], ascending=[True, True])  # 按最终排名排序
    result = _ranking_metrics(ranked, truth, ks)  # 排序指标
    result["coverage"] = coverage(final_df, item_pool_size)  # 覆盖率
    result["diversity"] = diversity(final_df)  # 多样性
    result["rule_violation_rate"] = rule_violation_rate(  # 规则违反率
        final_df, bought_items=bought_items, blacklist=blacklist, window=window  # 传入参数
    )  # 违反率
    return result  # 返回结果


def evaluate_all(
    candidates: pd.DataFrame,  # 召回候选
    coarse_scores: pd.DataFrame | None,  # 粗排结果，None 表示未启用
    fine_scores: pd.DataFrame | None,  # 精排结果，None 表示未启用
    final_df: pd.DataFrame,  # 最终推荐
    labels_df: pd.DataFrame,  # 标签表
    cfg: Dict[str, Any],  # 配置
) -> Dict[str, Dict[str, float]]:
    """汇总各阶段评估结果；某阶段传 None 表示未启用，不参与评估。"""
    ks = [int(k) for k in cfg["eval"].get("ks", [5, 10, 20])]  # K 列表
    processed = cfg["paths"]["processed"]  # 预处理目录

    item_pool = 0  # 商品池大小默认值
    try:  # 尝试读取商品特征
        from ..utils.io import read_parquet  # 导入读取函数

        item_pool = int(read_parquet(f"{processed}/item_features.parquet")[ITEM_ID].nunique())  # 商品池大小
    except Exception:  # 读取失败
        pass  # 保持默认值

    results: Dict[str, Dict[str, float]] = {  # 结果字典
        "recall": evaluate_recall(candidates, labels_df, ks, item_pool),  # 召回评估
        "rerank": evaluate_rerank(  # 重排评估
            final_df,  # 最终推荐
            labels_df,  # 标签
            ks,  # K 列表
            item_pool,  # 商品池
            window=int(cfg["rerank"].get("scatter", {}).get("window", 3)),  # 打散窗口
        ),  # 重排结果
    }  # 初始结果
    if coarse_scores is not None:  # 粗排启用
        results["coarse"] = evaluate_rank(coarse_scores, labels_df)  # 粗排评估
    if fine_scores is not None:  # 精排启用
        results["fine"] = evaluate_rank(fine_scores, labels_df)  # 精排评估
    return results  # 返回全部结果
