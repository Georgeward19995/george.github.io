"""多路召回融合：RRF 或 min-max 归一化加权。"""

from __future__ import annotations  # 延迟解析类型注解

from typing import Dict, List  # 类型注解

import pandas as pd  # 表格处理

from ..data.schema import CANDIDATE_COLUMNS  # 候选集标准列


def fuse_candidates(
    candidates: Dict[str, pd.DataFrame],  # 各分支候选
    method: str = "rrf",  # 融合方法
    weights: Dict[str, float] | None = None,  # 分支权重
    rrf_k: int = 60,  # RRF 平滑常数
    final_top_k: int = 500,  # 每用户最终保留数
) -> pd.DataFrame:
    """用 RRF 或 min-max 加权分数融合多路召回候选。"""
    weights = weights or {}  # 空权重按空字典处理
    frames: List[pd.DataFrame] = []  # 保存各分支处理后的候选

    for source, df in candidates.items():  # 遍历各召回分支
        if df is None or df.empty:  # 空分支
            continue  # 跳过
        part = df.copy()  # 复制候选
        part["source"] = source  # 标记来源

        part["rank_in_branch"] = (  # 分支内排名
            part.groupby("user_id")["score"].rank(method="first", ascending=False)  # 按用户、分数降序排名
        )  # 排名列

        grouped = part.groupby("user_id")["score"]  # 按用户分组分数
        low = grouped.transform("min")  # 每用户最小分数
        high = grouped.transform("max")  # 每用户最大分数
        part["norm_score"] = ((part["score"] - low) / (high - low + 1e-12)).fillna(1.0)  # min-max 归一化
        part["branch_weight"] = float(weights.get(source, 1.0))  # 分支权重，默认 1
        part["rrf_score"] = part["branch_weight"] / (rrf_k + part["rank_in_branch"])  # RRF 分数
        part["weighted_score"] = part["branch_weight"] * part["norm_score"]  # 加权分数
        frames.append(part)  # 保存该分支

    if not frames:  # 没有有效分支
        return pd.DataFrame(columns=CANDIDATE_COLUMNS + ["sources"])  # 返回空候选表

    merged = pd.concat(frames, ignore_index=True)  # 合并所有分支

    agg = (  # 按用户-商品聚合
        merged.groupby(["user_id", "item_id"])  # 分组键
        .agg(  # 聚合方式
            rrf_score=("rrf_score", "sum"),  # RRF 分数求和
            weighted_score=("weighted_score", "sum"),  # 加权分数求和
            sources=("source", lambda s: "|".join(sorted(set(s)))),  # 拼接来源
        )  # 聚合规则
        .reset_index()  # 重置索引
    )  # 聚合结果

    agg["score"] = agg["rrf_score"] if method == "rrf" else agg["weighted_score"]  # 选择最终分数
    agg = agg.sort_values(["user_id", "score"], ascending=[True, False])  # 按用户、分数排序
    agg["rank_in_source"] = agg.groupby("user_id").cumcount() + 1  # 用户内排名
    fused = agg[agg["rank_in_source"] <= final_top_k].copy()  # 每用户保留 TopK
    fused["source"] = "fused"  # 来源标记为融合
    return fused[CANDIDATE_COLUMNS + ["sources", "rrf_score", "weighted_score"]].reset_index(  # 返回标准列
        drop=True  # 丢弃旧索引
    )  # 返回融合候选表
