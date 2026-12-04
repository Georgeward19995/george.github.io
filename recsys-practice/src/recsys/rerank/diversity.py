"""MMR 多样性重排：在相关性和类目去重之间取平衡。"""

from __future__ import annotations  # 延迟解析类型注解

import pandas as pd  # 表格处理

from ..data.schema import CATEGORY_ID, ITEM_ID, USER_ID  # 字段常量


def mmr_rerank(
    df: pd.DataFrame,  # 打分候选
    lam: float = 0.7,  # 相关性权重
    max_per_category: int = 3,  # 单类目最多数量
    top_n: int = 10,  # 每用户保留数
) -> pd.DataFrame:
    """按 MMR 为每个用户挑选 top_n 个商品，并限制单类目数量。"""
    if df.empty:  # 输入为空
        out = df.copy()  # 复制空表
        out["reason"] = "mmr"  # 添加原因列
        return out  # 返回

    results = []  # 保存每个用户的结果
    for user, group in df.groupby(USER_ID, sort=False):  # 按用户分组
        group = group.sort_values("score", ascending=False).reset_index(drop=True)  # 按分数降序
        low, high = group["score"].min(), group["score"].max()  # 分数最小最大
        norm = (group["score"] - low) / (high - low + 1e-12)  # 归一化到 [0,1]
        selected_idx: list[int] = []  # 选中的下标
        selected_cats: list[int] = []  # 已选类目
        cat_count: dict[int, int] = {}  # 类目计数
        available = set(range(len(group)))  # 可选下标集合

        while available and len(selected_idx) < top_n:  # 未选满且还有候选
            best_idx, best_score = None, -1e9  # 当前最佳
            for idx in sorted(available):  # 遍历可用下标
                cat = int(group.at[idx, CATEGORY_ID])  # 候选类目
                if cat_count.get(cat, 0) >= max_per_category:  # 类目超限
                    continue  # 跳过
                redundancy = 1.0 if cat in selected_cats else 0.0  # 冗余度初始值
                if selected_cats:  # 已有选中类目
                    redundancy = max(  # 取最大冗余
                        1.0 if cat == c else 0.0 for c in selected_cats  # 与已选类目比较
                    )  # 冗余度
                score = lam * float(norm.iloc[idx]) - (1.0 - lam) * redundancy  # MMR 分数
                if score > best_score:  # 更优
                    best_idx, best_score = idx, score  # 更新最佳

            if best_idx is None:  # 没有可选商品
                break  # 结束选择

            selected_idx.append(best_idx)  # 记录选中下标
            cat = int(group.at[best_idx, CATEGORY_ID])  # 选中商品类目
            selected_cats.append(cat)  # 记录类目
            cat_count[cat] = cat_count.get(cat, 0) + 1  # 类目计数加 1
            available.discard(best_idx)  # 从可用集合移除

        part = group.iloc[selected_idx].copy()  # 取选中商品
        part["reason"] = "mmr"  # 标记原因
        part["final_rank"] = range(1, len(part) + 1)  # 最终排名
        results.append(part[[USER_ID, ITEM_ID, "score", CATEGORY_ID, "source", "reason", "final_rank"]])  # 保留标准列

    if not results:  # 没有结果
        out = df.copy()  # 复制输入
        out["reason"] = "mmr"  # 添加原因列
        return out  # 返回
    return pd.concat(results, ignore_index=True)  # 合并所有用户结果
