"""重排业务规则：过滤已购/黑名单/低分商品，并注入探索候选。"""

from __future__ import annotations  # 延迟解析类型注解

import numpy as np  # 随机数
import pandas as pd  # 表格处理

from ..data.schema import ITEM_ID, USER_ID  # 字段常量


def apply_rules(
    df: pd.DataFrame,  # 打分候选
    bought_items: dict[int, set] | None = None,  # 用户已购商品
    blacklist: set[int] | None = None,  # 黑名单商品
    min_score: float = 0.0,  # 最低分数阈值
) -> pd.DataFrame:
    """在排序前过滤低分、黑名单和用户已购买过的商品。"""
    bought_items = bought_items or {}  # 空字典
    blacklist = blacklist or set()  # 空集合
    out = df.copy()  # 复制输入
    out = out[out["score"] >= min_score]  # 过滤低分
    out = out[~out[ITEM_ID].isin(blacklist)]  # 过滤黑名单

    if bought_items:  # 有已购数据
        bought = out[USER_ID].apply(lambda u: bought_items.get(int(u), set()))  # 每行对应的已购集合
        out = out[[item not in seen for item, seen in zip(out[ITEM_ID], bought)]]  # 过滤已购商品
    return out.reset_index(drop=True)  # 重置索引后返回


def add_exploration(
    final_df: pd.DataFrame,  # 最终推荐列表
    candidate_pool: pd.DataFrame,  # 候选池
    ratio: float,  # 探索比例
    seed: int = 42,  # 随机种子
) -> pd.DataFrame:
    """用随机探索候选替换最终列表尾部的一小部分结果。"""
    if ratio <= 0 or candidate_pool.empty:  # 不探索或候选池为空
        return final_df  # 直接返回
    rng = np.random.default_rng(seed)  # 随机数生成器
    out = final_df.copy()  # 复制最终列表

    n_explore = max(1, int(np.ceil(len(out) * ratio)))  # 探索数量至少 1
    n_explore = min(n_explore, len(out))  # 不超过列表长度
    seen_pairs = set(zip(out[USER_ID], out[ITEM_ID]))  # 已推荐的 (user, item)
    available = candidate_pool[  # 可用探索候选
        [
            (u, i) not in seen_pairs  # 排除已推荐对
            for u, i in zip(candidate_pool[USER_ID], candidate_pool[ITEM_ID])  # 遍历候选池
        ]  # 布尔条件
    ]  # 可用候选
    if available.empty:  # 没有可用候选
        return out  # 直接返回

    sample = available.sample(n=min(n_explore, len(available)), random_state=int(seed))  # 随机采样
    sample = sample.copy()  # 复制采样结果
    sample["source"] = "exploration"  # 标记来源
    sample["reason"] = "exploration"  # 标记原因

    out = pd.concat([out.head(len(out) - n_explore), sample], ignore_index=True)  # 替换尾部
    return out  # 返回探索后的推荐列表
