"""负样本采样：为每个正样本采样未见的 (user, item) 负样本。"""

from __future__ import annotations  # 延迟解析类型注解

import numpy as np  # 随机数与数组
import pandas as pd  # 表格处理

from .schema import ITEM_ID, USER_ID  # 商品和用户字段


def _sample_items(
    rng: np.random.Generator,  # 随机数生成器
    pool: np.ndarray,  # 商品池
    size: int,  # 采样数量
    strategy: str,  # 采样策略
    item_pop: pd.Series | None,  # 商品热度
) -> np.ndarray:
    """从商品池中抽取 size 个商品；popular 策略按热度平方根加权。"""
    if pool.size == 0:  # 商品池为空
        raise ValueError("Item pool is empty; cannot sample negatives")  # 无法采样
    if strategy == "popular" and item_pop is not None:  # 按热度加权采样
        probs = np.array([np.sqrt(float(item_pop.get(i, 1.0))) for i in pool], dtype=np.float64)  # 热度平方根作概率
        total = probs.sum()  # 概率总和
        if total > 0:  # 总概率有效
            probs = probs / total  # 归一化
        else:  # 总概率为 0
            probs = None  # 退化为均匀采样
    else:  # 非 popular 策略
        probs = None  # 均匀采样
    return rng.choice(pool, size=size, replace=True, p=probs)  # 允许重复采样


def negative_sample(
    users: list | np.ndarray | pd.Series,  # 正样本用户
    positive_items: list | np.ndarray | pd.Series,  # 正样本商品
    item_pool: np.ndarray,  # 商品池
    ratio: int = 4,  # 正负样本比例
    strategy: str = "popular",  # 采样策略
    seed: int = 42,  # 随机种子
    item_pop: pd.Series | None = None,  # 商品热度
    user_history_items: dict | None = None,  # 用户历史商品
    max_attempts: int = 10,  # 最大重试次数
) -> pd.DataFrame:
    """采样负样本 (user, item)，避开用户已见过的正样本和历史商品。"""
    users = np.asarray(users)  # 转成 ndarray
    positive_items = np.asarray(positive_items)  # 转成 ndarray
    n_pos = len(users)  # 正样本数量
    if n_pos == 0:  # 没有正样本
        return pd.DataFrame(columns=[USER_ID, ITEM_ID, "label"])  # 返回空表

    target_size = n_pos * int(ratio)  # 目标负样本数
    rng = np.random.default_rng(seed)  # 创建随机数生成器
    pool = np.asarray(item_pool)  # 商品池转 ndarray

    sampled_items = _sample_items(rng, pool, target_size, strategy, item_pop)  # 采样商品
    sampled_users = np.repeat(users, ratio)  # 每个用户重复 ratio 次

    pos_set = set(zip(users.tolist(), positive_items.tolist()))  # 正样本对集合
    hist_map = user_history_items or {}  # 用户历史商品映射

    for attempt in range(max_attempts):  # 最多重试 max_attempts 次
        conflict = np.array(  # 冲突标记
            [
                (u, i) in pos_set or i in hist_map.get(u, ())  # 命中正样本或历史商品
                for u, i in zip(sampled_users, sampled_items)  # 遍历所有采样对
            ],
            dtype=bool,  # 布尔数组
        )  # 冲突数组
        if not conflict.any():  # 没有冲突
            break  # 提前结束
        sampled_items[conflict] = _sample_items(  # 重新采样冲突位置
            rng, pool, int(conflict.sum()), strategy, item_pop  # 只补冲突数量
        )  # 替换冲突商品

    return pd.DataFrame({USER_ID: sampled_users, ITEM_ID: sampled_items, "label": 0})  # 负样本标签为 0
