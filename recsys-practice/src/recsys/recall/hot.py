"""热门召回：全局热度 + 近期热度 + 类目归一化热度。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
from typing import Any, Dict, List  # 类型注解

import numpy as np  # 数组处理
import pandas as pd  # 表格处理

from ..data.schema import BEHAVIOR, CATEGORY_ID, DATE, ITEM_ID, USER_ID  # 字段常量
from .base import RecallStrategy  # 召回基类


class HotRecall(RecallStrategy):
    """全局 + 近期 + 类目归一化热度召回。"""

    name = "hot"  # 策略名称

    def __init__(
        self,
        cfg: Dict[str, Any] | None = None,  # 配置
        logger: logging.Logger | None = None,  # 日志器
    ) -> None:
        cfg = cfg or {}  # 空配置按空字典处理
        self.top_k = int(cfg.get("top_k", 200))  # 每个用户召回数量
        self.recent_days = int(cfg.get("recent_days", 2))  # 近期天数
        self.category_cap = int(cfg.get("category_cap", 20))  # 单类目最多推荐数
        self.behavior_weights: Dict[str, float] = dict(cfg.get("behavior_weights", {}))  # 行为权重
        self.logger = logger  # 保存日志器
        self.item_score: pd.Series | None = None  # 商品热度分数
        self.item_category: Dict[int, int] = {}  # 商品到类目的映射
        self.user_seen: Dict[int, set] = {}  # 用户已看商品

    @staticmethod
    def _normalize(values: pd.Series) -> pd.Series:
        """把分数线性归一化到 [0, 1]；全相等时返回全 1。"""
        low, high = values.min(), values.max()  # 最小值和最大值
        if high <= low:  # 所有值相等
            return pd.Series(np.ones(len(values)), index=values.index)  # 返回全 1
        return (values - low) / (high - low)  # 线性归一化

    def fit(self, train_df: pd.DataFrame) -> None:
        """计算商品热度分数，并记录商品类目和用户已看商品。"""
        df = train_df.copy()  # 复制训练数据
        df["w"] = df[BEHAVIOR].map(self.behavior_weights).fillna(1.0)  # 行为权重列
        max_date = pd.to_datetime(df[DATE]).max()  # 训练数据最大日期
        cutoff = (max_date - pd.Timedelta(days=self.recent_days - 1)).strftime("%Y-%m-%d")  # 近期起始日期

        global_score = df.groupby(ITEM_ID)["w"].sum()  # 全局热度
        recent_score = df[df[DATE] >= cutoff].groupby(ITEM_ID)["w"].sum()  # 近期热度
        recent_score = recent_score.reindex(global_score.index).fillna(0.0)  # 对齐商品索引
        item_cat = df.groupby(ITEM_ID)[CATEGORY_ID].agg(lambda s: int(s.iloc[0]))  # 商品类目
        cat_total = item_cat.map(df.groupby(CATEGORY_ID)["w"].sum())  # 类目总热度
        cat_norm = global_score / np.sqrt(cat_total.reindex(global_score.index).fillna(1.0))  # 类目归一化分数

        score = (  # 综合热度分数
            0.5 * self._normalize(global_score)  # 全局热度占 50%
            + 0.3 * self._normalize(recent_score)  # 近期热度占 30%
            + 0.2 * self._normalize(cat_norm)  # 类目归一化占 20%
        )  # 最终分数
        self.item_score = score.astype(float)  # 保存商品分数
        self.item_category = item_cat.to_dict()  # 保存商品类目
        self.user_seen = df.groupby(USER_ID)[ITEM_ID].apply(set).to_dict()  # 保存用户已看商品
        if self.logger:  # 有日志器
            self.logger.info("[recall:hot] scored_items=%d", len(score))  # 记录打分商品数

    def recall(self, request_df: pd.DataFrame, top_k: int) -> pd.DataFrame:
        """按热度从高到低为每个用户挑选 top_k 个未看过的商品。"""
        if self.item_score is None:  # 未训练
            raise RuntimeError("HotRecall must be fitted before recall()")  # 报错
        ranked = self.item_score.sort_values(ascending=False)  # 按分数降序
        users, items, scores = [], [], []  # 保存召回结果
        for raw_user in request_df[USER_ID].unique():  # 遍历请求用户
            seen = self.user_seen.get(int(raw_user), set())  # 用户已看商品
            chosen: List[int] = []  # 选中的商品
            cat_count: Dict[int, int] = {}  # 类目计数

            for item, score in ranked.items():  # 按热度遍历商品
                item = int(item)  # 转 int
                if item in seen:  # 用户已看过
                    continue  # 跳过
                cat = self.item_category.get(item, 0)  # 商品类目
                if cat_count.get(cat, 0) >= self.category_cap:  # 类目超限
                    continue  # 跳过
                chosen.append(item)  # 选中商品
                cat_count[cat] = cat_count.get(cat, 0) + 1  # 类目计数加 1
                if len(chosen) >= top_k:  # 达到 top_k
                    break  # 提前结束

            users.extend([int(raw_user)] * len(chosen))  # 用户列表
            items.extend(chosen)  # 商品列表
            scores.extend(float(ranked.loc[i]) for i in chosen)  # 分数列表
        return self.make_frame(users, items, scores, self.name)  # 返回标准候选表
