"""召回策略抽象基类：统一各召回分支的输入输出格式。"""

from __future__ import annotations  # 延迟解析类型注解

from abc import ABC, abstractmethod  # 抽象基类工具

import pandas as pd  # 表格处理

from ..data.schema import CANDIDATE_COLUMNS  # 候选集标准列


class RecallStrategy(ABC):
    """召回策略通用接口，返回统一格式的候选 DataFrame。"""

    name: str = "base"  # 策略名称

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> None:
        """从历史行为中学习统计信息或模型参数。"""

    @abstractmethod
    def recall(self, request_df: pd.DataFrame, top_k: int) -> pd.DataFrame:
        """为 request_df 中的每个用户返回 top-k 个候选商品。"""

    @staticmethod
    def make_frame(
        users: list,  # 用户列表
        items: list,  # 商品列表
        scores: list,  # 分数列表
        source: str,  # 召回来源
    ) -> pd.DataFrame:
        """把用户、商品、分数列表整理成标准候选表，并计算来源内排名。"""
        df = pd.DataFrame(  # 构造候选表
            {"user_id": users, "item_id": items, "score": scores, "source": source}  # 四列基础信息
        )  # 候选 DataFrame
        if df.empty:  # 空表
            df["rank_in_source"] = pd.Series(dtype="int64")  # 添加空排名列
            return df[CANDIDATE_COLUMNS]  # 返回标准列
        df["rank_in_source"] = (  # 计算来源内排名
            df.groupby("user_id")["score"]  # 按用户分组
            .rank(method="first", ascending=False)  # 分数降序，相同分数按出现顺序
            .astype("int64")  # 转成整数
        )  # 排名列
        return df[CANDIDATE_COLUMNS]  # 返回标准列
