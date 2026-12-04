"""ItemCF 召回：加权用户-物品矩阵 + 物品相似度 + TopK 邻居剪枝。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
from typing import Any, Dict  # 类型注解

import numpy as np  # 数组处理
import pandas as pd  # 表格处理
from scipy import sparse  # 稀疏矩阵

from ..data.schema import BEHAVIOR, ITEM_ID, USER_ID  # 字段常量
from .base import RecallStrategy  # 召回基类


class ItemCFRecall(RecallStrategy):
    """带 TopK 邻居剪枝的加权 ItemCF 召回。"""

    name = "itemcf"  # 策略名称

    def __init__(
        self,
        cfg: Dict[str, Any] | None = None,  # 配置
        logger: logging.Logger | None = None,  # 日志器
    ) -> None:
        cfg = cfg or {}  # 空配置按空字典处理
        self.top_k = int(cfg.get("top_k", 300))  # 每个用户召回数量
        self.neighbor_k = int(cfg.get("neighbor_top_k", 80))  # 每个商品保留的邻居数
        self.decay = float(cfg.get("weight_decay", 0.85))  # 邻居衰减系数
        self.behavior_weights: Dict[str, float] = cfg.get("behavior_weights", {})  # 行为权重
        if isinstance(self.behavior_weights, dict):  # 权重是字典
            self.behavior_weights = dict(self.behavior_weights)  # 复制一份
        else:  # 权重格式不对
            self.behavior_weights = {}  # 置空
        self.logger = logger  # 保存日志器
        self.user_map: Dict[int, int] = {}  # 原始用户 ID 到矩阵下标
        self.item_map: Dict[int, int] = {}  # 原始商品 ID 到矩阵下标
        self.item_ids: np.ndarray = np.array([], dtype=np.int64)  # 矩阵下标到原始商品 ID
        self.user_item: sparse.csr_matrix | None = None  # 用户-物品矩阵
        self.item_sim: sparse.csr_matrix | None = None  # 物品相似度矩阵

    def fit(self, train_df: pd.DataFrame) -> None:
        """构建用户-物品矩阵并计算归一化后的物品相似度矩阵。"""
        df = train_df[[USER_ID, ITEM_ID, BEHAVIOR]].dropna()  # 只取需要的列并去空
        users = np.sort(df[USER_ID].unique())  # 用户列表并排序
        items = np.sort(df[ITEM_ID].unique())  # 商品列表并排序
        self.user_map = {int(u): i for i, u in enumerate(users)}  # 用户 ID 到下标
        self.item_map = {int(i): j for j, i in enumerate(items)}  # 商品 ID 到下标
        self.item_ids = items.astype(np.int64)  # 保存原始商品 ID

        u_idx = df[USER_ID].map(self.user_map).to_numpy(dtype=np.int64)  # 用户下标
        i_idx = df[ITEM_ID].map(self.item_map).to_numpy(dtype=np.int64)  # 商品下标
        weights = (  # 行为权重
            df[BEHAVIOR].map(self.behavior_weights).fillna(1.0).to_numpy(dtype=np.float32)  # 缺失权重按 1
        )  # 权重数组

        self.user_item = sparse.csr_matrix(  # 构造用户-物品稀疏矩阵
            (weights, (u_idx, i_idx)),  # 值及坐标
            shape=(len(users), len(items)),  # 矩阵形状
            dtype=np.float32,  # 数据类型
        )  # CSR 矩阵
        self.user_item.sum_duplicates()  # 合并重复坐标

        sim = (self.user_item.T @ self.user_item).tocsr()  # 共现矩阵
        norm = np.sqrt(sim.diagonal()).astype(np.float32)  # 对角线开方得到模长
        inv = sparse.diags(1.0 / np.maximum(norm, 1e-8))  # 模长倒数对角矩阵
        sim = (inv @ sim @ inv).tocsr()  # 余弦归一化
        self.item_sim = self._prune(sim)  # 剪枝保留 TopK 邻居

        if self.logger:  # 有日志器
            self.logger.info(  # 记录矩阵规模
                "[recall:itemcf] users=%d items=%d nnz=%d",  # 日志格式
                len(users),  # 用户数
                len(items),  # 商品数
                self.item_sim.nnz,  # 非零元素数
            )  # 输出日志

    def _prune(self, sim: sparse.csr_matrix) -> sparse.csr_matrix:
        """对每个物品保留 TopK 邻居，并按距离衰减相似度。"""
        rows, cols, data = [], [], []  # 保存新矩阵的坐标和值
        k = min(self.neighbor_k, sim.shape[0])  # 邻居数上限
        for i in range(sim.shape[0]):  # 遍历每个物品
            start, end = sim.indptr[i], sim.indptr[i + 1]  # 当前行在 CSR 中的范围
            indices = sim.indices[start:end]  # 邻居下标
            values = sim.data[start:end]  # 相似度
            values = values * (self.decay ** np.arange(len(values), dtype=np.float32))  # 越远权重越低
            if len(values) > k:  # 邻居数超过上限
                keep = np.argpartition(np.abs(values), -k)[-k:]  # 取绝对值最大的 k 个
                indices, values = indices[keep], values[keep]  # 只保留选中的邻居
            keep_mask = values > 1e-6  # 过滤极小值
            rows.extend([i] * int(keep_mask.sum()))  # 行坐标
            cols.extend(indices[keep_mask].tolist())  # 列坐标
            data.extend(values[keep_mask].tolist())  # 矩阵值
        return sparse.csr_matrix(  # 构造剪枝后的矩阵
            (np.asarray(data, dtype=np.float32), (rows, cols)),  # 值和坐标
            shape=sim.shape,  # 形状不变
            dtype=np.float32,  # 数据类型
        )  # 返回 CSR 矩阵

    def recall(self, request_df: pd.DataFrame, top_k: int) -> pd.DataFrame:
        """根据用户历史商品和相似度矩阵召回 TopK 商品。"""
        if self.user_item is None or self.item_sim is None:  # 未训练
            raise RuntimeError("ItemCFRecall must be fitted before recall()")  # 报错
        users, items, scores = [], [], []  # 保存召回结果
        for raw_user in request_df[USER_ID].unique():  # 遍历请求用户
            u = self.user_map.get(int(raw_user))  # 找矩阵下标
            if u is None:  # 用户不在训练集中
                continue  # 跳过

            user_vec = self.user_item.getrow(u)  # 用户行向量
            score_vec = (user_vec @ self.item_sim).toarray().ravel()  # 用户对所有商品的召回分数
            seen = user_vec.indices  # 用户已交互商品
            score_vec[seen] = -np.inf  # 过滤已看商品

            candidates = np.argpartition(-score_vec, min(top_k, len(score_vec) - 1))[:top_k]  # 取 TopK 下标
            candidates = candidates[np.argsort(-score_vec[candidates])]  # 按分数降序
            valid = candidates[np.isfinite(score_vec[candidates])]  # 只保留分数有限的商品
            users.extend([int(raw_user)] * len(valid))  # 用户列表
            items.extend(self.item_ids[valid].tolist())  # 商品列表
            scores.extend(score_vec[valid].astype(float).tolist())  # 分数列表
        return self.make_frame(users, items, scores, self.name)  # 返回标准候选表
