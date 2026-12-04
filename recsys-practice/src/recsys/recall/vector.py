"""向量召回：双塔 embedding + FAISS/numpy 近似最近邻检索。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
from pathlib import Path  # 文件路径
from typing import Any, Dict, List  # 类型注解

import numpy as np  # 数组处理
import pandas as pd  # 表格处理
import torch  # PyTorch 张量和模型
from torch import nn  # 神经网络模块
from torch.utils.data import DataLoader, TensorDataset  # 数据加载器

from ..data.schema import ITEM_ID, LABEL, USER_ID  # 字段常量
from ..utils.io import ensure_dir  # 目录工具
from .base import RecallStrategy  # 召回基类


class TwoTower(nn.Module):
    """双塔模型：用户向量和商品向量点积作为匹配分数。"""

    def __init__(self, n_users: int, n_items: int, dim: int = 64) -> None:
        super().__init__()  # 初始化 nn.Module
        self.user_emb = nn.Embedding(n_users + 1, dim, padding_idx=0)  # 用户 embedding，0 留给 padding
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)  # 商品 embedding，0 留给 padding
        nn.init.normal_(self.user_emb.weight, std=0.05)  # 初始化用户向量
        nn.init.normal_(self.item_emb.weight, std=0.05)  # 初始化商品向量

        with torch.no_grad():  # 不需要梯度
            self.user_emb.weight[0].zero_()  # padding 用户向量置零
            self.item_emb.weight[0].zero_()  # padding 商品向量置零

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        return (self.user_emb(user_idx) * self.item_emb(item_idx)).sum(dim=-1)  # 向量点积作为 logit

    def item_vectors(self) -> np.ndarray:
        return self.item_emb.weight.detach().cpu().numpy()  # 导出商品向量

    def user_vectors(self) -> np.ndarray:
        return self.user_emb.weight.detach().cpu().numpy()  # 导出用户向量


class _ANNIndex:
    """FAISS 索引；没有 FAISS 时退回 numpy 暴力检索。"""

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = vectors.astype(np.float32)  # 保存 float32 向量
        self.backend = "numpy"  # 默认后端
        self.index = None  # FAISS 索引对象
        try:  # 尝试导入 FAISS
            import faiss  # 可选依赖

            self.index = faiss.IndexFlatIP(self.vectors.shape[1])  # 内积索引
            self.index.add(self.vectors)  # 加入商品向量
            self.backend = "faiss"  # 切换后端
        except Exception:  # pragma: no cover - depends on optional native package
            pass  # 没有 FAISS 就保持 numpy 后端

    def search(self, query: np.ndarray, top_k: int) -> np.ndarray:
        """返回每个查询向量最相似的 top_k 个商品向量下标。"""
        if self.backend == "faiss" and self.index is not None:  # 使用 FAISS
            return self.index.search(query.astype(np.float32), top_k)[1]  # 返回下标

        scores = query @ self.vectors.T  # numpy 内积分数
        k = min(top_k, scores.shape[1])  # top_k 不超过商品数
        idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]  # 粗取 TopK
        return idx[np.arange(len(scores))[:, None], np.argsort(-scores[np.arange(len(scores))[:, None], idx])]  # 按分数排序


class VectorRecall(RecallStrategy):
    """双塔 embedding + 近似最近邻检索召回。"""

    name = "vector"  # 策略名称

    def __init__(
        self,
        cfg: Dict[str, Any] | None = None,  # 配置
        vocab: Dict[str, Dict[int, int]] | None = None,  # ID 词表
        out_dir: str | Path | None = None,  # 模型输出目录
        logger: logging.Logger | None = None,  # 日志器
    ) -> None:
        cfg = cfg or {}  # 空配置按空字典处理
        self.dim = int(cfg.get("embedding_dim", 64))  # embedding 维度
        self.epochs = int(cfg.get("epochs", 3))  # 训练轮数
        self.batch_size = int(cfg.get("batch_size", 512))  # batch 大小
        self.lr = float(cfg.get("learning_rate", 0.003))  # 学习率
        self.top_k = int(cfg.get("top_k", 300))  # 每个用户召回数量
        self.vocab = vocab or {"user": {}, "item": {}}  # 保存词表
        self.out_dir = Path(out_dir) if out_dir else None  # 输出目录
        self.logger = logger  # 保存日志器
        self.model: TwoTower | None = None  # 双塔模型
        self.index: _ANNIndex | None = None  # ANN 索引
        self.idx_to_item: Dict[int, int] = {}  # embedding 下标到原始商品 ID
        self.user_seen: Dict[int, set] = {}  # 用户已看商品

    def fit(self, train_df: pd.DataFrame) -> None:
        """训练双塔模型，并构建商品向量索引。"""
        if USER_ID in train_df.columns and ITEM_ID in train_df.columns:  # 有原始 ID 列
            self.user_seen = train_df.groupby(USER_ID)[ITEM_ID].apply(set).to_dict()  # 记录用户已看商品
        df = train_df.dropna(subset=["user_idx", "item_idx"])  # 训练需要索引列
        if df.empty:  # 没有训练数据
            raise ValueError("VectorRecall needs labelled training samples")  # 报错
        n_users = max(self.vocab["user"].values(), default=0)  # 用户 embedding 规模
        n_items = max(self.vocab["item"].values(), default=0)  # 商品 embedding 规模
        self.model = TwoTower(n_users, n_items, self.dim)  # 创建模型

        users = torch.tensor(df["user_idx"].to_numpy(dtype=np.int64))  # 用户索引 Tensor
        items = torch.tensor(df["item_idx"].to_numpy(dtype=np.int64))  # 商品索引 Tensor
        labels = torch.tensor(df[LABEL].to_numpy(dtype=np.float32))  # 标签 Tensor
        loader = DataLoader(  # 构造 DataLoader
            TensorDataset(users, items, labels),  # 数据集
            batch_size=self.batch_size,  # batch 大小
            shuffle=True,  # 每轮打乱
        )  # DataLoader
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)  # Adam 优化器
        criterion = nn.BCEWithLogitsLoss()  # 二元交叉熵损失

        self.model.train()  # 进入训练模式
        for epoch in range(self.epochs):  # 遍历 epoch
            total_loss = 0.0  # 累计损失
            for u, i, y in loader:  # 遍历 batch
                optimizer.zero_grad()  # 清空梯度
                logits = self.model(u, i)  # 前向传播
                loss = criterion(logits, y)  # 计算损失
                loss.backward()  # 反向传播
                optimizer.step()  # 更新参数
                total_loss += float(loss.item()) * len(y)  # 累计加权损失
            if self.logger:  # 有日志器
                self.logger.info(  # 记录每个 epoch 损失
                    "[recall:vector] epoch=%d/%d loss=%.4f",  # 日志格式
                    epoch + 1,  # 当前 epoch
                    self.epochs,  # 总 epoch
                    total_loss / max(len(df), 1),  # 平均损失
                )  # 输出日志

        self._build_index()  # 构建 ANN 索引
        if self.out_dir:  # 指定了输出目录
            ensure_dir(self.out_dir)  # 确保目录存在
            torch.save(self.model.state_dict(), self.out_dir / "two_tower.pt")  # 保存模型参数
            np.save(self.out_dir / "item_vectors.npy", self.model.item_vectors())  # 保存商品向量

    def _build_index(self) -> None:
        """把所有商品 embedding 归一化后放进 ANN 索引。"""
        assert self.model is not None  # 模型必须已训练
        item_vectors = self.model.item_vectors()  # 商品向量
        raw_to_idx = self.vocab["item"]  # 原始商品 ID 到下标
        self.idx_to_item = {idx: raw for raw, idx in raw_to_idx.items()}  # 反向映射
        indices = sorted(self.idx_to_item)  # 按下标排序
        vectors = item_vectors[indices]  # 取对应向量
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)  # 计算模长
        vectors = vectors / np.maximum(norms, 1e-8)  # L2 归一化
        self.index = _ANNIndex(vectors)  # 构建索引

    def recall(self, request_df: pd.DataFrame, top_k: int | None = None) -> pd.DataFrame:
        """用用户向量检索相似商品，过滤已看商品后返回召回候选。"""
        if self.model is None or self.index is None:  # 未训练
            raise RuntimeError("VectorRecall must be fitted before recall()")  # 报错
        k = int(top_k or self.top_k)  # 实际召回数量
        self.model.eval()  # 进入推理模式

        unique_users = [int(u) for u in request_df[USER_ID].unique()]  # 去重用户
        user_indices = [self.vocab["user"].get(u, 0) for u in unique_users]  # 用户 embedding 下标
        with torch.no_grad():  # 不计算梯度
            vectors = self.model.user_emb(  # 用户向量
                torch.tensor(user_indices, dtype=torch.long)  # 转 Tensor
            ).cpu().numpy()  # 转 numpy

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)  # 用户向量模长
        vectors = vectors / np.maximum(norms, 1e-8)  # L2 归一化
        neighbors = self.index.search(vectors, min(k + 50, len(self.idx_to_item)))  # 多取邻居便于过滤

        users: List[int] = []  # 用户列表
        items: List[int] = []  # 商品列表
        scores: List[float] = []  # 分数列表
        item_vectors = self.index.vectors  # 商品向量
        for (user, user_idx, query_vec), row in zip(  # 遍历用户和邻居
            zip(unique_users, user_indices, vectors), neighbors  # 打包用户信息和邻居下标
        ):  # 每个用户
            seen = self.user_seen.get(user, set())  # 用户已看商品
            query = query_vec  # 查询向量
            chosen, sims = [], []  # 选中的商品和分数
            for idx in row:  # 遍历邻居
                raw_item = self.idx_to_item.get(int(idx))  # 还原原始商品 ID
                if raw_item is None or raw_item in seen:  # 无效或已看
                    continue  # 跳过
                chosen.append(raw_item)  # 选中商品
                sims.append(float(np.dot(query, item_vectors[int(idx)])))  # 计算相似度
                if len(chosen) >= k:  # 达到 k
                    break  # 提前结束
            users.extend([user] * len(chosen))  # 用户列表
            items.extend(chosen)  # 商品列表
            scores.extend(sims)  # 分数列表
        return self.make_frame(users, items, scores, self.name)  # 返回标准候选表
