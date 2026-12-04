"""精排预测：加载最佳 checkpoint，给粗排候选打分并保留 TopN。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
from pathlib import Path  # 文件路径
from typing import Any, Dict  # 类型注解

import numpy as np  # 数组处理
import pandas as pd  # 表格处理
import torch  # PyTorch
from torch.utils.data import DataLoader  # 数据加载器

from ..data.dataset import RankingDataset, collate_batch  # 数据集封装
from ..data.features import build_candidate_features  # 候选特征构造
from ..data.schema import CANDIDATE_COLUMNS, CATEGORY_ID  # 字段常量
from .model import FineRankModel  # 精排模型


def score_candidates(
    candidates: pd.DataFrame,  # 粗排候选集
    cfg: Dict[str, Any],  # 配置
    logger: logging.Logger | None = None,  # 日志器
) -> pd.DataFrame:
    """加载最佳精排模型，对粗排候选打分并保留每个用户的 TopN。"""
    checkpoint_path = Path(cfg["paths"]["rank"]) / "fine_model.pt"  # checkpoint 路径
    if not checkpoint_path.exists():  # 不存在
        raise FileNotFoundError(f"Fine model not found: {checkpoint_path}")  # 报错

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)  # 加载 checkpoint
    sizes = checkpoint["sizes"]  # 词表规模
    rank_cfg = checkpoint.get("rank_cfg", cfg["rank"]["fine"])  # 训练时配置
    feature_cols = checkpoint["feature_cols"]  # 特征列

    model = FineRankModel(  # 重建模型结构
        n_users=int(sizes["user"]),  # 用户数
        n_items=int(sizes["item"]),  # 商品数
        n_categories=int(sizes["category"]),  # 类目数
        feature_dim=len(feature_cols),  # 数值特征维度
        embedding_dim=int(rank_cfg.get("embedding_dim", 32)),  # embedding 维度
        hidden_dim=int(rank_cfg.get("hidden_dim", 64)),  # 隐层维度
        sequence_dim=int(rank_cfg.get("sequence_dim", 32)),  # 序列维度
        dropout=0.0,  # 推理关闭 dropout
    )  # 模型实例
    model.load_state_dict(checkpoint["state_dict"])  # 加载参数
    model.eval()  # 评估模式

    features = build_candidate_features(candidates, cfg)  # 构造候选特征
    dataset = RankingDataset(  # 构造数据集
        features,  # 候选特征
        feature_cols,  # 特征列
        int(cfg["data"].get("history_seq_len", 50)),  # 序列长度
    )  # RankingDataset
    loader = DataLoader(  # 构造 DataLoader
        dataset,  # 数据集
        batch_size=int(rank_cfg.get("batch_size", 512)),  # batch 大小
        shuffle=False,  # 不打乱
        collate_fn=collate_batch,  # 组 batch 函数
    )  # DataLoader

    preds: list[float] = []  # 保存预测概率
    with torch.no_grad():  # 不计算梯度
        for batch in loader:  # 遍历 batch
            preds.extend(torch.sigmoid(model(batch)).cpu().numpy().tolist())  # 收集预测
    features["score"] = np.asarray(preds, dtype=np.float32)  # 写回分数列

    features = features.sort_values(["user_id", "score"], ascending=[True, False])  # 按用户、分数排序
    features["rank_in_source"] = features.groupby("user_id").cumcount() + 1  # 用户内排名
    top_n = int(cfg["rank"]["fine"].get("top_n", 30))  # 每用户保留数
    out = features[features["rank_in_source"] <= top_n].copy()  # 截断 TopN
    out["source"] = "fine"  # 标记来源

    if logger:  # 有日志器
        logger.info("[fine] input=%d output=%d", len(candidates), len(out))  # 记录输入输出量

    columns = CANDIDATE_COLUMNS + [CATEGORY_ID]  # 输出列
    if "sources" in out.columns:  # 有来源列
        columns.append("sources")  # 追加来源列
    return out[columns]  # 返回标准列
