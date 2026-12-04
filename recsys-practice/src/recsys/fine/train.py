"""精排训练：训练 FineRankModel，按验证集 AUC 早停并保存最佳 checkpoint。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
from pathlib import Path  # 文件路径
from typing import Any, Dict  # 类型注解

import numpy as np  # 数组处理
import pandas as pd  # 表格处理
import torch  # PyTorch
from sklearn.metrics import roc_auc_score  # AUC 计算
from torch import nn  # 损失函数
from torch.utils.data import DataLoader  # 数据加载器

from ..data.dataset import RankingDataset, collate_batch  # 数据集封装
from ..data.features import NUMERIC_FEATURES  # 数值特征列表
from ..utils.io import ensure_dir, read_parquet, read_vocab  # IO 工具
from .model import FineRankModel  # 精排模型


def _safe_auc(labels: np.ndarray, preds: np.ndarray) -> float:
    """验证集中只有一个类别时 AUC 无意义，返回 0.5。"""
    if len(np.unique(labels)) < 2:  # 只有一个类别
        return 0.5  # 返回中性值
    return float(roc_auc_score(labels, preds))  # 正常计算 AUC


def train_fine(cfg: Dict[str, Any], logger: logging.Logger | None = None) -> Path:
    """训练精排模型，返回最佳 checkpoint 路径。"""
    rank_cfg = cfg["rank"]["fine"]  # 精排配置
    processed = Path(cfg["paths"]["processed"])  # 预处理目录
    out_dir = ensure_dir(cfg["paths"]["rank"])  # 输出目录
    vocab = read_vocab(processed / "vocab.json")  # 读取词表
    train_df = read_parquet(processed / "train_features.parquet")  # 训练特征
    valid_df = read_parquet(processed / "valid_features.parquet")  # 验证特征
    feature_cols = list(NUMERIC_FEATURES)  # 数值特征列
    seq_len = int(cfg["data"].get("history_seq_len", 50))  # 序列长度

    sizes = {key: max(mapping.values(), default=0) for key, mapping in vocab.items()}  # 各类词表规模
    model = FineRankModel(  # 创建模型
        n_users=sizes["user"],  # 用户数
        n_items=sizes["item"],  # 商品数
        n_categories=sizes["category"],  # 类目数
        feature_dim=len(feature_cols),  # 数值特征维度
        embedding_dim=int(rank_cfg.get("embedding_dim", 32)),  # embedding 维度
        hidden_dim=int(rank_cfg.get("hidden_dim", 64)),  # 隐层维度
        sequence_dim=int(rank_cfg.get("sequence_dim", 32)),  # 序列维度
        dropout=float(rank_cfg.get("dropout", 0.1)),  # dropout
    )  # 模型实例
    optimizer = torch.optim.AdamW(  # 优化器
        model.parameters(),  # 模型参数
        lr=float(rank_cfg.get("learning_rate", 1e-3)),  # 学习率
        weight_decay=float(rank_cfg.get("weight_decay", 1e-5)),  # 权重衰减
    )  # AdamW
    criterion = nn.BCEWithLogitsLoss()  # 损失函数

    train_loader = DataLoader(  # 训练 DataLoader
        RankingDataset(train_df, feature_cols, seq_len),  # 训练数据集
        batch_size=int(rank_cfg.get("batch_size", 512)),  # batch 大小
        shuffle=True,  # 打乱
        collate_fn=collate_batch,  # 组 batch 函数
    )  # DataLoader
    valid_loader = DataLoader(  # 验证 DataLoader
        RankingDataset(valid_df, feature_cols, seq_len),  # 验证数据集
        batch_size=int(rank_cfg.get("batch_size", 512)),  # batch 大小
        shuffle=False,  # 不打乱
        collate_fn=collate_batch,  # 组 batch 函数
    )  # DataLoader

    best_auc = -1.0  # 最佳 AUC
    patience = int(rank_cfg.get("early_stopping_patience", 2))  # 早停耐心值
    stale = 0  # 未提升轮数
    checkpoint_path = out_dir / "fine_model.pt"  # checkpoint 路径
    epochs = int(rank_cfg.get("epochs", 6))  # 最大 epoch 数

    for epoch in range(epochs):  # 遍历 epoch
        model.train()  # 训练模式
        total_loss = 0.0  # 累计损失
        for batch in train_loader:  # 遍历 batch
            optimizer.zero_grad()  # 清空梯度
            logits = model(batch)  # 前向传播
            loss = criterion(logits, batch["label"])  # 计算损失
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数
            total_loss += float(loss.item()) * len(batch["label"])  # 累计加权损失

        model.eval()  # 评估模式
        valid_labels, valid_preds = [], []  # 保存验证标签和预测
        with torch.no_grad():  # 不计算梯度
            for batch in valid_loader:  # 遍历验证 batch
                probs = torch.sigmoid(model(batch))  # 预测概率
                valid_preds.extend(probs.cpu().numpy().tolist())  # 收集预测
                valid_labels.extend(batch["label"].cpu().numpy().tolist())  # 收集标签
        auc = _safe_auc(np.asarray(valid_labels), np.asarray(valid_preds))  # 计算 AUC

        if logger:  # 有日志器
            logger.info(  # 记录每轮结果
                "[fine] epoch=%d/%d loss=%.4f valid_auc=%.4f",  # 日志格式
                epoch + 1,  # 当前 epoch
                epochs,  # 总 epoch
                total_loss / max(len(train_df), 1),  # 平均损失
                auc,  # 验证 AUC
            )  # 输出日志

        if auc > best_auc:  # AUC 提升
            best_auc = auc  # 更新最佳 AUC
            stale = 0  # 重置未提升计数
            torch.save(  # 保存 checkpoint
                {
                    "state_dict": model.state_dict(),  # 模型参数
                    "sizes": sizes,  # 词表规模
                    "feature_cols": feature_cols,  # 特征列
                    "rank_cfg": rank_cfg,  # 精排配置
                    "best_auc": best_auc,  # 最佳 AUC
                },  # checkpoint 内容
                checkpoint_path,  # 保存路径
            )  # 写入文件
        else:  # AUC 未提升
            stale += 1  # 未提升轮数加 1
            if stale >= patience:  # 达到早停条件
                break  # 提前结束训练

    if logger:  # 有日志器
        logger.info("[fine] best_auc=%.4f checkpoint=%s", best_auc, checkpoint_path)  # 记录最佳结果
    return checkpoint_path  # 返回 checkpoint 路径
