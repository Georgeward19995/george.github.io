"""精排模型：Embedding + 历史行为注意力 + 数值特征 MLP。"""

from __future__ import annotations  # 延迟解析类型注解

from typing import Dict  # 类型注解

import torch  # PyTorch 张量和函数
from torch import nn  # 神经网络模块


class FineRankModel(nn.Module):
    """Embedding + 历史行为注意力 + 数值特征 MLP 的精排模型。"""

    def __init__(
        self,
        n_users: int,  # 用户词表大小
        n_items: int,  # 商品词表大小
        n_categories: int,  # 类目词表大小
        feature_dim: int,  # 数值特征维度
        embedding_dim: int = 32,  # embedding 维度
        hidden_dim: int = 64,  # 隐层维度
        sequence_dim: int = 32,  # 序列向量维度
        dropout: float = 0.1,  # dropout 概率
    ) -> None:
        super().__init__()  # 初始化 nn.Module

        self.user_emb = nn.Embedding(n_users + 1, embedding_dim, padding_idx=0)  # 用户 embedding
        self.item_emb = nn.Embedding(n_items + 1, embedding_dim, padding_idx=0)  # 商品 embedding
        self.cat_emb = nn.Embedding(n_categories + 1, embedding_dim, padding_idx=0)  # 类目 embedding
        self.seq_proj = nn.Linear(embedding_dim, sequence_dim)  # 历史序列投影
        self.attn = nn.Linear(sequence_dim, 1)  # 注意力打分

        self.numeric_mlp = nn.Sequential(  # 数值特征 MLP
            nn.Linear(feature_dim, hidden_dim),  # 全连接
            nn.ReLU(),  # 激活
            nn.Dropout(dropout),  # dropout
        )  # 数值特征编码器

        self.head = nn.Sequential(  # 最终打分头
            nn.Linear(embedding_dim * 3 + sequence_dim + hidden_dim, hidden_dim),  # 拼接后降维
            nn.ReLU(),  # 激活
            nn.Dropout(dropout),  # dropout
            nn.Linear(hidden_dim, 1),  # 输出 logit
        )  # 打分头

        for emb in (self.user_emb, self.item_emb, self.cat_emb):  # 遍历三类 embedding
            nn.init.normal_(emb.weight, std=0.05)  # 正态分布初始化
            with torch.no_grad():  # 不需要梯度
                emb.weight[0].zero_()  # padding 行置零

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """输入 batch 字典，输出每条样本精排 logit。"""
        u = self.user_emb(batch["user_idx"])  # 用户向量
        i = self.item_emb(batch["item_idx"])  # 商品向量
        c = self.cat_emb(batch["cat_idx"])  # 类目向量

        hist = batch["hist_seq"]  # 历史商品序列
        mask = (hist != 0).unsqueeze(-1)  # padding 掩码
        hist_vec = self.seq_proj(self.item_emb(hist))  # 历史序列投影
        logits = self.attn(hist_vec).squeeze(-1)  # 注意力分数
        logits = logits.masked_fill(~mask.squeeze(-1), -1e9)  # padding 位置分数置极小
        weights = torch.softmax(logits, dim=-1).unsqueeze(-1)  # 注意力权重
        seq_vec = (weights * hist_vec).sum(dim=1)  # 加权求和得到用户兴趣向量

        numeric = self.numeric_mlp(batch["numeric"])  # 数值特征编码
        combined = torch.cat([u, i, c, seq_vec, numeric], dim=-1)  # 拼接所有向量
        return self.head(combined).squeeze(-1)  # 输出 logit
