"""PyTorch 数据集封装：把排序特征表转换成 Tensor 供精排模型使用。"""

from __future__ import annotations  # 延迟解析类型注解

from typing import Dict, List  # 类型注解

import numpy as np  # 数组处理
import pandas as pd  # 表格处理
import torch  # PyTorch 张量和模型
from torch.utils.data import Dataset  # Dataset 基类

from .schema import HIST_SEQ, LABEL  # 历史序列和标签字段


class RankingDataset(Dataset):
    """把排序特征表转换成 PyTorch 可迭代的数据集。"""

    def __init__(
        self,
        df: pd.DataFrame,  # 特征表
        feature_cols: List[str],  # 数值特征列名
        seq_len: int = 50,  # 历史序列长度
    ) -> None:
        n = len(df)  # 样本数量

        self.user_idx = self._col(df, "user_idx", n)  # 用户索引 Tensor
        self.item_idx = self._col(df, "item_idx", n)  # 商品索引 Tensor
        self.cat_idx = self._col(df, "cat_idx", n)  # 类目索引 Tensor

        numeric = (  # 数值特征矩阵
            np.array(df[feature_cols].fillna(0.0).to_numpy(dtype=np.float32), copy=True)  # 非空时转成 float32
            if n  # 有样本
            else np.zeros((0, len(feature_cols)), dtype=np.float32)  # 空表时构造空数组
        )  # 数值特征 ndarray
        self.numeric = torch.from_numpy(numeric)  # 转成 Tensor

        if HIST_SEQ in df.columns and n:  # 存在历史序列列且有样本
            seq = np.array(df[HIST_SEQ].tolist(), dtype=np.int64, copy=True)  # 用真实序列
        else:  # 没有历史序列
            seq = np.zeros((n, seq_len), dtype=np.int64)  # 全 0 填充
        self.seq = torch.from_numpy(seq)  # 历史序列 Tensor

        labels = np.array(  # 标签数组
            df[LABEL].to_numpy(dtype=np.float32) if LABEL in df.columns else np.zeros(n, dtype=np.float32),  # 有标签列则取真实值，否则全 0
            copy=True,  # 复制一份，避免视图问题
        )  # 标签 ndarray
        self.label = torch.from_numpy(labels)  # 标签 Tensor

    @staticmethod
    def _col(df: pd.DataFrame, name: str, n: int) -> torch.Tensor:
        """把某一列转成 int64 Tensor；列不存在或表为空时返回全 0。"""
        if name in df.columns and n:  # 列存在且有样本
            values = np.array(df[name].fillna(0).to_numpy(dtype=np.int64), copy=True)  # 缺失补 0 并转 int64
        else:  # 列不存在或空表
            values = np.zeros(n, dtype=np.int64)  # 全 0 数组
        return torch.from_numpy(values)  # 返回 Tensor

    def __len__(self) -> int:
        return len(self.user_idx)  # 样本数等于用户索引长度

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """返回单条样本，字段名与 batch 中的 key 一致。"""
        return {
            "user_idx": self.user_idx[index],  # 用户索引
            "item_idx": self.item_idx[index],  # 商品索引
            "cat_idx": self.cat_idx[index],  # 类目索引
            "numeric": self.numeric[index],  # 数值特征
            "hist_seq": self.seq[index],  # 历史行为序列
            "label": self.label[index],  # 标签
        }  # 单条样本字典


def collate_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """DataLoader 的 collate 函数：把多条样本按字段 stack 成 batch Tensor。"""
    return {key: torch.stack([item[key] for item in batch]) for key in batch[0]}  # 每个字段堆叠成 batch
