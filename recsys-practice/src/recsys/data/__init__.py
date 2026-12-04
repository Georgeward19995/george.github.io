"""数据处理子包：数据加载、清洗、采样和特征工程。"""

from .preprocess import prepare_datasets, read_raw_csv, clean_chunk, split_dates  # 预处理相关接口
from .sampler import negative_sample  # 负采样接口
from .features import (  # 特征工程接口
    NUMERIC_FEATURES,  # 数值特征列表
    prepare_features,  # 特征构造主函数
    build_static_features,  # 静态特征构造
    build_vocab,  # ID 词表构造
    attach_features,  # 拼接统计特征
    build_sequences,  # 构造历史序列
    build_candidate_features,  # 构造候选集特征
)

__all__ = [  # 对外暴露的公共接口
    "prepare_datasets",  # 数据集准备
    "read_raw_csv",  # 原始 CSV 读取
    "clean_chunk",  # 单块清洗
    "split_dates",  # 日期切分
    "negative_sample",  # 负样本采样
    "NUMERIC_FEATURES",  # 数值特征列表
    "prepare_features",  # 特征构造
    "build_static_features",  # 静态特征
    "build_vocab",  # 词表
    "attach_features",  # 特征拼接
    "build_sequences",  # 历史序列
    "build_candidate_features",  # 候选特征
]
