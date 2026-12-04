"""特征工程：构造用户/商品/类目统计、ID 索引和历史行为序列。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
from pathlib import Path  # 文件路径
from typing import Any, Dict, List, Tuple  # 类型注解

import numpy as np  # 数组处理
import pandas as pd  # 表格处理

from ..utils.io import read_parquet, read_vocab, write_json, write_parquet  # IO 工具
from .schema import (  # 字段常量
    BEHAVIOR,  # 行为字段
    CATEGORY_ID,  # 类目字段
    DATE,  # 日期字段
    HIST_SEQ,  # 历史序列字段
    ITEM_ID,  # 商品字段
    STAT_DATE,  # 统计日期字段
    USER_ID,  # 用户字段
)


NUMERIC_FEATURES: List[str] = [  # 排序模型使用的数值特征
    "user_all_cnt",  # 用户行为总数
    "user_item_cnt",  # 用户不同商品数
    "user_pv_cnt",  # 用户浏览数
    "user_fav_cnt",  # 用户收藏数
    "user_cart_cnt",  # 用户加购数
    "user_buy_cnt",  # 用户购买数
    "user_buy_rate",  # 用户购买率
    "item_all_cnt",  # 商品行为总数
    "item_user_cnt",  # 商品不同用户数
    "item_pv_cnt",  # 商品浏览数
    "item_fav_cnt",  # 商品收藏数
    "item_cart_cnt",  # 商品加购数
    "item_buy_cnt",  # 商品购买数
    "item_buy_rate",  # 商品购买率
    "user_cat_cnt",  # 用户类目行为数
    "user_cat_ratio",  # 用户类目偏好比例
]


def _aggregate(history: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """从历史行为中聚合用户、商品和用户-类目统计。"""
    tmp = history.copy()  # 复制历史数据

    for behavior in ("pv", "fav", "cart", "buy"):  # 遍历四种行为
        tmp[f"_{behavior}"] = (tmp[BEHAVIOR] == behavior).astype(np.int8)  # 生成 0/1 标记列

    user_stats = tmp.groupby(USER_ID).agg(  # 用户维度聚合
        user_all_cnt=(ITEM_ID, "size"),  # 行为总数
        user_item_cnt=(ITEM_ID, "nunique"),  # 不同商品数
        user_pv_cnt=("_pv", "sum"),  # 浏览数
        user_fav_cnt=("_fav", "sum"),  # 收藏数
        user_cart_cnt=("_cart", "sum"),  # 加购数
        user_buy_cnt=("_buy", "sum"),  # 购买数
    )  # 用户统计表
    user_stats["user_buy_rate"] = user_stats["user_buy_cnt"] / (  # 用户购买率
        user_stats["user_pv_cnt"] + 1.0  # 分母加 1，避免除 0
    )  # 购买率列

    item_stats = tmp.groupby(ITEM_ID).agg(  # 商品维度聚合
        item_all_cnt=(USER_ID, "size"),  # 行为总数
        item_user_cnt=(USER_ID, "nunique"),  # 不同用户数
        item_pv_cnt=("_pv", "sum"),  # 浏览数
        item_fav_cnt=("_fav", "sum"),  # 收藏数
        item_cart_cnt=("_cart", "sum"),  # 加购数
        item_buy_cnt=("_buy", "sum"),  # 购买数
    )  # 商品统计表
    item_cat = tmp.groupby(ITEM_ID)[CATEGORY_ID].agg(lambda s: int(s.iloc[0]))  # 商品类目
    item_stats = item_stats.join(item_cat.rename(CATEGORY_ID))  # 拼接类目列
    item_stats["item_buy_rate"] = item_stats["item_buy_cnt"] / (  # 商品购买率
        item_stats["item_pv_cnt"] + 1.0  # 分母加 1
    )  # 购买率列

    user_cat = (  # 用户-类目统计
        tmp.groupby([USER_ID, CATEGORY_ID]).size().rename("user_cat_cnt").reset_index()  # 计数并重置索引
    )  # 用户类目表
    return user_stats, item_stats, user_cat  # 返回三张统计表


def attach_features(samples: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """把严格早于目标日期的统计特征拼接到样本上。"""
    base = samples.copy()  # 复制样本
    user_stats, item_stats, user_cat = _aggregate(history)  # 计算统计特征
    base = base.merge(user_stats, left_on=USER_ID, right_index=True, how="left")  # 拼接用户统计
    base = base.merge(item_stats, left_on=ITEM_ID, right_index=True, how="left")  # 拼接商品统计
    base = base.merge(user_cat, on=[USER_ID, CATEGORY_ID], how="left")  # 拼接用户类目统计
    base["user_cat_ratio"] = base["user_cat_cnt"] / (base["user_all_cnt"] + 1.0)  # 类目偏好比例
    for col in NUMERIC_FEATURES:  # 遍历数值特征
        if col not in base.columns:  # 缺列则补 0
            base[col] = 0.0  # 补 0
        base[col] = base[col].fillna(0).astype("float32")  # 缺失补 0 并转 float32
    base[CATEGORY_ID] = base[CATEGORY_ID].fillna(0).astype("int64")  # 类目缺失补 0
    return base  # 返回带特征样本


def build_static_features(
    clean_df: pd.DataFrame,  # 清洗后数据
    cutoff_date: str,  # 截止日期
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """构造截止日期之前的静态用户/商品/类目特征。"""
    history = clean_df[clean_df[DATE] < cutoff_date]  # 只取截止日期之前的数据
    return _aggregate(history)  # 复用聚合函数


def build_vocab(clean_df: pd.DataFrame, cfg: Dict[str, Any] | None = None) -> Dict[str, Dict[int, int]]:
    """为用户、商品、类目建立原始 ID 到连续索引的映射。"""
    cfg = cfg or {}  # 空配置按空字典处理
    vocab: Dict[str, Dict[int, int]] = {}  # 词表字典
    for col, key in (  # 遍历三类 ID
        (USER_ID, "user"),  # 用户
        (ITEM_ID, "item"),  # 商品
        (CATEGORY_ID, "category"),  # 类目
    ):  # 字段与词表名
        ids = sorted(int(x) for x in clean_df[col].unique())  # 取唯一 ID 并排序
        vocab[key] = {raw: idx + 1 for idx, raw in enumerate(ids)}  # 从 1 开始编号，0 留给 padding
    return vocab  # 返回词表


def add_indices(df: pd.DataFrame, vocab: Dict[str, Dict[int, int]]) -> pd.DataFrame:
    """把原始 ID 映射成模型输入用的索引列。"""
    out = df.copy()  # 复制输入
    out["user_idx"] = out[USER_ID].map(vocab["user"]).fillna(0).astype("int64")  # 用户索引
    out["item_idx"] = out[ITEM_ID].map(vocab["item"]).fillna(0).astype("int64")  # 商品索引
    out["cat_idx"] = out[CATEGORY_ID].map(vocab["category"]).fillna(0).astype("int64")  # 类目索引
    return out  # 返回带索引的表


def build_sequences(
    clean_df: pd.DataFrame,  # 清洗后数据
    key_df: pd.DataFrame,  # 需要生成序列的样本
    vocab: Dict[str, Dict[int, int]],  # 词表
    seq_len: int = 50,  # 序列长度
) -> List[List[int]]:
    """为每个 (user, stat_date) 构造该日期之前最近 seq_len 个商品序列。"""
    hist = clean_df[[USER_ID, DATE, ITEM_ID]].copy()  # 只保留需要的列
    hist = hist.sort_values([USER_ID, DATE], kind="mergesort")  # 按用户和日期排序
    user_dates = hist.groupby(USER_ID)[DATE].apply(list).to_dict()  # 用户日期列表
    user_items = (  # 用户商品索引序列
        hist.groupby(USER_ID)[ITEM_ID]  # 按用户分组
        .apply(lambda s: [int(vocab["item"].get(int(i), 0)) for i in s])  # 原始 ID 映射为索引
        .to_dict()  # 转成字典
    )  # 用户历史商品映射

    keys = key_df[[USER_ID, STAT_DATE]].drop_duplicates()  # 去重后的用户-日期键
    seq_map: Dict[Tuple[int, str], List[int]] = {}  # 序列映射
    for (user, date), _ in keys.groupby([USER_ID, STAT_DATE]):  # 遍历每个用户-日期
        dates = user_dates.get(user, [])  # 该用户历史日期
        items = user_items.get(user, [])  # 该用户历史商品
        positions = [j for j, d in enumerate(dates) if d < date][-seq_len:]  # 只取日期之前的位置
        seq = [items[j] for j in positions]  # 取对应商品索引
        seq = seq[-seq_len:]  # 再截一次保证长度
        seq.extend([0] * (seq_len - len(seq)))  # 不足部分补 0
        seq_map[(int(user), str(date))] = seq  # 存入映射

    return [  # 按 key_df 的顺序返回序列
        seq_map.get((int(u), str(d)), [0] * seq_len)  # 找不到则全 0
        for u, d in zip(key_df[USER_ID], key_df[STAT_DATE])  # 遍历 key_df
    ]  # 返回序列列表


def prepare_features(
    cfg: Dict[str, Any],  # 配置
    logger: logging.Logger | None = None,  # 日志器
) -> Dict[str, pd.DataFrame]:
    """为 train/valid/test 构造特征，并保存静态特征供召回候选使用。"""
    processed_dir = Path(cfg["paths"]["processed"])  # 预处理目录
    clean_df = read_parquet(processed_dir / "clean.parquet")  # 读取清洗数据
    vocab = build_vocab(clean_df, cfg)  # 构建词表
    write_json(vocab, processed_dir / "vocab.json")  # 保存词表
    seq_len = int(cfg["data"].get("history_seq_len", 50))  # 历史序列长度

    result: Dict[str, pd.DataFrame] = {}  # 保存各切分特征
    for split in ("train", "valid", "test"):  # 遍历三个切分
        samples = read_parquet(processed_dir / f"{split}_samples.parquet")  # 读取样本
        if samples.empty:  # 空样本
            result[split] = samples  # 直接保存
            write_parquet(samples, processed_dir / f"{split}_features.parquet")  # 落盘空特征
            continue  # 跳过

        pieces: List[pd.DataFrame] = []  # 保存每个日期的特征
        for date in sorted(samples[STAT_DATE].unique()):  # 遍历统计日期
            part = samples[samples[STAT_DATE] == date]  # 当天样本
            history = clean_df[clean_df[DATE] < date]  # 当天之前的历史
            pieces.append(attach_features(part, history))  # 拼接特征

        feat = pd.concat(pieces, ignore_index=True)  # 合并所有日期
        feat = add_indices(feat, vocab)  # 添加 ID 索引
        feat[HIST_SEQ] = build_sequences(clean_df, feat, vocab, seq_len)  # 添加历史序列
        result[split] = feat  # 保存结果
        write_parquet(feat, processed_dir / f"{split}_features.parquet")  # 落盘
        if logger:  # 有日志器
            logger.info("[features] %s rows=%d cols=%d", split, len(feat), feat.shape[1])  # 记录行列数

    cutoff = str(cfg["data"]["valid_date"])  # 静态特征截止日期
    user_stats, item_stats, user_cat = build_static_features(clean_df, cutoff)  # 构造静态特征
    write_parquet(user_stats.reset_index(), processed_dir / "user_features.parquet")  # 保存用户特征
    write_parquet(item_stats.reset_index(), processed_dir / "item_features.parquet")  # 保存商品特征
    write_parquet(user_cat, processed_dir / "user_cat_features.parquet")  # 保存用户类目特征
    return result  # 返回特征结果


def build_candidate_features(
    candidates: pd.DataFrame,  # 召回候选集
    cfg: Dict[str, Any],  # 配置
) -> pd.DataFrame:
    """给召回候选集拼接静态统计特征，用于粗排/精排打分。"""
    processed_dir = Path(cfg["paths"]["processed"])  # 预处理目录
    user_stats = read_parquet(processed_dir / "user_features.parquet")  # 用户特征
    item_stats = read_parquet(processed_dir / "item_features.parquet")  # 商品特征
    user_cat = read_parquet(processed_dir / "user_cat_features.parquet")  # 用户类目特征
    clean_df = read_parquet(processed_dir / "clean.parquet")  # 清洗数据
    vocab = read_vocab(processed_dir / "vocab.json")  # 词表

    df = candidates.copy()  # 复制候选集
    if CATEGORY_ID in df.columns:  # 已有类目列
        df = df.drop(columns=[CATEGORY_ID])  # 先删除，避免合并冲突
    df[STAT_DATE] = str(cfg["data"]["test_date"])  # 设置统计日期为测试日
    df = df.merge(user_stats, on=USER_ID, how="left")  # 拼接用户特征
    df = df.merge(item_stats, on=ITEM_ID, how="left")  # 拼接商品特征
    df = df.merge(user_cat, on=[USER_ID, CATEGORY_ID], how="left")  # 拼接用户类目特征
    df["user_cat_ratio"] = df["user_cat_cnt"] / (df["user_all_cnt"] + 1.0)  # 类目偏好比例

    for col in NUMERIC_FEATURES:  # 遍历数值特征
        if col not in df.columns:  # 缺列补 0
            df[col] = 0.0  # 补 0
        df[col] = df[col].fillna(0).astype("float32")  # 缺失补 0 并转 float32
    df[CATEGORY_ID] = df[CATEGORY_ID].fillna(0).astype("int64")  # 类目缺失补 0
    df = add_indices(df, vocab)  # 添加 ID 索引
    df[HIST_SEQ] = build_sequences(  # 添加历史序列
        clean_df,  # 清洗数据
        df,  # 候选样本
        vocab,  # 词表
        int(cfg["data"].get("history_seq_len", 50)),  # 序列长度
    )  # 历史序列列
    return df  # 返回带特征候选集
