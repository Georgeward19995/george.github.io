"""数据清洗与样本构造：分块读取日志、按时间切分、基于购买行为构造正负样本。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
from pathlib import Path  # 文件路径
from typing import Any, Dict, Iterable, List  # 类型注解

import numpy as np  # 数组处理
import pandas as pd  # 表格处理

from ..utils.io import ensure_dir, exists, write_json, write_parquet  # IO 工具
from .sampler import negative_sample  # 负采样函数
from .schema import (  # 字段常量
    BEHAVIOR,  # 行为字段
    BEHAVIORS,  # 行为类型集合
    CATEGORY_ID,  # 类目字段
    DATE,  # 日期字段
    ITEM_ID,  # 商品字段
    LABEL,  # 标签字段
    POSITIVE_BEHAVIOR,  # 正样本行为
    RAW_COLUMNS,  # 原始列顺序
    STAT_DATE,  # 统计日期字段
    TIMESTAMP,  # 时间戳字段
    USER_ID,  # 用户字段
)


def clean_chunk(df: pd.DataFrame, cfg: Dict[str, Any] | None = None) -> pd.DataFrame:
    """清洗一个原始数据块；支持无表头原始列或已命名列两种输入。"""
    cfg = cfg or {}  # 空配置按空字典处理
    data_cfg = cfg.get("data", {})  # 取出数据配置
    weights = data_cfg.get("behavior_weights", {})  # 行为权重

    if not set(RAW_COLUMNS).issubset(df.columns):  # 没有标准列名
        if df.shape[1] == len(RAW_COLUMNS):  # 列数正好匹配原始列数
            df = df.copy()  # 复制一份，避免修改原表
            df.columns = RAW_COLUMNS  # 按顺序赋予列名
        else:  # 列数不匹配
            raise ValueError(f"Unexpected raw columns: {list(df.columns)}")  # 报列错误

    out = df[RAW_COLUMNS].copy()  # 只保留原始列

    for col in (USER_ID, ITEM_ID, CATEGORY_ID, TIMESTAMP):  # 数值字段
        out[col] = pd.to_numeric(out[col], errors="coerce")  # 强制转数字，失败变 NaN
    out[BEHAVIOR] = out[BEHAVIOR].astype(str).str.strip().str.lower()  # 行为统一小写去空格

    out = out.dropna(subset=[USER_ID, ITEM_ID, CATEGORY_ID, TIMESTAMP])  # 去掉关键字段缺失的行
    out = out[out[BEHAVIOR].isin(weights.keys() | set(BEHAVIORS))]  # 只保留合法行为
    out = out[(out[USER_ID] > 0) & (out[ITEM_ID] > 0) & (out[CATEGORY_ID] > 0)]  # ID 必须为正
    out = out[(out[TIMESTAMP] > 0) & (out[TIMESTAMP] < 2000000000)]  # 时间戳必须在合理范围

    dt = pd.to_datetime(out[TIMESTAMP], unit="s", errors="coerce")  # 秒级时间戳转日期
    out = out.assign(_dt=dt).dropna(subset=["_dt"])  # 添加临时日期列并去掉转换失败行
    start = pd.to_datetime(data_cfg.get("train_start_date", "2017-11-25"))  # 起始日期
    end = pd.to_datetime(data_cfg.get("test_date", "2017-12-03")) + pd.Timedelta(days=1)  # 结束日期后一天
    out = out[(out["_dt"] >= start) & (out["_dt"] < end)]  # 限制在日期范围内
    out[DATE] = out["_dt"].dt.strftime("%Y-%m-%d")  # 生成日期字符串
    out = out.drop(columns=["_dt"])  # 删除临时列

    out = out.drop_duplicates(subset=[USER_ID, ITEM_ID, BEHAVIOR, TIMESTAMP])  # 去重
    return out.reset_index(drop=True)  # 重置索引后返回


def read_raw_csv(
    path: str | Path,  # 原始文件路径
    cfg: Dict[str, Any] | None = None,  # 配置
    chunksize: int = 200000,  # 分块大小
    logger: logging.Logger | None = None,  # 日志器
) -> pd.DataFrame:
    """分块读取原始 CSV，逐块清洗后合并，避免一次性加载大文件。"""
    chunks: List[pd.DataFrame] = []  # 保存清洗后的数据块
    for chunk in pd.read_csv(path, header=None, names=RAW_COLUMNS, chunksize=chunksize):  # 按块读取
        chunks.append(clean_chunk(chunk, cfg))  # 清洗当前块
    if not chunks:  # 没有任何有效块
        return pd.DataFrame(columns=RAW_COLUMNS + [DATE])  # 返回空表
    df = pd.concat(chunks, ignore_index=True)  # 合并所有块
    if logger:  # 有日志器
        logger.info("Cleaned raw rows: %s", len(df))  # 记录清洗后行数
    return df  # 返回完整清洗数据


def resolve_raw_path(cfg: Dict[str, Any]) -> Path:
    """按优先级查找原始数据文件：先原始数据，再 demo 数据。"""
    raw_dir = Path(cfg["paths"]["data_raw"])  # 原始数据目录
    data_cfg = cfg.get("data", {})  # 数据配置
    raw_file = raw_dir / data_cfg.get("raw_filename", "UserBehavior.csv")  # 原始数据路径
    demo_file = raw_dir / data_cfg.get("demo_filename", "demo_UserBehavior.csv")  # demo 数据路径
    if raw_file.exists():  # 优先原始数据
        return raw_file  # 返回原始文件
    if demo_file.exists():  # 其次 demo 数据
        return demo_file  # 返回 demo 文件
    raise FileNotFoundError(  # 都没有则报错
        f"No data found. Place UserBehavior.csv in {raw_dir} or run scripts/make_demo_data.py"  # 提示如何准备数据
    )  # 抛出异常


def split_dates(cfg: Dict[str, Any]) -> Dict[str, List[str]]:
    """根据配置生成 train/valid/test 三个时间段的日期列表。"""
    data_cfg = cfg["data"]  # 数据配置
    train_dates = pd.date_range(  # 训练日期范围
        data_cfg["train_start_date"], data_cfg["train_end_date"], freq="D"  # 起止日期，按天
    ).strftime("%Y-%m-%d").tolist()  # 转成日期字符串列表
    return {
        "train": train_dates,  # 训练日期列表
        "valid": [str(data_cfg["valid_date"])],  # 验证日期
        "test": [str(data_cfg["test_date"])],  # 测试日期
    }  # 返回切分结果


def _build_split_samples(
    clean_df: pd.DataFrame,  # 清洗后数据
    dates: Iterable[str],  # 目标日期集合
    cfg: Dict[str, Any],  # 配置
    seed: int,  # 随机种子
) -> pd.DataFrame:
    """为给定日期集合构造 (user, item, label) 样本。"""
    data_cfg = cfg["data"]  # 数据配置
    ratio = int(data_cfg.get("negative_ratio", 4))  # 正负样本比例
    strategy = data_cfg.get("negative_strategy", "popular")  # 负采样策略
    min_user = int(data_cfg.get("min_user_behaviors", 3))  # 用户最少行为数
    min_item = int(data_cfg.get("min_item_behaviors", 2))  # 商品最少行为数

    pieces: List[pd.DataFrame] = []  # 保存每个日期的样本
    for date in dates:  # 遍历目标日期
        history = clean_df[clean_df[DATE] < date]  # 只使用日期之前的历史
        if history.empty:  # 没有历史
            continue  # 跳过该日期

        user_counts = history.groupby(USER_ID).size()  # 用户行为次数
        item_counts = history.groupby(ITEM_ID).size()  # 商品行为次数
        valid_users = set(user_counts[user_counts >= min_user].index)  # 有效用户
        valid_items = set(item_counts[item_counts >= min_item].index)  # 有效商品

        targets = history.iloc[0:0]  # 空 DataFrame，占位用
        target_day = clean_df[  # 当天行为
            (clean_df[DATE] == date) & (clean_df[BEHAVIOR] == POSITIVE_BEHAVIOR)  # 日期等于目标且行为为购买
        ]  # 当天正样本行为
        targets = target_day[[USER_ID, ITEM_ID]].drop_duplicates()  # 提取用户-商品对并去重
        targets = targets[  # 过滤有效用户和商品
            targets[USER_ID].isin(valid_users) & targets[ITEM_ID].isin(valid_items)  # 用户和商品都有效
        ]  # 有效正样本
        if targets.empty:  # 没有正样本
            continue  # 跳过该日期

        item_pool = np.array(sorted(valid_items))  # 候选商品池
        item_pop = item_counts.reindex(item_pool).fillna(1.0)  # 商品热度
        user_history_items = history.groupby(USER_ID)[ITEM_ID].apply(set).to_dict()  # 用户历史商品集合
        negs = negative_sample(  # 采样负样本
            users=targets[USER_ID].to_numpy(),  # 正样本用户
            positive_items=targets[ITEM_ID].to_numpy(),  # 正样本商品
            item_pool=item_pool,  # 商品池
            ratio=ratio,  # 负正比例
            strategy=strategy,  # 采样策略
            seed=seed,  # 随机种子
            item_pop=item_pop,  # 商品热度
            user_history_items=user_history_items,  # 用户历史商品
        )  # 负样本 DataFrame

        pos = targets.copy()  # 复制正样本
        pos[LABEL] = 1  # 正样本标签为 1
        frame = pd.concat([pos, negs], ignore_index=True)  # 合并正负样本
        frame[STAT_DATE] = date  # 写入统计日期
        frame[DATE] = date  # 写入日期
        pieces.append(frame[[USER_ID, ITEM_ID, LABEL, STAT_DATE, DATE]])  # 保留标准列

    if not pieces:  # 没有任何样本
        return pd.DataFrame(columns=[USER_ID, ITEM_ID, LABEL, STAT_DATE, DATE])  # 返回空表
    return pd.concat(pieces, ignore_index=True).drop_duplicates(  # 合并所有日期并去重
        subset=[USER_ID, ITEM_ID, STAT_DATE]  # 同一用户商品日期只保留一条
    )  # 返回样本表


def prepare_datasets(
    cfg: Dict[str, Any],  # 配置
    logger: logging.Logger | None = None,  # 日志器
    raw_path: str | Path | None = None,  # 可选原始数据路径
) -> Dict[str, pd.DataFrame]:
    """清洗原始数据、按时间切分，并构造购买标签样本。"""
    raw = Path(raw_path) if raw_path else resolve_raw_path(cfg)  # 确定原始数据路径
    out_dir = Path(cfg["paths"]["processed"])  # 预处理输出目录
    ensure_dir(out_dir)  # 确保目录存在
    chunksize = int(cfg.get("runtime", {}).get("chunksize", 200000))  # 分块大小

    clean_df = read_raw_csv(raw, cfg, chunksize=chunksize, logger=logger)  # 读取并清洗
    if clean_df.empty:  # 清洗后为空
        raise ValueError(f"No valid rows after cleaning: {raw}")  # 报错
    write_parquet(clean_df, out_dir / "clean.parquet")  # 保存清洗数据

    dates = split_dates(cfg)  # 获取日期切分
    result: Dict[str, pd.DataFrame] = {}  # 保存各切分结果
    for split, split_dates_list in dates.items():  # 遍历 train/valid/test
        samples = _build_split_samples(  # 构造样本
            clean_df, split_dates_list, cfg, seed=int(cfg.get("seed", 2026))  # 传入日期、配置和种子
        )  # 样本表
        result[split] = samples  # 保存到结果字典
        write_parquet(samples, out_dir / f"{split}_samples.parquet")  # 落盘
        if logger:  # 有日志器
            positive_rate = float(samples[LABEL].mean()) if len(samples) else 0.0  # 正样本比例
            logger.info(  # 记录统计信息
                "[data] %s samples=%d positive_rate=%.4f dates=%s",  # 日志格式
                split,  # 数据集名称
                len(samples),  # 样本数
                positive_rate,  # 正样本比例
                len(split_dates_list),  # 日期数
            )  # 输出日志

    write_json({k: v for k, v in dates.items()}, out_dir / "date_splits.json")  # 保存日期切分
    return result  # 返回所有切分样本
