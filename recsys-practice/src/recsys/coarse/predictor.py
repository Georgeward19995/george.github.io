"""LightGBM 粗排预测：给召回候选打分并按用户保留 TopN。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
import os  # 获取进程号
import shutil  # 复制文件
import tempfile  # 临时目录
from pathlib import Path  # 文件路径
from typing import Any, Dict  # 类型注解

import lightgbm as lgb  # LightGBM
import pandas as pd  # 表格处理

from ..data.features import build_candidate_features  # 候选特征构造
from ..data.schema import CANDIDATE_COLUMNS, CATEGORY_ID  # 字段常量
from .train import feature_columns  # 特征列函数


def score_candidates(
    candidates: pd.DataFrame,  # 召回候选集
    cfg: Dict[str, Any],  # 配置
    logger: logging.Logger | None = None,  # 日志器
) -> pd.DataFrame:
    """给融合后的召回候选打分，并保留每个用户的 TopN。"""
    model_path = Path(cfg["paths"]["rank"]) / "coarse_lgb.txt"  # 模型路径
    if not model_path.exists():  # 模型不存在
        raise FileNotFoundError(f"Coarse model not found: {model_path}")  # 报错

    tmp_path = Path(tempfile.gettempdir()) / f"coarse_load_{os.getpid()}.txt"  # 临时路径
    shutil.copyfile(model_path, tmp_path)  # 复制到临时文件，避免占用
    model = lgb.Booster(model_file=str(tmp_path))  # 加载模型
    tmp_path.unlink(missing_ok=True)  # 删除临时文件

    features = build_candidate_features(candidates, cfg)  # 构造候选特征
    cols = feature_columns()  # 特征列
    x = features[cols].apply(pd.to_numeric, errors="coerce").fillna(0)  # 转数值并补 0
    features["score"] = model.predict(x, num_iteration=model.best_iteration)  # 粗排打分

    features = features.sort_values(["user_id", "score"], ascending=[True, False])  # 按用户、分数排序
    features["rank_in_source"] = features.groupby("user_id").cumcount() + 1  # 用户内排名
    top_n = int(cfg["rank"]["coarse"].get("top_n", 120))  # 每用户保留数
    out = features[features["rank_in_source"] <= top_n].copy()  # 截断 TopN
    out["source"] = "coarse"  # 标记来源

    if logger:  # 有日志器
        logger.info("[coarse] input=%d output=%d", len(candidates), len(out))  # 记录输入输出量

    columns = CANDIDATE_COLUMNS + [CATEGORY_ID]  # 输出列
    if "sources" in out.columns:  # 有来源列
        columns.append("sources")  # 追加来源列
    return out[columns]  # 返回标准列
