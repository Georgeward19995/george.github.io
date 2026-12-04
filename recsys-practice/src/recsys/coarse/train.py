"""LightGBM 粗排训练：训练二分类模型并保存模型和特征重要性。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
import os  # 获取进程号
import shutil  # 复制文件
import tempfile  # 临时目录
from pathlib import Path  # 文件路径
from typing import Any, Dict  # 类型注解

import lightgbm as lgb  # LightGBM
import pandas as pd  # 表格处理

from ..data.features import NUMERIC_FEATURES  # 数值特征列表
from ..utils.io import ensure_dir, read_parquet  # IO 工具


def feature_columns() -> list[str]:
    return NUMERIC_FEATURES + ["cat_idx"]  # 数值特征 + 类目索引


def train_coarse(cfg: Dict[str, Any], logger: logging.Logger | None = None) -> Path:
    """训练 LightGBM 粗排模型，返回模型文件路径。"""
    rank_cfg = cfg["rank"]["coarse"]  # 粗排配置
    processed = Path(cfg["paths"]["processed"])  # 预处理目录
    out_dir = ensure_dir(cfg["paths"]["rank"])  # 模型输出目录
    train_df = read_parquet(processed / "train_features.parquet")  # 训练特征
    valid_df = read_parquet(processed / "valid_features.parquet")  # 验证特征
    cols = feature_columns()  # 特征列

    def matrix(df: pd.DataFrame) -> pd.DataFrame:
        """把特征列统一转成数值，缺失值补 0。"""
        x = df[cols].copy()  # 复制特征列
        for col in cols:  # 遍历特征列
            x[col] = pd.to_numeric(x[col], errors="coerce").fillna(0)  # 转数值并补 0
        return x  # 返回特征矩阵

    dtrain = lgb.Dataset(  # 构造训练集
        matrix(train_df),  # 特征矩阵
        label=train_df["label"].astype(float),  # 标签
        categorical_feature=["cat_idx"],  # 类目作为类别特征
        free_raw_data=False,  # 保留原始数据
    )  # 训练集 Dataset
    dvalid = lgb.Dataset(  # 构造验证集
        matrix(valid_df),  # 特征矩阵
        label=valid_df["label"].astype(float),  # 标签
        categorical_feature=["cat_idx"],  # 类目作为类别特征
        reference=dtrain,  # 共享类别特征信息
        free_raw_data=False,  # 保留原始数据
    )  # 验证集 Dataset

    params = dict(rank_cfg["model_params"])  # 复制模型参数
    params["seed"] = int(cfg.get("seed", params.get("seed", 2026)))  # 设置随机种子

    model = lgb.train(  # 训练模型
        params,  # 参数
        dtrain,  # 训练集
        num_boost_round=int(rank_cfg.get("num_boost_round", 300)),  # 最大迭代轮数
        valid_sets=[dvalid],  # 验证集
        valid_names=["valid"],  # 验证集名称
        callbacks=[  # 回调
            lgb.early_stopping(int(rank_cfg.get("early_stopping_rounds", 20)), verbose=False),  # 早停
            lgb.log_evaluation(period=0),  # 关闭默认日志
        ],  # 回调列表
    )  # 训练好的模型

    model_path = out_dir / "coarse_lgb.txt"  # 最终模型路径
    tmp_path = Path(tempfile.gettempdir()) / f"coarse_lgb_{os.getpid()}.txt"  # 临时模型路径
    model.save_model(str(tmp_path))  # 先保存到临时文件
    shutil.copyfile(tmp_path, model_path)  # 再复制到目标路径
    tmp_path.unlink(missing_ok=True)  # 删除临时文件

    importance = pd.DataFrame(  # 特征重要性表
        {"feature": cols, "gain": model.feature_importance(importance_type="gain")}  # 特征与 gain
    ).sort_values("gain", ascending=False)  # 按 gain 降序
    importance.to_csv(out_dir / "coarse_feature_importance.csv", index=False)  # 保存重要性

    if logger:  # 有日志器
        logger.info(  # 记录最佳迭代和 AUC
            "[coarse] best_iteration=%d valid_auc=%.4f model=%s",  # 日志格式
            model.best_iteration,  # 最佳迭代轮数
            model.best_score["valid"]["auc"],  # 验证集 AUC
            model_path,  # 模型路径
        )  # 输出日志
    return model_path  # 返回模型路径
