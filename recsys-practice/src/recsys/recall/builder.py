"""召回流水线：按开关初始化各分支、生成候选并融合。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
from pathlib import Path  # 文件路径
from typing import Any, Dict  # 类型注解

import pandas as pd  # 表格处理

from ..data.schema import DATE  # 日期字段
from ..utils.io import ensure_dir, read_parquet, read_vocab, write_parquet  # IO 工具
from .cf import ItemCFRecall  # ItemCF 召回
from .fuse import fuse_candidates  # 候选融合
from .hot import HotRecall  # 热门召回
from .vector import VectorRecall  # 向量召回


class RecallPipeline:
    """训练并编排所有召回分支，然后融合它们的候选集。"""

    def __init__(self, cfg: Dict[str, Any], logger: logging.Logger | None = None) -> None:
        self.cfg = cfg  # 保存配置
        self.logger = logger  # 保存日志器
        self.processed_dir = Path(cfg["paths"]["processed"])  # 预处理目录
        self.out_dir = ensure_dir(cfg["paths"]["recall"])  # 召回输出目录
        self.vocab = read_vocab(self.processed_dir / "vocab.json")  # 读取词表
        self.clean_df = read_parquet(self.processed_dir / "clean.parquet")  # 读取清洗数据
        self.train_features = read_parquet(self.processed_dir / "train_features.parquet")  # 读取训练特征
        self.behavior_weights: Dict[str, float] = dict(cfg["data"]["behavior_weights"])  # 行为权重
        self.strategies: Dict[str, Any] = {}  # 保存各召回分支

    def fit(self) -> None:
        """按配置开关初始化并训练各个召回分支。"""
        enabled = self.cfg["recall"].get("enabled", {})  # 分支开关
        cutoff = str(self.cfg["data"]["valid_date"])  # 验证日期作为训练截止
        train_behavior = self.clean_df[self.clean_df[DATE] < cutoff].copy()  # 只用截止前行为

        if enabled.get("itemcf", True):  # ItemCF 分支
            itemcf_cfg = dict(self.cfg["recall"]["itemcf"])  # 复制配置
            itemcf_cfg["behavior_weights"] = self.behavior_weights  # 注入行为权重
            strategy = ItemCFRecall(itemcf_cfg, self.logger)  # 创建策略
            strategy.fit(train_behavior)  # 训练
            self.strategies[strategy.name] = strategy  # 保存策略

        if enabled.get("hot", True):  # 热门分支
            hot_cfg = dict(self.cfg["recall"]["hot"])  # 复制配置
            hot_cfg["behavior_weights"] = self.behavior_weights  # 注入行为权重
            strategy = HotRecall(hot_cfg, self.logger)  # 创建策略
            strategy.fit(train_behavior)  # 训练
            self.strategies[strategy.name] = strategy  # 保存策略

        if enabled.get("vector", True):  # 向量分支
            strategy = VectorRecall(  # 创建策略
                self.cfg["recall"]["vector"],  # 向量配置
                self.vocab,  # 词表
                self.out_dir,  # 输出目录
                self.logger,  # 日志器
            )  # VectorRecall 实例
            strategy.fit(self.train_features)  # 用训练特征训练
            self.strategies[strategy.name] = strategy  # 保存策略

    def build(self, request_df: pd.DataFrame, tag: str = "test") -> pd.DataFrame:
        """为每个请求生成各分支候选，融合后返回最终候选集。"""
        candidates: Dict[str, pd.DataFrame] = {}  # 保存各分支候选
        topk_cfg = self.cfg["recall"]  # 召回配置
        topk_map = {  # 各分支 top_k
            "itemcf": topk_cfg["itemcf"].get("top_k", 300),  # ItemCF top_k
            "hot": topk_cfg["hot"].get("top_k", 200),  # 热门 top_k
            "vector": topk_cfg["vector"].get("top_k", 300),  # 向量 top_k
        }  # top_k 映射

        for name, strategy in self.strategies.items():  # 遍历各分支
            frame = strategy.recall(request_df, int(topk_map.get(name, 300)))  # 生成候选
            candidates[name] = frame  # 保存候选
            write_parquet(frame, self.out_dir / f"{tag}_candidates_{name}.parquet")  # 落盘
            if self.logger:  # 有日志器
                self.logger.info(  # 记录分支候选数
                    "[recall:%s] candidates=%d users=%d",  # 日志格式
                    name,  # 分支名
                    len(frame),  # 候选数
                    frame["user_id"].nunique() if len(frame) else 0,  # 用户数
                )  # 输出日志

        fusion_cfg = self.cfg["recall"]["fusion"]  # 融合配置
        fused = fuse_candidates(  # 融合候选
            candidates,  # 各分支候选
            method=str(fusion_cfg.get("method", "rrf")),  # 融合方法
            weights=dict(fusion_cfg.get("weights", {})),  # 分支权重
            rrf_k=int(fusion_cfg.get("rrf_k", 60)),  # RRF 常数
            final_top_k=int(fusion_cfg.get("final_top_k", 500)),  # 每用户保留数
        )  # 融合候选表

        write_parquet(fused, self.out_dir / f"{tag}_candidates_fused.parquet")  # 落盘融合结果
        if self.logger:  # 有日志器
            self.logger.info(  # 记录融合结果
                "[recall:fusion] method=%s candidates=%d users=%d",  # 日志格式
                fusion_cfg.get("method", "rrf"),  # 融合方法
                len(fused),  # 候选数
                fused["user_id"].nunique() if len(fused) else 0,  # 用户数
            )  # 输出日志
        return fused  # 返回融合候选
