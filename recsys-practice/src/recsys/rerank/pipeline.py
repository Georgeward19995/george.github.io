"""重排流水线：规则过滤 → MMR 多样性 → 类目打散 → 探索流量。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
from pathlib import Path  # 文件路径
from typing import Any, Dict  # 类型注解

import pandas as pd  # 表格处理

from ..data.schema import BEHAVIOR, CATEGORY_ID, DATE, ITEM_ID, POSITIVE_BEHAVIOR, USER_ID  # 字段常量
from ..utils.io import ensure_dir, read_parquet, write_parquet  # IO 工具
from .diversity import mmr_rerank  # MMR 多样性
from .rules import add_exploration, apply_rules  # 规则与探索
from .scatter import scatter_by_category  # 类目打散


class ReRankPipeline:
    """应用业务规则、MMR 多样性、类目打散和探索流量。"""

    def __init__(self, cfg: Dict[str, Any], logger: logging.Logger | None = None) -> None:
        self.cfg = cfg  # 保存配置
        self.logger = logger  # 保存日志器
        self.rerank_cfg = cfg["rerank"]  # 重排配置
        self.out_dir = ensure_dir(cfg["paths"]["rerank"])  # 输出目录

        clean = Path(cfg["paths"]["processed"]) / "clean.parquet"  # 清洗数据路径
        self.clean_df = read_parquet(clean) if clean.exists() else pd.DataFrame()  # 读取或置空

    def _bought_items(self) -> Dict[int, set]:
        """提取测试日期之前用户已购买过的商品集合。"""
        if self.clean_df.empty:  # 没有清洗数据
            return {}  # 返回空字典
        cutoff = str(self.cfg["data"]["test_date"])  # 测试日期作为截止
        bought = self.clean_df[  # 已购买行为
            (self.clean_df[DATE] < cutoff) & (self.clean_df[BEHAVIOR] == POSITIVE_BEHAVIOR)  # 截止前且购买
        ]  # 筛选结果
        return bought.groupby(USER_ID)[ITEM_ID].apply(set).to_dict()  # 用户到已购商品集合

    def rerank(self, scored_df: pd.DataFrame) -> pd.DataFrame:
        """对精排结果执行完整重排流程，返回最终推荐列表。"""
        top_n = int(self.rerank_cfg.get("final_top_n", 10))  # 最终保留数

        if not self.rerank_cfg.get("enabled", True):  # 重排关闭
            out = scored_df.sort_values(["user_id", "score"], ascending=[True, False]).copy()  # 按分数排序
            out["final_rank"] = out.groupby(USER_ID).cumcount() + 1  # 用户内排名
            return out[out["final_rank"] <= top_n]  # 返回 TopN

        cfg = self.rerank_cfg  # 重排配置
        kept = apply_rules(  # 规则过滤
            scored_df,  # 打分候选
            bought_items=self._bought_items() if cfg.get("bought_filter", True) else None,  # 已购过滤
            blacklist=set(cfg.get("blacklist_item_ids", [])),  # 黑名单
            min_score=float(cfg.get("min_score", 0.0)),  # 最低分
        )  # 过滤后候选

        diversity_cfg = cfg.get("diversity", {})  # 多样性配置
        if diversity_cfg.get("enabled", True):  # 启用 MMR
            selected = mmr_rerank(  # MMR 多样性选择
                kept,  # 候选集
                lam=float(diversity_cfg.get("lambda", 0.7)),  # 相关性权重
                max_per_category=int(diversity_cfg.get("max_per_category", 3)),  # 类目上限
                top_n=top_n,  # 保留数
            )  # 选择结果
        else:  # 不启用 MMR
            selected = kept.sort_values(["user_id", "score"], ascending=[True, False]).copy()  # 按分数排序
            selected["final_rank"] = selected.groupby(USER_ID).cumcount() + 1  # 用户内排名
            selected["reason"] = "score"  # 原因标记为分数
            selected = selected[selected["final_rank"] <= top_n].copy()  # 截断 TopN
            selected[CATEGORY_ID] = selected.get(CATEGORY_ID, 0)  # 补类目列

        scatter_cfg = cfg.get("scatter", {})  # 打散配置
        if scatter_cfg.get("enabled", True) and CATEGORY_ID in selected.columns:  # 启用打散且有类目列
            selected = scatter_by_category(selected, int(scatter_cfg.get("window", 3)))  # 类目打散

        selected = add_exploration(  # 探索流量注入
            selected,  # 当前推荐列表
            kept,  # 候选池
            ratio=float(cfg.get("exploration_ratio", 0.0)),  # 探索比例
            seed=int(self.cfg.get("seed", 2026)),  # 随机种子
        )  # 探索后结果

        selected = selected.sort_values([USER_ID, "final_rank"]).reset_index(drop=True)  # 按用户和排名排序
        selected["final_rank"] = selected.groupby(USER_ID).cumcount() + 1  # 重新编号
        write_parquet(selected, self.out_dir / "final_recommendations.parquet")  # 保存最终结果

        if self.logger:  # 有日志器
            self.logger.info(  # 记录重排规模
                "[rerank] input=%d output=%d users=%d",  # 日志格式
                len(scored_df),  # 输入量
                len(selected),  # 输出量
                selected[USER_ID].nunique(),  # 用户数
            )  # 输出日志
        return selected  # 返回最终推荐列表
