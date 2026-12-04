"""多路召回子包：ItemCF、热门、向量召回以及候选融合。"""

from .base import RecallStrategy  # 召回策略抽象基类
from .cf import ItemCFRecall  # ItemCF 召回
from .hot import HotRecall  # 热门召回
from .vector import VectorRecall  # 向量召回
from .fuse import fuse_candidates  # 候选融合函数
from .builder import RecallPipeline  # 召回流水线

__all__ = [  # 对外暴露的公共接口
    "RecallStrategy",  # 抽象基类
    "ItemCFRecall",  # ItemCF 召回
    "HotRecall",  # 热门召回
    "VectorRecall",  # 向量召回
    "fuse_candidates",  # 候选融合
    "RecallPipeline",  # 召回流水线
]
