"""LightGBM 粗排阶段：训练粗排模型并对召回候选打分。"""

from .train import train_coarse  # 粗排训练函数
from .predictor import score_candidates  # 粗排预测函数

__all__ = ["train_coarse", "score_candidates"]  # 对外暴露的接口
