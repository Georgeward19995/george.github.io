"""PyTorch 精排阶段：模型定义、训练和候选打分。"""

from .model import FineRankModel  # 精排模型
from .train import train_fine  # 精排训练函数
from .predictor import score_candidates  # 精排预测函数

__all__ = ["FineRankModel", "train_fine", "score_candidates"]  # 对外暴露的接口
