"""重排子包：业务规则、多样性控制、类目打散和探索流量。"""

from .rules import apply_rules, add_exploration  # 业务规则与探索
from .diversity import mmr_rerank  # MMR 多样性
from .scatter import scatter_by_category  # 类目打散
from .pipeline import ReRankPipeline  # 重排流水线

__all__ = ["apply_rules", "add_exploration", "mmr_rerank", "scatter_by_category", "ReRankPipeline"]  # 对外接口
