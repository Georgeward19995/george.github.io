"""数据字段常量：集中定义行为日志、样本表和候选集的字段名。"""

from __future__ import annotations  # 延迟解析类型注解

USER_ID = "user_id"  # 用户 ID 字段
ITEM_ID = "item_id"  # 商品 ID 字段
CATEGORY_ID = "category_id"  # 类目 ID 字段
BEHAVIOR = "behavior"  # 行为类型字段
TIMESTAMP = "timestamp"  # 时间戳字段
DATE = "date"  # 日期字段
LABEL = "label"  # 标签字段
STAT_DATE = "stat_date"  # 统计日期字段
HIST_SEQ = "hist_seq"  # 历史行为序列字段

RAW_COLUMNS = [USER_ID, ITEM_ID, CATEGORY_ID, BEHAVIOR, TIMESTAMP]  # 原始行为日志列顺序
BEHAVIORS = ("pv", "fav", "cart", "buy")  # 淘宝数据集中的四种行为类型
POSITIVE_BEHAVIOR = "buy"  # 购买行为作为正样本

CANDIDATE_COLUMNS = ["user_id", "item_id", "score", "source", "rank_in_source"]  # 召回候选集标准字段
