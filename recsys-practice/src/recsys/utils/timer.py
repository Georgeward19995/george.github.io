"""计时工具：用上下文管理器记录各阶段耗时。"""

from __future__ import annotations  # 延迟解析类型注解

import time  # 计时
from contextlib import ContextDecorator  # 让类可作为装饰器使用
from typing import Dict  # 类型注解


class Timer(ContextDecorator):
    """上下文管理器：把运行耗时按名称记录到 Timer.records。"""

    records: Dict[str, float] = {}  # 类级别字典，保存所有阶段耗时

    def __init__(self, name: str):
        self.name = name  # 阶段名称
        self.start = 0.0  # 开始时间
        self.elapsed = 0.0  # 耗时

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()  # 进入 with 时开始计时
        return self  # 返回当前实例

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.elapsed = time.perf_counter() - self.start  # 离开 with 时计算耗时
        Timer.records[self.name] = round(self.elapsed, 3)  # 保存并保留 3 位小数
        return False  # 不吞掉异常，异常继续向外抛出

    @classmethod
    def summary(cls) -> Dict[str, float]:
        """返回当前记录的所有阶段耗时。"""
        return dict(cls.records)  # 复制一份，避免外部直接修改

    @classmethod
    def reset(cls) -> None:
        """清空所有计时记录。"""
        cls.records.clear()  # 清空类级别字典
