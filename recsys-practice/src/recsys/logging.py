"""日志初始化模块：统一控制台和文件日志格式。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 标准库日志模块
import sys  # 用于输出到 stdout
from pathlib import Path  # 处理日志文件路径
from typing import Any, Dict  # 类型注解


_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"  # 日志格式：时间 | 级别 | 模块 | 内容


def setup_logger(
    name: str = "recsys",  # 日志器名称
    cfg: Dict[str, Any] | None = None,  # 可选配置，用于读取日志级别
    log_file: str | Path | None = None,  # 可选日志文件路径
) -> logging.Logger:
    """创建并配置日志器；指定 log_file 时同时写入文件。"""
    logger = logging.getLogger(name)  # 按名称获取或创建日志器
    logger.handlers.clear()  # 清空已有 handler，避免重复输出

    level = getattr(logging, str((cfg or {}).get("log_level", "INFO")).upper(), logging.INFO)  # 从配置读取日志级别
    logger.setLevel(level)  # 设置日志级别
    formatter = logging.Formatter(_FORMAT)  # 创建统一格式化器

    console = logging.StreamHandler(sys.stdout)  # 控制台输出 handler
    console.setFormatter(formatter)  # 设置控制台格式
    logger.addHandler(console)  # 挂载控制台 handler

    if log_file is not None:  # 需要写日志文件时
        path = Path(log_file)  # 转成 Path
        path.parent.mkdir(parents=True, exist_ok=True)  # 自动创建日志目录
        file_handler = logging.FileHandler(path, encoding="utf-8")  # 文件输出 handler
        file_handler.setFormatter(formatter)  # 设置文件格式
        logger.addHandler(file_handler)  # 挂载文件 handler

    logger.propagate = False  # 不向父级 logger 传播，避免重复打印
    return logger  # 返回配置好的日志器
