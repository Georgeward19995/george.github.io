"""输入输出工具：封装目录创建、parquet/JSON 读写等常用文件操作。"""

from __future__ import annotations  # 延迟解析类型注解

import json  # 读写 JSON
from pathlib import Path  # 处理文件路径
from typing import Any, Dict  # 类型注解

import pandas as pd  # 读写 parquet 表格


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在；已存在时不报错。"""
    p = Path(path)  # 转成 Path
    p.mkdir(parents=True, exist_ok=True)  # 递归创建目录，已存在则忽略
    return p  # 返回目录 Path


def write_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """把 DataFrame 保存为 parquet 文件。"""
    p = Path(path)  # 转成 Path
    ensure_dir(p.parent)  # 确保父目录存在
    df.to_parquet(p, index=False, engine="pyarrow")  # 不保存行号，使用 pyarrow 引擎
    return p  # 返回文件路径


def read_parquet(path: str | Path) -> pd.DataFrame:
    """读取 parquet 文件为 DataFrame。"""
    return pd.read_parquet(path, engine="pyarrow")  # 使用 pyarrow 引擎读取


def write_json(obj: Any, path: str | Path) -> Path:
    """把对象写成 JSON 文件，保留中文并缩进显示。"""
    p = Path(path)  # 转成 Path
    ensure_dir(p.parent)  # 确保父目录存在
    with p.open("w", encoding="utf-8") as f:  # 以 UTF-8 写入
        json.dump(obj, f, ensure_ascii=False, indent=2)  # 不转义中文，缩进 2 格
    return p  # 返回文件路径


def read_json(path: str | Path) -> Any:
    """读取 JSON 文件。"""
    with Path(path).open("r", encoding="utf-8") as f:  # 以 UTF-8 读取
        return json.load(f)  # 返回解析后的对象


def read_vocab(path: str | Path) -> Dict[str, Dict[int, int]]:
    """读取词表 JSON，并把字符串 key 还原成整数 key。"""
    raw = read_json(path)  # 先读成原始字典
    return {
        group: {int(key): int(value) for key, value in mapping.items()}  # key/value 都转回整数
        for group, mapping in raw.items()  # 遍历每组词表
    }  # 返回还原后的词表


def exists(path: str | Path) -> bool:
    """判断文件或目录是否存在。"""
    return Path(path).exists()  # 直接调用 Path.exists
