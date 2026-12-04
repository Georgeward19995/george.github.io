"""配置加载模块：读取 configs 下的 YAML 并合并成统一配置字典。"""

from __future__ import annotations  # 延迟解析类型注解

from pathlib import Path  # 处理文件路径
from typing import Any, Dict  # 类型注解

import yaml  # 解析 YAML 配置


MODULE_NAMES = ("data", "recall", "rank", "rerank", "eval")  # 除 base.yaml 外需要加载的模块配置


def _read_yaml(path: Path) -> Dict[str, Any]:
    """读取单个 YAML 文件，并保证结果是字典类型。"""
    if not path.exists():  # 配置文件必须存在
        raise FileNotFoundError(f"Config file not found: {path}")  # 不存在则直接报错
    with path.open("r", encoding="utf-8") as f:  # 以 UTF-8 打开配置文件
        data = yaml.safe_load(f) or {}  # 空文件按空字典处理
    if not isinstance(data, dict):  # 配置顶层必须是映射
        raise ValueError(f"Config must be a mapping: {path}")  # 类型不对则报错
    return data  # 返回解析后的配置字典


def load_config(root: str | Path | None = None) -> Dict[str, Any]:
    """加载并合并所有 YAML 配置，相对路径按 root 解析成绝对路径。"""
    root_path = Path(root).resolve() if root is not None else Path.cwd().resolve()  # 确定项目根目录

    cfg = _read_yaml(root_path / "configs" / "base.yaml")  # 先读取公共配置

    for module in MODULE_NAMES:  # 再逐个读取模块配置
        cfg[module] = _read_yaml(root_path / "configs" / f"{module}.yaml")  # 合并到同一个字典

    cfg["root"] = str(root_path)  # 记录项目根目录，供模板等路径使用
    paths = cfg.setdefault("paths", {})  # 取出 paths 配置，不存在则创建空字典
    for key, value in list(paths.items()):  # 遍历每个路径配置
        p = Path(value)  # 转成 Path 对象
        paths[key] = str(p if p.is_absolute() else (root_path / p).resolve())  # 相对路径转绝对路径
    return cfg  # 返回完整配置


def get_config() -> Dict[str, Any]:
    """以当前工作目录为项目根目录加载配置。"""
    return load_config()  # 直接委托给 load_config
