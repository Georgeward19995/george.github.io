"""随机种子工具：统一设置各随机库的种子，保证实验可复现。"""

from __future__ import annotations  # 延迟解析类型注解

import os  # 设置环境变量
import random  # Python 标准库随机数


def set_seed(seed: int, deterministic: bool = True) -> None:
    """给流程中用到的随机生成器设置种子。"""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))  # 设置 hash 种子，已有则不覆盖
    random.seed(seed)  # 设置 Python 标准库随机种子

    try:  # numpy 可能未安装
        import numpy as np  # 导入 numpy

        np.random.seed(seed)  # 设置 numpy 随机种子
    except ImportError:  # 没有 numpy 就跳过
        pass  # 忽略

    try:  # torch 可能未安装
        import torch  # 导入 torch

        torch.manual_seed(seed)  # 设置 CPU 随机种子
        if torch.cuda.is_available():  # 有 GPU 时
            torch.cuda.manual_seed_all(seed)  # 设置所有 GPU 随机种子
        if deterministic:  # 需要确定性算法时
            torch.use_deterministic_algorithms(True, warn_only=True)  # 强制确定性，不支持则警告
    except ImportError:  # 没有 torch 就跳过
        pass  # 忽略
