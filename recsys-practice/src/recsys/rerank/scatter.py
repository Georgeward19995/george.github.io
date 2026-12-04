"""类目打散：避免相同类目在 window 个位置内重复出现。"""

from __future__ import annotations  # 延迟解析类型注解

import pandas as pd  # 表格处理

from ..data.schema import CATEGORY_ID, USER_ID  # 字段常量


def scatter_by_category(df: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """保证同一类目在最近 window 个推荐位置内不重复出现。"""
    if df.empty or window <= 0:  # 空表或窗口无效
        out = df.copy()  # 复制输入
        out["final_rank"] = range(1, len(out) + 1)  # 重新编号
        return out  # 返回

    results = []  # 保存每个用户结果
    for user, group in df.groupby(USER_ID, sort=False):  # 按用户分组
        group = group.sort_values("final_rank").reset_index(drop=True)  # 按当前排名排序
        remaining = list(range(len(group)))  # 剩余下标
        ordered: list[int] = []  # 新顺序

        while remaining:  # 还有商品未排
            recent = [int(group.at[j, CATEGORY_ID]) for j in ordered[-window:]]  # 最近 window 个类目
            pick = next(  # 找一个不在最近类目里的商品
                (j for j in remaining if int(group.at[j, CATEGORY_ID]) not in recent),  # 满足条件
                remaining[0],  # 找不到就取第一个
            )  # 选中下标
            ordered.append(pick)  # 加入新顺序
            remaining.remove(pick)  # 从剩余中移除

        part = group.iloc[ordered].copy()  # 按新顺序重排
        part["final_rank"] = range(1, len(part) + 1)  # 重新编号
        part["reason"] = part["reason"].astype(str) + "+scatter"  # 标记打散原因
        results.append(part)  # 保存结果

    if not results:  # 没有结果
        return df  # 返回原表
    return pd.concat(results, ignore_index=True)  # 合并所有用户结果
