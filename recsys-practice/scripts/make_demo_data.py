from __future__ import annotations

# 标准库：命令行参数、模块路径、文件路径处理。
import argparse
import sys
from pathlib import Path

# 第三方库：numpy 用于随机数生成，pandas 用于构造和保存表格数据。
import numpy as np
import pandas as pd

# ROOT 是项目根目录；把 src 加入 sys.path 后才能导入 recsys 包。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import load_config  # noqa: E402
from recsys.data.schema import RAW_COLUMNS  # noqa: E402


def sample_from_raw(raw: Path, target: Path, rows: int, seed: int) -> None:
    """
    从大数据文件 raw 中抽样 rows 行，保存到 target。

    使用“蓄水池抽样”：逐行扫描文件，不需要一次性把整个大文件读进内存，
    并且能保证每一行被抽到的概率相同。seed 用来固定随机结果。
    """
    rng = np.random.default_rng(seed)
    reservoir: list[str] = []  # 蓄水池，最多保存 rows 行
    seen = 0  # 已经扫描过的有效行数

    with raw.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue  # 跳过空行
            seen += 1

            # 蓄水池还没满：先把当前行放进去。
            if len(reservoir) < rows:
                reservoir.append(line.rstrip("\n"))
            else:
                # 蓄水池满了：以 rows/seen 的概率用当前行替换池中随机一行。
                j = rng.integers(0, seen)
                if j < rows:
                    reservoir[j] = line.rstrip("\n")

    # 把抽样结果写入目标文件。
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        f.write("\n".join(reservoir) + "\n")
    print(f"Sampled {len(reservoir)} rows from {raw} -> {target}")


def generate_synthetic(target: Path, rows: int, seed: int) -> None:
    """
    生成一份模拟的用户行为数据，保存到 target。

    模拟 2000 个用户、800 个商品，行为包括 pv/fav/cart/buy，
    时间范围对应淘宝数据集的 2017-11-25 到 2017-12-03。
    """
    rng = np.random.default_rng(seed)

    n_users, n_items = 2000, 800
    item_ids = np.arange(1, n_items + 1)  # 商品编号 1~800
    category_ids = rng.integers(1, 51, size=n_items)  # 每个商品随机分配 1~50 的类目

    # 为每一行随机生成用户、商品、行为和时间戳。
    user_ids = rng.integers(1, n_users + 1, size=rows)
    item_idx = rng.integers(0, n_items, size=rows)  # 先生成商品下标，再映射成 item_id
    behaviors = rng.choice(
        ["pv", "fav", "cart", "buy"], size=rows, p=[0.75, 0.08, 0.10, 0.07]
    )
    start = int(pd.Timestamp("2017-11-25").timestamp())
    end = int(pd.Timestamp("2017-12-03 23:59:59").timestamp())
    timestamps = rng.integers(start, end, size=rows)

    # 按 RAW_COLUMNS 规定的顺序组织列，保证和真实数据格式一致。
    df = pd.DataFrame(
        {
            "user_id": user_ids,
            "item_id": item_ids[item_idx],
            "category_id": category_ids[item_idx],
            "behavior": behaviors,
            "timestamp": timestamps,
        }
    )[RAW_COLUMNS]

    # 不写表头、不写行号，和原始 UserBehavior 文件格式保持一致。
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, header=False, index=False)
    print(f"Generated synthetic demo rows={rows} -> {target}")


def main() -> None:
    """命令行入口：根据现有数据情况抽样或生成 demo 数据。"""
    parser = argparse.ArgumentParser(description="Create a small runnable demo dataset")
    parser.add_argument("--root", default=str(ROOT), help="Project root directory")
    # --force 表示即使 demo 文件已经存在，也要重新生成。
    parser.add_argument("--force", action="store_true", help="Regenerate demo data")
    args = parser.parse_args()

    # 从配置中读取原始数据目录、文件名、随机种子和 demo 行数。
    cfg = load_config(args.root)
    raw_dir = Path(cfg["paths"]["data_raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_dir / cfg["data"]["raw_filename"]
    demo = raw_dir / cfg["data"]["demo_filename"]
    seed = int(cfg.get("seed", 2026))
    rows = int(cfg["data"].get("demo_rows", 30000))

    # 优先从真实原始数据抽样；没有原始数据时，如果 demo 已存在且不强制重建，就直接跳过；
    # 否则生成一份全新的模拟数据。
    if raw.exists():
        sample_from_raw(raw, demo, rows, seed)
    elif demo.exists() and not args.force:
        print(f"Demo file already exists: {demo}")
    else:
        generate_synthetic(demo, rows, seed)


if __name__ == "__main__":
    main()
