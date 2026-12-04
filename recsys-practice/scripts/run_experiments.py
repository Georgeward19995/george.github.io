from __future__ import annotations

# 标准库：命令行参数、深拷贝配置、模块路径、文件路径、类型注解。
import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

# pandas 用于把多组实验结果整理成表格并保存为 CSV。
import pandas as pd

# ROOT 是项目根目录；把 src 和 scripts 都加入 sys.path，
# 这样才能导入 recsys 包和同目录下的 run_pipeline.py。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from recsys.config import load_config  # noqa: E402
from recsys.evaluation.report import flatten_metrics, write_report  # noqa: E402
from recsys.logging import setup_logger  # noqa: E402
from run_pipeline import run  # noqa: E402


# 消融实验配置列表：每一项是 (实验名, 配置修改)。
# 空字典 {} 表示使用原始配置，也就是 baseline。
VARIANTS: list[Tuple[str, Dict[str, Any]]] = [
    ("baseline", {}),
    ("no_vector_recall", {"recall.enabled.vector": False}),
    ("no_fine_rank", {"rank.fine.enabled": False}),
    ("no_rerank", {"rerank.enabled": False}),
    ("vector_weight_x2", {"recall.fusion.weights.vector": 2.0}),
]


def apply_patch(cfg: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    """把点号路径形式的配置修改应用到 cfg 上，例如 'rank.fine.enabled'。"""
    for dotted, value in patch.items():
        node = cfg
        parts = dotted.split(".")
        # 逐层进入嵌套字典，最后一层才是要修改的字段。
        for key in parts[:-1]:
            node = node[key]
        node[parts[-1]] = value
    return cfg


def isolate_paths(cfg: Dict[str, Any], name: str) -> Dict[str, Any]:
    """为当前实验隔离输出目录，避免不同消融实验互相覆盖结果。"""
    for key in ("recall", "rank", "rerank", "reports"):
        base = Path(cfg["paths"][key])
        # 例如 artifacts/rank → artifacts/ablation/<实验名>/rank
        cfg["paths"][key] = str(base.parent / "ablation" / name / base.name)
    return cfg


def main() -> None:
    """命令行入口：依次运行各消融实验，汇总指标并生成报告。"""
    parser = argparse.ArgumentParser(description="Run ablation experiments")
    parser.add_argument("--root", default=str(ROOT))
    # --variants 可以只跑指定的实验，例如：--variants baseline no_rerank
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Optional subset of variant names defined in VARIANTS",
    )
    args = parser.parse_args()

    # 加载一份基础配置，后面每个实验都从它深拷贝一份再修改。
    base_cfg = load_config(args.root)

    rows = []  # 每个实验一行指标，最后组成 DataFrame
    baseline_metrics: Dict[str, Dict[str, float]] = {}

    for name, patch in VARIANTS:
        # 如果命令行指定了实验子集，只运行列表中的实验。
        if args.variants and name not in args.variants:
            continue

        # 深拷贝基础配置，保证实验之间互不污染；再隔离输出路径、应用配置修改。
        cfg = isolate_paths(copy.deepcopy(base_cfg), name)
        apply_patch(cfg, patch)

        # 每个实验使用独立的 logger 和 log 文件，便于排查。
        logger = setup_logger(
            f"recsys.exp.{name}",
            cfg,
            log_file=str(Path(cfg["paths"]["logs"]) / f"experiment_{name}.log"),
        )
        logger.info("[experiment] start variant=%s patch=%s", name, patch)

        # ensure_data=False：实验阶段默认数据已经准备好，不再重复生成 demo 数据。
        metrics = run(cfg, logger=logger, ensure_data=False)

        # baseline 的指标单独保存一份，用于生成报告时作为对比基准。
        if name == "baseline":
            baseline_metrics = metrics

        # 把嵌套的 metrics 字典拍平成一行，例如 recall.hit_rate@10。
        rows.append({"experiment": name, **flatten_metrics(metrics)})

    # 汇总所有实验结果并写入 ablation.csv。
    ablation_df = pd.DataFrame(rows)
    report_cfg = base_cfg["eval"].get("report", {})
    output = Path(base_cfg["paths"]["reports"]) / report_cfg.get(
        "ablation_file", "ablation.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    ablation_df.to_csv(output, index=False)

    # 再生成一份包含 baseline 指标和消融表格的 Markdown 报告。
    write_report(baseline_metrics, base_cfg, ablation_df=ablation_df)
    print(f"Ablation saved: {output}")


if __name__ == "__main__":
    main()
