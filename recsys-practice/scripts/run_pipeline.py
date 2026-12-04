from __future__ import annotations

# standard library：读取命令行参数、复制配置、调整模块搜索路径、处理文件路径。
import argparse
import copy
import sys
from pathlib import Path

# ROOT 指向项目根目录，也就是 scripts 文件夹的上一级目录。
# 因为脚本可能从任意目录启动，所以这里主动把 src 和 scripts 加入 sys.path，
# 保证下面的 from recsys... 和 from make_demo_data... 都能找到对应模块。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

# 项目内部模块：
# - config：读取 yaml 配置
# - coarse / fine：粗排和精排模型
# - data.*：数据预处理、特征工程、字段名常量
# - evaluation：效果评估和报告输出
# - logging：日志初始化
# - recall / rerank：召回和重排序流程
# - seed：固定随机种子
# - utils.io / utils.timer：读写文件和统计耗时
# - make_demo_data：抽样或生成演示数据
from recsys.config import load_config  # noqa: E402
from recsys.coarse import score_candidates as coarse_score, train_coarse  # noqa: E402
from recsys.data.features import prepare_features  # noqa: E402
from recsys.data.preprocess import prepare_datasets  # noqa: E402
from recsys.data.schema import STAT_DATE, USER_ID  # noqa: E402
from recsys.evaluation import evaluate_all, write_report  # noqa: E402
from recsys.fine import score_candidates as fine_score, train_fine  # noqa: E402
from recsys.logging import setup_logger  # noqa: E402
from recsys.rerank import ReRankPipeline  # noqa: E402
from recsys.recall import RecallPipeline  # noqa: E402
from recsys.seed import set_seed  # noqa: E402
from recsys.utils.io import read_parquet, write_json  # noqa: E402
from recsys.utils.timer import Timer  # noqa: E402
from make_demo_data import generate_synthetic, sample_from_raw  # noqa: E402


def ensure_demo_data(cfg: dict, force: bool = False) -> None:
    """
    确保流程中有可用的数据。

    优先使用配置中的原始大数据文件；如果原始数据不存在，就生成一份小规模的
    演示数据，保证整个推荐流程可以直接跑起来。force=True 表示强制重新生成。
    """
    # 原始数据目录，不存在就创建。
    raw_dir = Path(cfg["paths"]["data_raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    # raw 是完整的原始数据文件，demo 是用于快速运行的小数据文件。
    raw = raw_dir / cfg["data"]["raw_filename"]
    demo = raw_dir / cfg["data"]["demo_filename"]

    # 如果原始数据已经存在，并且不是强制重建，就不需要做任何事。
    # 注意：这里的设计优先保留原始数据，而不是每次都重新抽样 demo。
    if raw.exists() and not force:
        return

    # 如果 demo 数据已经存在，并且不是强制重建，也不需要重复生成。
    if demo.exists() and not force:
        return

    # 需要从配置中读取 demo 的行数和随机种子。
    rows = int(cfg["data"].get("demo_rows", 30000))
    seed = int(cfg.get("seed", 2026))

    # 如果原始数据存在，就从原始数据中随机抽样生成 demo；
    # 否则就合成一份模拟行为数据。
    if raw.exists():
        sample_from_raw(raw, demo, rows, seed)
    else:
        generate_synthetic(demo, rows, seed)


def run(cfg: dict, logger=None, ensure_data: bool = True) -> dict:
    """
    执行完整推荐流水线。

    cfg: 配置字典，决定数据路径、模型参数、各阶段开关。
    logger: 外部传入的日志对象；不传时函数内部创建一个。
    ensure_data: 是否先自动准备 demo 数据。消融实验会传 False，避免重复造数据。
    返回值 metrics: 各阶段的评估指标字典。
    """
    # 深拷贝配置：后续可能对配置做临时修改，不能影响调用方传入的原始配置。
    cfg = copy.deepcopy(cfg)

    # 固定随机种子，保证多次运行结果可复现，方便调试和实验对比。
    set_seed(int(cfg.get("seed", 2026)))

    # 如果需要，先确保有原始数据或 demo 数据。
    if ensure_data:
        ensure_demo_data(cfg)

    # 如果调用方没有传 logger，就使用项目统一日志器，日志写到 logs/pipeline.log。
    if logger is None:
        logger = setup_logger(
            "recsys.pipeline",
            cfg,
            log_file=str(Path(cfg["paths"]["logs"]) / "pipeline.log"),
        )

    # processed 是预处理中间结果目录，例如切分后的训练集、测试集、特征文件等。
    processed = Path(cfg["paths"]["processed"])

    # 阶段一：数据准备。
    # prepare_datasets 负责数据集划分与落盘；prepare_features 负责构造模型特征。
    with Timer("data_prepare"):
        prepare_datasets(cfg, logger)
        prepare_features(cfg, logger)

    # 读取测试集真实数据，作为后续评估和生成推荐请求的依据。
    # 优先读取带特征的版本；如果它是空的，就退回读取基础测试样本。
    features_path = processed / "test_features.parquet"
    labels_df = read_parquet(features_path)
    if labels_df.empty:
        labels_df = read_parquet(processed / "test_samples.parquet")

    # 推荐请求只需要“哪个用户、哪一天”这两个维度；drop_duplicates 去掉重复请求。
    # 后续召回阶段会为每个 (user_id, stat_date) 生成候选商品。
    request_df = labels_df[[USER_ID, STAT_DATE]].drop_duplicates()

    # 阶段二：召回。
    # fit() 构建召回所需的数据结构或索引；build() 为每个请求生成候选商品列表。
    # candidates 是后续粗排、精排和重排的输入。
    with Timer("recall"):
        recall_pipeline = RecallPipeline(cfg, logger)
        recall_pipeline.fit()
        candidates = recall_pipeline.build(request_df, tag="test")

    # 初始化排序结果变量，并从配置中读取粗排、精排开关。
    # 默认两者都启用；配置文件或命令行可以关闭其中某个阶段。
    coarse_scores = None
    fine_scores = None
    coarse_enabled = bool(cfg["rank"]["coarse"].get("enabled", True))
    fine_enabled = bool(cfg["rank"]["fine"].get("enabled", True))

    # 阶段三：粗排。
    # 启用时先训练粗排模型，再对召回候选打分；
    # 关闭时直接把召回结果当作粗排结果，相当于跳过这一阶段。
    if coarse_enabled:
        with Timer("coarse_train"):
            train_coarse(cfg, logger)
        with Timer("coarse_predict"):
            coarse_scores = coarse_score(candidates, cfg, logger)
    else:
        coarse_scores = candidates

    # 阶段四：精排。
    # 启用时训练精排模型并对粗排结果重新打分；
    # 关闭时直接沿用粗排结果。
    # 因此完整数据流是：candidates → coarse_scores → fine_scores。
    if fine_enabled:
        with Timer("fine_train"):
            train_fine(cfg, logger)
        with Timer("fine_predict"):
            fine_scores = fine_score(coarse_scores, cfg, logger)
    else:
        fine_scores = coarse_scores

    # 阶段五：重排。
    # 重排通常用于多样性控制、类目打散、业务规则等，得到最终展示列表 final_df。
    with Timer("rerank"):
        rerank_pipeline = ReRankPipeline(cfg, logger)
        if cfg["rerank"].get("enabled", True):
            final_df = rerank_pipeline.rerank(fine_scores)
        else:
            # 如果关闭重排，就退化成简单的按分数降序取 TopN。
            top_n = int(cfg["rerank"].get("final_top_n", 10))
            final_df = fine_scores.sort_values(
                [USER_ID, "score"], ascending=[True, False]
            ).copy()
            # 给每个用户内部的推荐结果编号：第 1 名、第 2 名……
            final_df["final_rank"] = final_df.groupby(USER_ID).cumcount() + 1
            # 只保留前 top_n 个结果。
            final_df = final_df[final_df["final_rank"] <= top_n]
            # 评估或报告可能需要 category_id；没有这个字段时补默认值 0。
            if "category_id" not in final_df.columns:
                final_df["category_id"] = 0

    # 阶段六：评估与报告。
    # evaluate_all 会比较召回、粗排、精排、重排各阶段结果和真实标签 labels_df。
    # 关闭的阶段传 None，避免把“未启用阶段的结果”误当作有效结果评估。
    with Timer("evaluation"):
        metrics = evaluate_all(
            candidates,
            coarse_scores if coarse_enabled else None,
            fine_scores if fine_enabled else None,
            final_df,
            labels_df,
            cfg,
        )
        # 写阅读友好的评估报告，同时把原始指标保存成 metrics.json。
        write_report(metrics, cfg, logger=logger)
        write_json(metrics, Path(cfg["paths"]["reports"]) / "metrics.json")

    # 输出各阶段耗时汇总，方便定位性能瓶颈。
    logger.info("[pipeline] timers=%s", Timer.summary())
    return metrics


def main() -> None:
    """命令行入口：解析参数、加载配置、按需覆盖开关，然后启动完整流水线。"""
    parser = argparse.ArgumentParser(description="Run the full recommendation pipeline")
    parser.add_argument("--root", default=str(ROOT), help="Project root directory")
    # 下面四个都是开关参数：出现时值为 True，不出现时值为 False。
    parser.add_argument("--skip-vector", action="store_true")
    parser.add_argument("--skip-fine", action="store_true")
    parser.add_argument("--skip-rerank", action="store_true")
    parser.add_argument("--demo-force", action="store_true", help="Regenerate demo data")
    args = parser.parse_args()

    # 根据项目根目录加载配置文件。
    cfg = load_config(args.root)

    # 命令行参数只在这里临时覆盖配置，方便做快速验证；不改配置文件本身。
    if args.skip_vector:
        cfg["recall"]["enabled"]["vector"] = False
    if args.skip_fine:
        cfg["rank"]["fine"]["enabled"] = False
    if args.skip_rerank:
        cfg["rerank"]["enabled"] = False

    # 强制重建 demo 数据后，再运行流水线。
    if args.demo_force:
        ensure_demo_data(cfg, force=True)
    run(cfg)


if __name__ == "__main__":
    main()
