"""评估报告输出：保存 metrics.csv、ablation.csv 和 Markdown 报告。"""

from __future__ import annotations  # 延迟解析类型注解

import logging  # 日志
from pathlib import Path  # 文件路径
from typing import Any, Dict  # 类型注解

import pandas as pd  # 表格处理

from ..utils.io import ensure_dir  # 目录工具


def flatten_metrics(metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """把 {阶段: {指标: 值}} 拍平成 {"阶段.指标": 值}。"""
    return {  # 返回字典
        f"{stage}.{key}": float(value)  # 拼接阶段和指标名
        for stage, values in metrics.items()  # 遍历阶段
        for key, value in values.items()  # 遍历指标
        if isinstance(value, (int, float))  # 只保留数值
    }  # 扁平化结果


def _markdown_table(df: pd.DataFrame) -> str:
    """把 DataFrame 转成 Markdown 表格字符串。"""
    if df.empty:  # 空表
        return "| - | - |\n|---|---|"  # 返回空表格占位
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"  # 表头
    sep = "|" + "|".join("---" for _ in df.columns) + "|"  # 分隔行
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]  # 数据行
    return "\n".join([header, sep] + rows)  # 拼接成表格字符串


def write_report(
    metrics: Dict[str, Dict[str, float]],  # 各阶段指标
    cfg: Dict[str, Any],  # 配置
    ablation_df: pd.DataFrame | None = None,  # 消融实验结果
    logger: logging.Logger | None = None,  # 日志器
) -> Path:
    """保存指标表和 Markdown 报告，返回报告路径。"""
    reports_dir = ensure_dir(cfg["paths"]["reports"])  # 报告目录
    report_cfg = cfg["eval"].get("report", {})  # 报告配置

    flat = flatten_metrics(metrics)  # 扁平化指标
    metrics_df = pd.DataFrame(  # 指标表
        sorted(flat.items(), key=lambda kv: kv[0]), columns=["metric", "value"]  # 按名称排序
    )  # DataFrame

    metrics_path = reports_dir / report_cfg.get("metrics_file", "metrics.csv")  # metrics.csv 路径
    metrics_df.to_csv(metrics_path, index=False)  # 保存指标表

    ablation_path = reports_dir / report_cfg.get("ablation_file", "ablation.csv")  # 消融表路径
    if ablation_df is not None:  # 有消融结果
        ablation_df.to_csv(ablation_path, index=False)  # 保存消融表
    else:  # 没有消融结果
        ablation_df = pd.DataFrame()  # 置空表

    template_path = Path(cfg["root"]) / "docs" / "experiment_report_template.md"  # 模板路径
    if template_path.exists():  # 模板存在
        template = template_path.read_text(encoding="utf-8")  # 读取模板
    else:  # 模板不存在
        template = "# 实验报告\n\n{{SUMMARY}}\n\n{{METRICS_TABLE}}\n\n{{ABLATION_TABLE}}\n"  # 内置模板

    summary = (  # 报告摘要
        "本实验按时间切分（训练至 2017-12-01，验证 2017-12-02，测试 2017-12-03），"  # 数据切分说明
        "依次评估召回、粗排、精排与重排阶段的离线指标。"  # 评估阶段说明
    )  # 摘要文本

    body = (  # 报告正文
        template.replace("{{SUMMARY}}", summary)  # 替换摘要
        .replace("{{METRICS_TABLE}}", _markdown_table(metrics_df))  # 替换指标表
        .replace("{{ABLATION_TABLE}}", _markdown_table(ablation_df))  # 替换消融表
    )  # 最终正文

    report_path = reports_dir / report_cfg.get("report_file", "experiment_report.md")  # 报告路径
    report_path.write_text(body, encoding="utf-8")  # 保存报告
    if logger:  # 有日志器
        logger.info("[eval] metrics=%s report=%s", metrics_path, report_path)  # 记录输出路径
    return report_path  # 返回报告路径
