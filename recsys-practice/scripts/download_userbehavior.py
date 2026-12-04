from __future__ import annotations

# 标准库：命令行参数、模块路径、网络下载、文件路径处理。
import argparse
import sys
import urllib.request
from pathlib import Path

# ROOT 是项目根目录；把 src 加入 sys.path 后，才能导入项目自己的 recsys 包。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.config import load_config  # noqa: E402


def download(url: str, target: Path) -> None:
    """从 url 下载文件到 target，并每下载 20MB 打印一次进度。"""
    # 确保目标文件所在目录存在，否则 open("wb") 会失败。
    target.parent.mkdir(parents=True, exist_ok=True)

    # urlopen 打开网络流，open("wb") 打开本地文件，边读边写，避免一次性把大文件载入内存。
    with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as out:
        total = int(response.headers.get("Content-Length", 0))  # 服务器声明的文件总大小，可能是 0
        done = 0  # 已下载字节数
        next_report = 20 * 1024 * 1024  # 下一次打印进度的阈值：20MB

        while True:
            chunk = response.read(1024 * 1024)  # 每次最多读 1MB
            if not chunk:
                break  # 读不到内容说明下载结束
            out.write(chunk)
            done += len(chunk)

            # 每累计下载 20MB 打印一次进度；如果服务器没给总大小，百分比显示为 ?。
            if done >= next_report:
                pct = f"{done * 100 / total:.1f}%" if total else "?"
                print(f"downloaded {done / 1024 / 1024:.1f} MB ({pct})", flush=True)
                next_report += 20 * 1024 * 1024


def verify(target: Path) -> None:
    """简单校验下载文件：第一行/首行必须是 5 个逗号分隔字段。"""
    with target.open("r", encoding="utf-8", errors="ignore") as f:
        first = f.readline()
    parts = first.strip().split(",")
    if len(parts) != 5:
        raise ValueError(
            f"Unexpected header/first row in {target}: {first[:100]!r}; "
            "expected 5 columns: user_id,item_id,category_id,behavior,timestamp"
        )


def main() -> None:
    """命令行入口：读取参数和配置，下载并校验原始数据文件。"""
    parser = argparse.ArgumentParser(description="Download Taobao UserBehavior.csv")
    parser.add_argument("--root", default=str(ROOT), help="Project root directory")
    # --url 可以覆盖配置文件里的 download_url，方便临时换下载地址。
    parser.add_argument("--url", default=None, help="Override data.download_url from config")
    args = parser.parse_args()

    # 加载配置，决定保存到哪里、从哪里下载。
    cfg = load_config(args.root)
    url = args.url or cfg["data"].get("download_url", "")
    target = Path(cfg["paths"]["data_raw"]) / cfg["data"]["raw_filename"]

    # 如果原始文件已经存在，就不重复下载，避免覆盖已有数据。
    if target.exists():
        print(f"Raw file already exists: {target}")
        return

    # 没有下载地址时，不报错退出，而是告诉用户如何手动准备数据或生成 demo 数据。
    if not url:
        print(
            "No download_url configured. Please place the dataset manually at:\n"
            f"  {target}\n"
            "Expected columns (no header): user_id,item_id,category_id,behavior,timestamp\n"
            "Alternatively run: python scripts/make_demo_data.py"
        )
        return

    # 正式下载 → 校验格式 → 打印完成信息。
    print(f"Downloading {url} -> {target}")
    download(url, target)
    verify(target)
    print(f"Done: {target}")


if __name__ == "__main__":
    main()
