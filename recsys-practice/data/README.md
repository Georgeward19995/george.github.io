# 数据目录

将天池 `UserBehavior.csv` 放到本目录：

```text
data/raw/UserBehavior.csv
```

文件格式（无表头，逗号分隔）：

```text
user_id,item_id,category_id,behavior,timestamp
```

行为类型：`pv` / `fav` / `cart` / `buy`。时间范围：2017-11-25 至 2017-12-03。

若暂无真实数据，可运行：

```powershell
python scripts/make_demo_data.py
```

生成 `data/raw/demo_UserBehavior.csv`（若真实数据存在则自动抽样）。主流程会优先使用 `UserBehavior.csv`，其次使用 demo 文件。

如需从 URL 下载，在 `configs/data.yaml` 设置 `download_url` 后运行：

```powershell
python scripts/download_userbehavior.py
```
