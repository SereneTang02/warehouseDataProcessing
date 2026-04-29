# warehouseDataProcessing

用于仓库作业时长（Duration）数据的批处理与分布建模。

## 目录结构

- `Activity/`：每个活动一个子文件夹，内含对应的 `.xlsx` 原始数据
- `generate/`：批处理脚本
  - `generate/scatter/`：散点图与异常值摘要
  - `generate/distribution/PValue/`：按 KS p-value 选择分布并输出分布相关图与摘要
  - `generate/distribution/QQ/`：QQ 输出目录占位（当前仅创建文件夹与空 txt）
  - `generate/distribution/X2/`：X2 输出目录占位（当前仅创建文件夹与空 txt）

## 环境准备（Windows）

建议使用 Python 3.10+（本项目脚本依赖 `pandas / numpy / scipy / matplotlib / openpyxl`）。

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
pip install pandas numpy scipy matplotlib openpyxl
```

## 使用方式

### 1) 生成散点图（scatter）

在项目根目录运行：

```bash
python generate\scatter\generate_activity_scatter_reports.py
```

输出（每个活动目录下）：

- `Activity/<activity>/*_scatter.png`
- `Activity/<activity>/plot_summary.txt`

说明：默认不生成总览 Excel；如需生成可设置环境变量：

```bash
set SCATTER_WRITE_SUMMARY_EXCEL=1
python generate\scatter\generate_activity_scatter_reports.py
```

### 2) 生成分布建模结果（PValue）

在项目根目录运行：

```bash
python generate\distribution\PValue\run_pvalue.py
```

输出（每个活动目录下）：

- `Activity/<activity>/PValue/`：分布相关图与 `distribution_summary.txt`
- 若存在分类字段：`Activity/<activity>/PValue/by_category/<field>/<value>/...`

模型选择规则：

- 以 KS 的 `p-value` 最大者为最优模型
- 若 p-value 并列：以 `KS_stat` 最小者为最优模型

### 3) 创建 QQ / X2 输出占位（不做计算）

```bash
python generate\distribution\QQ\run_qq.py
python generate\distribution\X2\run_x2.py
```

输出（每个活动目录下）：

- `Activity/<activity>/QQ/qq_summary.txt`（空）
- `Activity/<activity>/X2/x2_summary.txt`（空）

## 版本控制说明

仓库已包含 `.gitignore`，默认忽略 `Activity/**/PValue/`、`Activity/**/QQ/`、`Activity/**/X2/`、`*_scatter.png`、`plot_summary.txt` 等生成物，避免将结果文件推送到远端。

