import re
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def find_project_root(start_path: Path) -> Path:
    """从当前脚本位置向上查找项目根目录（优先同时包含 Activity/ 与 doc/ 的目录）。"""
    start_dir = start_path if start_path.is_dir() else start_path.parent
    for candidate in [start_dir, *start_dir.parents]:
        if (candidate / "Activity").exists() and (candidate / "doc").exists():
            return candidate
    for candidate in [start_dir, *start_dir.parents]:
        if (candidate / "Activity").exists():
            return candidate
    return start_dir


EXPLICIT_X_VARIABLES: Dict[str, str] = {
    "Container docking": "Vehicle Type",
    "Container departing": "Vehicle Type",
    "Unstuff palletized container (20'). Single stack (Pallet-in)": "Cargo Type",
    "Unstuff palletized container (40'). Single stack (Pallet-in)": "Cargo Type",
    "Manually unstuff Loose container (40') (Loose carton)": "Contractor Number",
    "Labelling for Pallet-in": "Staff Number",
    "Tally for Loose carton": "Staff Number",
    "Wrapping for Loose carton": "Cargo Type",
    "Processing Damage Cargo": "Staff Number",
    "Forklift empty travel (without pallet)": "Sample Index",
    "Forklift travel with pallet loaded": "Sample Index",
    "Pallet Jack empty travel (without pallet)": "Sample Index",
    "Pallet Jack travel with pallet loaded": "Sample Index",
    "Reach Truck empty travel (without pallet)": "Sample Index",
    "Reach Truck travel with pallet loaded": "Sample Index",
    "Reach Truck turning time": "Sample Index",
    "Scan Duration": "Sample Index",
    "Tally After picking": "Sample Index",
    "Putaway pallet to storage location (Tier 1), inner rack": "Cargo Type",
    "Putaway pallet to storage location (Tier 1), outer rack": "Cargo Type",
    "Putaway pallet to storage location (Tier 2), inner rack": "Cargo Type",
    "Putaway pallet to storage location (Tier 2), outer rack": "Cargo Type",
    "Putaway pallet to storage location (Tier 3), inner rack": "Cargo Type",
    "Putaway pallet to storage location (Tier 3), outer rack": "Cargo Type",
    "Putaway pallet to storage location (Tier 4), inner rack": "Cargo Type",
    "Putaway pallet to storage location (Tier 4), outer rack": "Cargo Type",
    "Picking pallet from sfromrage location (Tier 1), inner rack": "Cargo Type",
    "Picking pallet from sfromrage location (Tier 1), outer rack": "Cargo Type",
    "Picking pallet from sfromrage location (Tier 2), inner rack": "Cargo Type",
    "Picking pallet from sfromrage location (Tier 2), outer rack": "Cargo Type",
    "Picking pallet from sfromrage location (Tier 3), inner rack": "Cargo Type",
    "Picking pallet from sfromrage location (Tier 3), outer rack": "Cargo Type",
    "Picking pallet from sfromrage location (Tier 4), inner rack": "Cargo Type",
    "Picking pallet from sfromrage location (Tier 4), outer rack": "Cargo Type",
    "Unwrapping pallet to pick cartons": "Cargo Type",
    "Tally Pallet-out for NKF order": "Staff Number",
    "Loading NKF pallet to outbound truck at parking lot (outside the warehouse)": "Sample Index",
    "Loading NKF pallet to truck (at loading bay)": "Sample Index",
    "Loading ad hoc pallet to truck (at loading bay)": "Sample Index",
    "Loading export pallet to outbound container (at loading bay)": "Container Size (20 / 40)",
    "Unwrapping pallet": "Contractor Number",
}

NUMERIC_X_VARIABLE_NAMES = {
    "distance",
    "sample index",
    "staff number",
    "contractor number",
    "carton number",
    "loose item number",
    "outbound pallet number",
    "cargo number",
    "number of item type",
    "item number",
    "tier number",
    "container size (20 / 40)",
}

MANUAL_NON_OUTLIER_RULES: Dict[str, List[Dict[str, object]]] = {
    "Labelling for Pallet-in": [{"x": 1.0, "duration": 50.0}],
    "Tally for Loose carton": [{"x": 2.0, "duration": 19.31}],
    "Putaway pallet to storage location (Tier 2), outer rack": [{"x": "△", "duration": 61.0}],
    "Unwrapping pallet": [{"x": 1.0, "duration": 38.03}],
}


def get_explicit_x_variable(activity_name: str) -> Optional[str]:
    """根据活动名称返回用户指定的自变量；未指定则返回 None。"""
    normalized_name = re.sub(r"^\d+_", "", activity_name).strip()
    return EXPLICIT_X_VARIABLES.get(normalized_name)


def is_numeric_x_variable(x_name: str) -> bool:
    """判断指定自变量是否按数值型处理。"""
    return x_name.strip().lower() in NUMERIC_X_VARIABLE_NAMES


def parse_duration_seconds(value) -> Optional[float]:
    """将时长字段解析为秒数，支持 mm"ss、mm:ss、纯秒数等混合格式。"""
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None

    normalized = text.replace("’", "'").replace("“", '"').replace("”", '"')
    mm_ss = re.match(r"^\s*(\d+)\s*[:'\"m]\s*(\d+(?:\.\d+)?)\s*s?\s*$", normalized, flags=re.IGNORECASE)
    if mm_ss:
        minutes = float(mm_ss.group(1))
        seconds = float(mm_ss.group(2))
        return minutes * 60 + seconds

    num = re.match(r"^\d+(?:\.\d+)?$", normalized)
    if num:
        return float(normalized)
    return None


def parse_generic_value(value):
    """尝试把单元格解析为数值，失败时保留去空格后的字符串。"""
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    maybe_num = parse_duration_seconds(text)
    if maybe_num is not None and re.match(r"^\d+(?:\.\d+)?$", text):
        return maybe_num
    try:
        return float(text)
    except Exception:
        return text


def find_speed_row(df_raw: pd.DataFrame) -> Optional[int]:
    """定位 Speed 行索引。"""
    if df_raw.empty:
        return None
    for i in range(df_raw.shape[0]):
        first_cell = str(df_raw.iat[i, 0]).strip().lower() if df_raw.shape[1] > 0 else ""
        if "speed" in first_cell:
            return i
    return None


def find_duration_row(df_raw: pd.DataFrame) -> Optional[int]:
    """定位 Duration 行索引，兼容 Duraion 等拼写。"""
    if df_raw.empty:
        return None
    for i in range(df_raw.shape[0]):
        first_cell = str(df_raw.iat[i, 0]).strip().lower() if df_raw.shape[1] > 0 else ""
        if "duration" in first_cell or "duraion" in first_cell:
            return i
    return None


def collect_candidate_rows(df_raw: pd.DataFrame, duration_row_idx: int) -> List[Dict]:
    """收集可作为自变量的行，并给出基础质量指标用于后续自动选择。"""
    candidates = []
    n_cols = df_raw.shape[1]
    for i in range(df_raw.shape[0]):
        if i == duration_row_idx:
            continue

        row_name = str(df_raw.iat[i, 0]).strip() if n_cols > 0 else f"feature_{i}"
        raw_values = df_raw.iloc[i, 1:].tolist()
        values = [parse_generic_value(v) for v in raw_values]

        valid_pairs = [(idx + 1, v) for idx, v in enumerate(values) if v is not None]
        if len(valid_pairs) < 3:
            continue

        non_null_values = [v for _, v in valid_pairs]
        numeric_count = sum(isinstance(v, (int, float, np.number)) for v in non_null_values)
        unique_count = len(set(non_null_values))
        numeric_ratio = numeric_count / len(non_null_values)

        candidates.append(
            {
                "row_idx": i,
                "name": row_name if row_name else f"feature_{i}",
                "values": values,
                "numeric_ratio": numeric_ratio,
                "unique_count": unique_count,
                "valid_count": len(non_null_values),
            }
        )
    return candidates


def choose_x_variable(candidates: List[Dict], duration_count: int) -> Dict:
    """自动选择最合适自变量：优先信息量高的数值行，否则类别行，否则样本序号。"""
    if not candidates:
        return {"name": "Sample Index", "values": list(range(1, duration_count + 1)), "is_numeric": True}

    keyword_priority = ["contractor", "staff", "distance", "speed", "carton", "cargo", "item", "tier", "type", "number"]

    def score(item: Dict) -> Tuple[int, int, int, int]:
        name_l = item["name"].lower()
        keyword_hit = sum(1 for k in keyword_priority if k in name_l)
        numeric_bonus = 1 if item["numeric_ratio"] >= 0.8 else 0
        return (numeric_bonus, keyword_hit, item["unique_count"], item["valid_count"])

    candidates_sorted = sorted(candidates, key=score, reverse=True)
    chosen = candidates_sorted[0]
    return {
        "name": chosen["name"],
        "values": chosen["values"],
        "is_numeric": chosen["numeric_ratio"] >= 0.8,
    }


def calc_iqr_stats(duration_values: List[float]) -> Dict[str, Optional[float]]:
    """计算 IQR 统计量，返回 Q1/Q3/IQR/上下界。"""
    arr = np.array(duration_values, dtype=float)
    if len(arr) < 4:
        return {"q1": None, "q3": None, "iqr": None, "lower": None, "upper": None}
    q1 = np.percentile(arr, 25)
    q3 = np.percentile(arr, 75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "lower": float(lower), "upper": float(upper)}


def detect_duration_outliers(duration_values: List[float], iqr_stats: Dict[str, Optional[float]]) -> List[int]:
    """使用 IQR 规则检测因变量异常值，返回异常样本索引（从 1 开始）。"""
    arr = np.array(duration_values, dtype=float)
    if len(arr) < 4:
        return []
    if iqr_stats["iqr"] is None:
        return []
    if float(iqr_stats["iqr"]) == 0:
        return []
    lower = float(iqr_stats["lower"])
    upper = float(iqr_stats["upper"])
    outlier_idx = [i + 1 for i, v in enumerate(arr) if v < lower or v > upper]
    return outlier_idx


def should_use_grouped_iqr(x_name: str, x_is_numeric: bool, aligned_rows: List[Tuple[int, object, float]]) -> bool:
    """判断是否应按自变量分组做 IQR 异常值检测。"""
    if not aligned_rows:
        return False
    if not x_is_numeric:
        return True
    x_name_l = x_name.strip().lower()
    if any(k in x_name_l for k in ["number", "type", "size", "tier"]):
        return True
    xs = [r[1] for r in aligned_rows]
    if len(set(xs)) > 12:
        return False
    numeric_int_like = True
    for x in xs:
        if not isinstance(x, (int, float, np.number)):
            numeric_int_like = False
            break
        if not float(x).is_integer():
            numeric_int_like = False
            break
    return numeric_int_like


def calc_group_iqr_stats(aligned_rows: List[Tuple[int, object, float]]) -> Dict[str, Dict[str, Optional[float]]]:
    """按自变量分组计算 IQR 统计。"""
    groups: Dict[str, List[float]] = {}
    for _, x_val, y_val in aligned_rows:
        key = str(x_val)
        groups.setdefault(key, []).append(float(y_val))
    stats_map: Dict[str, Dict[str, Optional[float]]] = {}
    for key, values in groups.items():
        stats_map[key] = calc_iqr_stats(values)
    return stats_map


def detect_group_outliers(
    aligned_rows: List[Tuple[int, object, float]],
    group_iqr_stats: Dict[str, Dict[str, Optional[float]]],
) -> List[int]:
    """按自变量分组的 IQR 规则检测异常值，返回样本索引。"""
    outlier_indices: List[int] = []
    for sample_idx, x_val, y_val in aligned_rows:
        key = str(x_val)
        stats = group_iqr_stats.get(key)
        if not stats or stats["iqr"] is None:
            continue
        if float(stats["iqr"]) == 0:
            continue
        lower = float(stats["lower"])
        upper = float(stats["upper"])
        if y_val < lower or y_val > upper:
            outlier_indices.append(sample_idx)
    return sorted(set(outlier_indices))


def _calc_aicc_from_residuals(residuals: np.ndarray, n_params: int) -> float:
    """根据残差与参数个数计算 AICc，用于不同回归模型复杂度对比。"""
    n = len(residuals)
    if n <= n_params + 1:
        return float("inf")
    rss = float(np.sum(np.square(residuals)))
    if rss <= 1e-12:
        rss = 1e-12
    aic = n * np.log(rss / n) + 2 * n_params
    correction = (2 * n_params * (n_params + 1)) / (n - n_params - 1)
    return float(aic + correction)


def _fit_best_distance_model(
    xs: np.ndarray, ys: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """在候选模型中自动选择最佳 Distance 回归模型并返回预测值与残差。"""
    candidates: List[Dict[str, object]] = []

    slope, intercept = np.polyfit(xs, ys, 1)
    yhat_linear = slope * xs + intercept
    res_linear = ys - yhat_linear
    candidates.append(
        {
            "model": "线性",
            "params_count": 2,
            "yhat": yhat_linear,
            "residuals": res_linear,
            "detail": f"y={slope:.4f}*x+{intercept:.2f}",
        }
    )

    quad2, quad1, quad0 = np.polyfit(xs, ys, 2)
    yhat_quad = quad2 * xs * xs + quad1 * xs + quad0
    res_quad = ys - yhat_quad
    candidates.append(
        {
            "model": "二次",
            "params_count": 3,
            "yhat": yhat_quad,
            "residuals": res_quad,
            "detail": f"y={quad2:.6f}*x^2+{quad1:.4f}*x+{quad0:.2f}",
        }
    )

    unique_x = np.unique(xs)
    if len(unique_x) >= 6:
        knot_candidates = np.quantile(unique_x, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        best_piecewise = None
        for knot in knot_candidates:
            left_count = int(np.sum(xs <= knot))
            right_count = int(np.sum(xs > knot))
            if left_count < 4 or right_count < 4:
                continue
            hinge = np.maximum(0.0, xs - knot)
            design = np.column_stack([np.ones_like(xs), xs, hinge])
            beta, *_ = np.linalg.lstsq(design, ys, rcond=None)
            yhat_pw = design @ beta
            res_pw = ys - yhat_pw
            aicc_pw = _calc_aicc_from_residuals(res_pw, 4)
            if best_piecewise is None or aicc_pw < best_piecewise["aicc"]:
                best_piecewise = {
                    "model": "分段线性",
                    "params_count": 4,
                    "knot": float(knot),
                    "yhat": yhat_pw,
                    "residuals": res_pw,
                    "aicc": aicc_pw,
                    "detail": f"knot={knot:.2f}, y={beta[0]:.2f}+{beta[1]:.4f}*x+{beta[2]:.4f}*max(0,x-k)",
                }
        if best_piecewise is not None:
            candidates.append(best_piecewise)

    for candidate in candidates:
        if "aicc" not in candidate:
            candidate["aicc"] = _calc_aicc_from_residuals(candidate["residuals"], int(candidate["params_count"]))

    best = min(candidates, key=lambda item: float(item["aicc"]))
    return best["yhat"], best["residuals"], best


def detect_distance_residual_outliers(
    aligned_rows: List[Tuple[int, object, float]]
) -> Tuple[List[int], Optional[Dict[str, object]]]:
    """对 Distance 自变量使用“自适应回归 + 残差阈值”检测异常值。"""
    if len(aligned_rows) < 5:
        return [], None
    xs = np.array([float(r[1]) for r in aligned_rows], dtype=float)
    ys = np.array([float(r[2]) for r in aligned_rows], dtype=float)
    if len(set(xs.tolist())) < 3:
        return [], None

    _, residuals, model_info = _fit_best_distance_model(xs, ys)

    median_res = float(np.median(residuals))
    abs_dev = np.abs(residuals - median_res)
    mad = float(np.median(abs_dev))
    robust_sigma = 1.4826 * mad

    if robust_sigma > 1e-9:
        threshold = 3.0 * robust_sigma
        outlier_indices = [
            aligned_rows[i][0] for i, rv in enumerate(residuals) if abs(float(rv) - median_res) > threshold
        ]
        return sorted(set(outlier_indices)), {
            "model": str(model_info["model"]),
            "model_detail": str(model_info["detail"]),
            "aicc": float(model_info["aicc"]),
            "median_residual": median_res,
            "mad": mad,
            "robust_sigma": float(robust_sigma),
            "threshold": float(threshold),
            "fallback_iqr": 0.0,
        }

    residual_stats = calc_iqr_stats(residuals.tolist())
    if residual_stats["iqr"] is None or float(residual_stats["iqr"]) == 0:
        return [], {
            "model": str(model_info["model"]),
            "model_detail": str(model_info["detail"]),
            "aicc": float(model_info["aicc"]),
            "median_residual": median_res,
            "mad": mad,
            "robust_sigma": float(robust_sigma),
            "threshold": 0.0,
            "fallback_iqr": 1.0,
            "residual_lower": float(residual_stats["lower"]) if residual_stats["lower"] is not None else 0.0,
            "residual_upper": float(residual_stats["upper"]) if residual_stats["upper"] is not None else 0.0,
        }

    lower = float(residual_stats["lower"])
    upper = float(residual_stats["upper"])
    outlier_indices = [aligned_rows[i][0] for i, rv in enumerate(residuals) if float(rv) < lower or float(rv) > upper]
    return sorted(set(outlier_indices)), {
        "model": str(model_info["model"]),
        "model_detail": str(model_info["detail"]),
        "aicc": float(model_info["aicc"]),
        "median_residual": median_res,
        "mad": mad,
        "robust_sigma": float(robust_sigma),
        "threshold": 0.0,
        "fallback_iqr": 1.0,
        "residual_lower": lower,
        "residual_upper": upper,
    }


def _value_matches(target: object, actual: object, tolerance: float = 1e-2) -> bool:
    """判断规则值与样本值是否匹配（兼容数值和字符串）。"""
    try:
        target_f = float(target)
        actual_f = float(actual)
        return abs(target_f - actual_f) <= tolerance
    except Exception:
        return str(target).strip() == str(actual).strip()


def apply_manual_non_outlier_rules(
    activity_name: str,
    aligned_rows: List[Tuple[int, object, float]],
    outlier_indices: List[int],
) -> List[int]:
    """应用人工豁免规则，将指定点从异常值中移除。"""
    normalized_name = re.sub(r"^\d+_", "", activity_name).strip()
    rules = MANUAL_NON_OUTLIER_RULES.get(normalized_name, [])
    if not rules or not outlier_indices:
        return outlier_indices

    outlier_set = set(outlier_indices)
    keep_set = set()
    for sample_idx, x_val, y_val in aligned_rows:
        if sample_idx not in outlier_set:
            continue
        for rule in rules:
            if _value_matches(rule["x"], x_val) and _value_matches(rule["duration"], y_val):
                keep_set.add(sample_idx)
                break
    return sorted(outlier_set - keep_set)


def build_aligned_xy(duration_values: List[Optional[float]], x_values: List, x_is_numeric: bool):
    """按同一列位置对齐 x/y 并过滤空值，返回可绘图的样本。"""
    n = min(len(duration_values), len(x_values))
    rows = []
    for idx in range(n):
        y = duration_values[idx]
        x = x_values[idx]
        if y is None or x is None:
            continue
        rows.append((idx + 1, x, y))
    if x_is_numeric:
        filtered = []
        for sample_idx, x, y in rows:
            if isinstance(x, (int, float, np.number)):
                filtered.append((sample_idx, float(x), float(y)))
        return filtered
    return [(sample_idx, str(x), float(y)) for sample_idx, x, y in rows]


def find_distance_values(df_raw: pd.DataFrame) -> Optional[List]:
    """查找 Distance 行并返回对应数据列值（不含首列标签）。"""
    if df_raw.empty or df_raw.shape[1] < 2:
        return None
    for i in range(df_raw.shape[0]):
        first_cell = str(df_raw.iat[i, 0]).strip().lower()
        if "distance" in first_cell:
            return df_raw.iloc[i, 1:].tolist()
    return None


def find_row_values_by_keywords(df_raw: pd.DataFrame, keywords: List[str]) -> Optional[List]:
    """按关键词匹配首列字段名并返回对应行的数据列值（不含首列标签）。"""
    if df_raw.empty or df_raw.shape[1] < 2:
        return None
    for i in range(df_raw.shape[0]):
        first_cell = str(df_raw.iat[i, 0]).strip().lower()
        if any(k in first_cell for k in keywords):
            return df_raw.iloc[i, 1:].tolist()
    return None


def find_row_index_by_keywords(df_raw: pd.DataFrame, keywords: List[str]) -> Optional[int]:
    """按关键词匹配首列字段名并返回行索引。"""
    if df_raw.empty or df_raw.shape[1] < 1:
        return None
    for i in range(df_raw.shape[0]):
        first_cell = str(df_raw.iat[i, 0]).strip().lower()
        if any(k in first_cell for k in keywords):
            return i
    return None


def find_category_row(df_raw: pd.DataFrame, skip_row_indices: List[int]) -> Optional[Tuple[str, List[str]]]:
    """查找可用于分色的分类行，并返回行名与分类值列表。"""
    if df_raw.empty or df_raw.shape[1] < 2:
        return None

    keywords = ["type", "category", "vehicle", "cargo", "order", "tier"]
    candidates = []
    for i in range(df_raw.shape[0]):
        if i in skip_row_indices:
            continue

        row_name = str(df_raw.iat[i, 0]).strip()
        raw_values = df_raw.iloc[i, 1:].tolist()
        values = [str(v).strip() for v in raw_values if pd.notna(v) and str(v).strip() != ""]
        if len(values) < 2:
            continue

        unique_values = sorted(set(values))
        if len(unique_values) < 2 or len(unique_values) > 12:
            continue

        row_name_l = row_name.lower()
        keyword_hit = any(k in row_name_l for k in keywords)
        candidates.append((keyword_hit, len(unique_values), row_name, [str(v).strip() if pd.notna(v) else "" for v in raw_values]))

    if not candidates:
        return None

    # 优先选择包含关键词的分类字段，其次选择类别更少（更清晰）的字段
    candidates.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    _, _, name, values = candidates[0]
    return name if name else "Category", values


def normalize_category_label(value: str) -> str:
    """标准化分类标签，将 20.0/40.0 等整数型小数归并为 20/40。"""
    text = str(value).strip()
    if text == "":
        return "Unknown"
    try:
        num = float(text)
        if np.isfinite(num) and num.is_integer():
            return str(int(num))
    except Exception:
        pass
    return text


def is_sample_index_axis(x_name: str) -> bool:
    """判断当前横轴是否为 Sample Index。"""
    return x_name.strip().lower() == "sample index"


def draw_scatter(activity_name: str, x_name: str, y_name: str, rows: List[Tuple], x_is_numeric: bool, output_path: Path):
    """根据自变量类型绘制散点图并保存。"""
    plt.figure(figsize=(8, 5))
    if is_sample_index_axis(x_name):
        ys = [r[2] for r in rows]
        xs = [1.0] * len(ys)
        plt.scatter(xs, ys, alpha=0.75, s=35)
        plt.xticks([1.0], ["Sample Index"])
        plt.xlim(0.9, 1.1)
    elif x_is_numeric:
        xs = [r[1] for r in rows]
        ys = [r[2] for r in rows]
        plt.scatter(xs, ys, alpha=0.75, s=35)
    else:
        categories = sorted({r[1] for r in rows})
        mapping = {c: i + 1 for i, c in enumerate(categories)}
        xs = [mapping[r[1]] for r in rows]
        ys = [r[2] for r in rows]
        if len(categories) > 1:
            jitter = (np.arange(len(xs)) % 7 - 3) * 0.03
            xs = [x + float(j) for x, j in zip(xs, jitter)]
        plt.scatter(xs, ys, alpha=0.75, s=35)
        plt.xticks(list(mapping.values()), list(mapping.keys()), rotation=20)

    plt.xlabel(x_name)
    plt.ylabel(f"{y_name}")
    plt.title(f"{activity_name} - {y_name} Scatter")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def draw_scatter_with_category(
    activity_name: str,
    x_name: str,
    y_name: str,
    rows: List[Tuple[int, float, float, str]],
    output_path: Path,
):
    """绘制带分类分色的散点图，并返回颜色映射与每类样本数。"""
    color_map = {}
    categories = sorted({r[3] for r in rows})
    activity_l = activity_name.lower()

    if {"truck", "container"}.issubset({c.lower() for c in categories}):
        for c in categories:
            if c.lower() == "truck":
                color_map[c] = "#1f77b4"  # 蓝
            elif c.lower() == "container":
                color_map[c] = "#2ca02c"  # 绿
            else:
                color_map[c] = "#7f7f7f"
    else:
        palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]
        for idx, c in enumerate(categories):
            color_map[c] = palette[idx % len(palette)]

    plt.figure(figsize=(8, 5))
    count_map = {}
    for cat in categories:
        sub = [r for r in rows if r[3] == cat]
        if is_sample_index_axis(x_name):
            xs = [1.0] * len(sub)
        else:
            xs = [r[1] for r in sub]
        ys = [r[2] for r in sub]
        plt.scatter(xs, ys, alpha=0.8, s=35, color=color_map[cat], label=cat)
        count_map[cat] = len(sub)

    if is_sample_index_axis(x_name):
        plt.xticks([1.0], ["Sample Index"])
        plt.xlim(0.9, 1.1)

    plt.xlabel(x_name)
    plt.ylabel(f"{y_name}")
    plt.title(f"{activity_name} - {y_name} Scatter")
    plt.grid(alpha=0.25)
    plt.legend(title="Category")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return color_map, count_map


def draw_duration_only_scatter(activity_name: str, y_name: str, duration_values: List[float], output_path: Path):
    """绘制仅基于因变量的一维散点图（x 为样本序号，y 为因变量数值）。"""
    xs = [1.0] * len(duration_values)
    ys = [float(v) for v in duration_values]
    plt.figure(figsize=(8, 5))
    plt.scatter(xs, ys, alpha=0.8, s=35, color="#4E79A7")
    plt.xticks([1.0], ["Sample Index"])
    plt.xlim(0.9, 1.1)
    plt.xlabel("Sample Index")
    plt.ylabel(f"{y_name}")
    plt.title(f"{activity_name} - {y_name} Scatter")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def write_summary_txt(
    txt_path: Path,
    x_name: str,
    x_note: str,
    y_name: str,
    total_points: int,
    plotted_points: int,
    outlier_indices: List[int],
    aligned_rows: List[Tuple],
    iqr_stats: Dict[str, Optional[float]],
    outlier_method: str,
    group_iqr_stats: Optional[Dict[str, Dict[str, Optional[float]]]] = None,
    residual_stats: Optional[Dict[str, object]] = None,
    category_name: Optional[str] = None,
    color_map: Optional[Dict[str, str]] = None,
    category_count_map: Optional[Dict[str, int]] = None,
):
    """输出每个活动的图表说明与异常值检测结果。"""
    lines = [
        f"自变量: {x_name}",
        f"自变量说明: {x_note}",
        f"因变量: {y_name}",
        f"总样本数({y_name}可解析): {total_points}",
        f"用于绘图样本数: {plotted_points}",
    ]

    if category_name and color_map:
        lines.append(f"分类字段: {category_name}")
        lines.append("颜色映射:")
        for cat, color in color_map.items():
            lines.append(f"- {cat}: {color}")
        if category_count_map:
            lines.append("分类样本数:")
            for cat, n in category_count_map.items():
                lines.append(f"- {cat}: {n}")
    else:
        lines.append("分类字段: 无（未检测到可用分类字段，散点统一颜色）")

    lines.append(f"异常值判定策略: {outlier_method}")
    if outlier_method == "分组IQR（按自变量分组）":
        lines.append("IQR统计: 按自变量分组计算（每组独立Q1/Q3/IQR与上下界）")
        if group_iqr_stats:
            for key in sorted(group_iqr_stats.keys()):
                stats = group_iqr_stats[key]
                if stats["iqr"] is None:
                    lines.append(f"- x={key}: 样本数不足4，未计算IQR")
                else:
                    lines.append(
                        f"- x={key}: Q1={stats['q1']:.2f}, Q3={stats['q3']:.2f}, "
                        f"IQR={stats['iqr']:.2f}, 下界={stats['lower']:.2f}, 上界={stats['upper']:.2f}"
                    )
    elif outlier_method == "回归残差（Distance）":
        if residual_stats:
            lines.append(
                f"回归统计: 模型={residual_stats['model']} (AICc={float(residual_stats['aicc']):.2f}), "
                f"{residual_stats['model_detail']}, median_residual={float(residual_stats['median_residual']):.2f}"
            )
            if float(residual_stats.get("fallback_iqr", 0.0)) == 1.0:
                lines.append(
                    f"残差阈值: 使用残差IQR下界={float(residual_stats['residual_lower']):.2f}, "
                    f"上界={float(residual_stats['residual_upper']):.2f}"
                )
            else:
                lines.append(
                    f"残差阈值: MAD={float(residual_stats['mad']):.2f}, "
                    f"robust_sigma={float(residual_stats['robust_sigma']):.2f}, "
                    f"阈值=±{float(residual_stats['threshold']):.2f}"
                )
    elif iqr_stats["iqr"] is None:
        lines.append("IQR统计: 样本数不足4，未计算Q1/Q3/IQR与上下界")
    else:
        lines.append(
            "IQR统计: "
            f"Q1={iqr_stats['q1']:.2f}, "
            f"Q3={iqr_stats['q3']:.2f}, "
            f"IQR={iqr_stats['iqr']:.2f}, "
            f"下界={iqr_stats['lower']:.2f}, "
            f"上界={iqr_stats['upper']:.2f}"
        )

    if not outlier_indices:
        lines.append(f"异常值: 无（基于{outlier_method}）")
    else:
        lines.append(f"异常值: 有，共 {len(outlier_indices)} 个（基于{outlier_method}）")
        lines.append("异常样本明细（样本序号, x值, duration秒）:")
        outlier_set = set(outlier_indices)
        for sample_idx, x_val, y_val in aligned_rows:
            if sample_idx in outlier_set:
                lines.append(f"- ({sample_idx}, {x_val}, {y_val:.2f})")

    txt_path.write_text("\n".join(lines), encoding="utf-8")


def process_single_excel(excel_path: Path):
    """处理单个活动 Excel：自动选自变量、生成散点图和说明文本。"""
    df_raw = pd.read_excel(excel_path, sheet_name=0, header=None)
    speed_row_idx = find_speed_row(df_raw)
    if speed_row_idx is not None:
        y_name = "Speed"
        y_row_idx = speed_row_idx
        y_raw = df_raw.iloc[y_row_idx, 1:].tolist()
        y_full = [parse_generic_value(v) for v in y_raw]
        y_full = [float(v) if isinstance(v, (int, float, np.number)) else None for v in y_full]
    else:
        duration_row_idx = find_duration_row(df_raw)
        if duration_row_idx is None:
            raise ValueError("未找到 Speed 或 Duration 行")
        y_name = "Duration"
        y_row_idx = duration_row_idx
        y_raw = df_raw.iloc[y_row_idx, 1:].tolist()
        y_full = [parse_duration_seconds(v) for v in y_raw]

    y_values_valid = [v for v in y_full if v is not None]
    if len(y_values_valid) < 1:
        raise ValueError(f"未找到可用 {y_name} 数据")

    activity_name = excel_path.parent.name
    explicit_x_name = get_explicit_x_variable(activity_name)
    explicit_row_idx = None
    explicit_raw = None
    if explicit_x_name and explicit_x_name.strip().lower() != "sample index":
        explicit_key = explicit_x_name.strip().lower()
        explicit_raw = find_row_values_by_keywords(df_raw, [explicit_key])
        explicit_row_idx = find_row_index_by_keywords(df_raw, [explicit_key])

    category_info = find_category_row(df_raw, skip_row_indices=[y_row_idx])

    x_is_numeric = True
    if explicit_x_name:
        if explicit_x_name.strip().lower() == "sample index":
            fallback_x = list(range(1, len(y_full) + 1))
            aligned = build_aligned_xy(y_full, fallback_x, True)
            x_name = "Sample Index"
            x_note = "按要求使用 Sample Index 作为自变量。"
            x_is_numeric = True
        elif explicit_raw is not None:
            explicit_values = [parse_generic_value(v) for v in explicit_raw]
            x_is_numeric = is_numeric_x_variable(explicit_x_name)
            aligned = build_aligned_xy(y_full, explicit_values, x_is_numeric)
            x_name = explicit_x_name
            x_note = f"按要求使用 {explicit_x_name} 作为自变量。"
        else:
            raise ValueError(f"未找到指定自变量行: {explicit_x_name}")
    else:
        fallback_x = list(range(1, len(y_full) + 1))
        aligned = build_aligned_xy(y_full, fallback_x, True)
        x_name = "Sample Index"
        x_note = "该表无显式自变量，回退为样本序号。"
        x_is_numeric = True

    if len(aligned) < 1:
        raise ValueError("对齐后无可绘图样本")

    category_name = None
    color_map = None
    category_count_map = None
    aligned_for_txt = aligned
    if category_info is not None:
        category_name, category_values_raw = category_info
        category_values = [normalize_category_label(v) if v is not None else "Unknown" for v in category_values_raw]
        n = min(len(aligned), len(category_values))
        aligned_cat = []
        for i in range(n):
            sample_idx, x_val, y_val = aligned[i]
            cat = category_values[sample_idx - 1] if sample_idx - 1 < len(category_values) else "Unknown"
            aligned_cat.append((sample_idx, x_val, y_val, cat))
        if aligned_cat:
            aligned_for_txt = [(r[0], f"{r[1]} | {r[3]}", r[2]) for r in aligned_cat]

    activity_dir = excel_path.parent
    activity_name = activity_dir.name
    plot_file = activity_dir / f"{activity_name}_scatter.png"
    txt_file = activity_dir / "plot_summary.txt"

    if category_info is not None and len(aligned_cat) > 0:
        color_map, category_count_map = draw_scatter_with_category(activity_name, x_name, y_name, aligned_cat, plot_file)
    else:
        draw_scatter(activity_name, x_name, y_name, aligned, x_is_numeric, plot_file)
    y_values = [r[2] for r in aligned]
    iqr_stats = calc_iqr_stats(y_values)
    outliers = detect_duration_outliers(y_values, iqr_stats)
    outlier_method = "全局IQR"
    group_iqr_stats = None
    residual_stats = None
    if should_use_grouped_iqr(x_name, x_is_numeric, aligned):
        group_iqr_stats = calc_group_iqr_stats(aligned)
        group_outliers = detect_group_outliers(aligned, group_iqr_stats)
        has_effective_group = any(
            (stats.get("iqr") is not None and float(stats.get("iqr")) != 0) for stats in group_iqr_stats.values()
        )
        if has_effective_group:
            outliers = group_outliers
            outlier_method = "分组IQR（按自变量分组）"
    outliers = apply_manual_non_outlier_rules(activity_name, aligned, outliers)
    write_summary_txt(
        txt_file,
        x_name=x_name,
        x_note=x_note,
        y_name=y_name,
        total_points=len(y_values_valid),
        plotted_points=len(aligned),
        outlier_indices=outliers,
        aligned_rows=aligned_for_txt,
        iqr_stats=iqr_stats,
        outlier_method=outlier_method,
        group_iqr_stats=group_iqr_stats,
        residual_stats=residual_stats,
        category_name=category_name,
        color_map=color_map,
        category_count_map=category_count_map,
    )

    return {
        "activity": activity_name,
        "x_variable": x_name,
        "y_variable": y_name,
        "total_duration_points": len(y_values_valid),
        "plotted_points": len(aligned),
        "outlier_count": len(outliers),
        "outlier_indices": ",".join(str(i) for i in outliers) if outliers else "",
        "plot_file": str(plot_file),
        "summary_file": str(txt_file),
    }


def write_overall_summary_excel(summary_path: Path, results: List[Dict], failed: List[Tuple[str, str]]):
    """将所有活动的处理结果汇总到总览 Excel，便于统一筛选与比较。"""
    success_df = pd.DataFrame(results).sort_values(by=["activity"]).reset_index(drop=True)
    failed_df = pd.DataFrame(failed, columns=["activity", "reason"]).sort_values(by=["activity"]).reset_index(drop=True)

    with pd.ExcelWriter(summary_path, engine="openpyxl") as writer:
        success_df.to_excel(writer, index=False, sheet_name="success_summary")
        failed_df.to_excel(writer, index=False, sheet_name="failed_summary")
    return summary_path


def main():
    """批量处理所有活动目录中的 Excel 并输出执行摘要。"""
    script_dir = Path(__file__).resolve().parent
    project_root = find_project_root(Path(__file__).resolve())
    activity_root = project_root / "Activity"
    scan_root = activity_root if activity_root.exists() else script_dir
    excel_files = sorted([p for p in scan_root.glob("*/*.xlsx") if not p.name.startswith("~$")])

    results = []
    failed = []
    for excel in excel_files:
        try:
            results.append(process_single_excel(excel))
        except Exception as error:
            failed.append((excel.parent.name, str(error)))

    write_summary_excel = os.getenv("SCATTER_WRITE_SUMMARY_EXCEL", "").strip() in {"1", "true", "True", "yes", "Yes"}
    summary_path = None
    if write_summary_excel:
        doc_dir = project_root / "doc"
        summary_path = (
            (doc_dir / "summary_all_activities.xlsx") if doc_dir.exists() else (project_root / "summary_all_activities.xlsx")
        )
        summary_path = write_overall_summary_excel(summary_path, results, failed)

    print(f"processed={len(results)}")
    print(f"failed={len(failed)}")
    if summary_path is not None:
        print(f"summary_excel={summary_path}")
    for item in results:
        print(
            f"{item['activity']} | x={item['x_variable']} | points={item['plotted_points']} | "
            f"outliers={item['outlier_count']} | {Path(item['plot_file']).name}, {Path(item['summary_file']).name}"
        )
    if failed:
        print("---- failed details ----")
        for activity, reason in failed:
            print(f"{activity} | {reason}")


if __name__ == "__main__":
    main()
