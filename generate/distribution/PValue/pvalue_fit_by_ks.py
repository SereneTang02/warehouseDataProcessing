import math
import re
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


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


def parse_duration_seconds(value) -> Optional[float]:
    """将时长字段解析为秒数，支持 mm'ss、mm:ss、纯秒数等混合格式。"""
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


def parse_generic_value(value) -> Optional[float]:
    """尝试把单元格解析为数值，解析失败则返回 None。"""
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except Exception:
        parsed = parse_duration_seconds(text)
        return float(parsed) if parsed is not None else None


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


def extract_y_series(df_raw: pd.DataFrame) -> Tuple[str, int, List[Optional[float]]]:
    """提取因变量序列：优先 Speed，无 Speed 时回退 Duration，并保留原列对齐。"""
    speed_row_idx = find_speed_row(df_raw)
    if speed_row_idx is not None:
        y_name = "Speed"
        y_row_idx = speed_row_idx
        y_raw = df_raw.iloc[speed_row_idx, 1:].tolist()
        y_series = [parse_generic_value(v) for v in y_raw]
    else:
        duration_row_idx = find_duration_row(df_raw)
        if duration_row_idx is None:
            raise ValueError("未找到 Speed 或 Duration 行")
        y_name = "Duration"
        y_row_idx = duration_row_idx
        y_raw = df_raw.iloc[duration_row_idx, 1:].tolist()
        y_series = [parse_duration_seconds(v) for v in y_raw]

    y_values = [float(v) for v in y_series if v is not None]
    if not y_values:
        raise ValueError(f"未找到可解析的 {y_name} 数据")
    return y_name, y_row_idx, y_series


def find_category_row(df_raw: pd.DataFrame, skip_row_indices: List[int]) -> Optional[Tuple[str, List[str]]]:
    """查找可分组的分类字段，并返回字段名和原始分类序列。"""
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

    candidates.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    _, _, name, values = candidates[0]
    return name if name else "Category", values


def normalize_category_label(value: str) -> str:
    """标准化分类标签，将空值归并为 Unknown，并规整整数小数文本。"""
    text = str(value).strip()
    if text == "":
        return "Unknown"
    try:
        number = float(text)
        if np.isfinite(number) and number.is_integer():
            return str(int(number))
    except Exception:
        pass
    return text


def sanitize_path_component(text: str) -> str:
    """将任意字符串转换为安全的文件夹名。"""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", str(text).strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = cleaned.strip("._")
    return cleaned if cleaned else "Unknown"


def calculate_basic_stats(values: np.ndarray) -> Dict[str, float]:
    """计算描述统计信息，用于摘要和标注。"""
    mean_val = float(np.mean(values))
    std_val = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    median_val = float(np.median(values))
    q10 = float(np.quantile(values, 0.10))
    q90 = float(np.quantile(values, 0.90))
    skew_val = float(stats.skew(values, bias=False)) if len(values) > 2 else 0.0
    return {
        "n": float(len(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": mean_val,
        "std": std_val,
        "median": median_val,
        "q10": q10,
        "q90": q90,
        "skewness": skew_val,
    }


def build_fitted_distribution(
    dist_name: str, values: np.ndarray
) -> Optional[Tuple[stats.rv_continuous, Tuple[float, ...], int, str]]:
    """拟合单个候选分布（loc 固定为 0），返回分布对象、参数、参数个数与可读参数说明。"""
    if dist_name == "Normal":
        mu, sigma = stats.norm.fit(values)
        if sigma <= 0:
            return None
        return stats.norm, (mu, sigma), 2, f"mu={mu:.6f}, sigma={sigma:.6f}"

    if np.min(values) <= 0:
        return None

    if dist_name == "Lognormal":
        shape, loc, scale = stats.lognorm.fit(values, floc=0)
        if shape <= 0 or scale <= 0:
            return None
        return stats.lognorm, (shape, loc, scale), 2, f"shape={shape:.6f}, loc={loc:.6f}, scale={scale:.6f}"

    if dist_name == "Gamma":
        shape, loc, scale = stats.gamma.fit(values, floc=0)
        if shape <= 0 or scale <= 0:
            return None
        return stats.gamma, (shape, loc, scale), 2, f"shape={shape:.6f}, loc={loc:.6f}, scale={scale:.6f}"

    if dist_name == "Weibull":
        c, loc, scale = stats.weibull_min.fit(values, floc=0)
        if c <= 0 or scale <= 0:
            return None
        return stats.weibull_min, (c, loc, scale), 2, f"c={c:.6f}, loc={loc:.6f}, scale={scale:.6f}"

    return None


def fit_candidate_distributions(values: np.ndarray) -> List[Dict[str, object]]:
    """拟合候选分布并计算 KS 指标，按 KS_pvalue 降序选择最优模型。"""
    candidates = ["Normal", "Lognormal", "Gamma", "Weibull"]
    fitted_results: List[Dict[str, object]] = []

    for name in candidates:
        try:
            fit_result = build_fitted_distribution(name, values)
            if fit_result is None:
                continue
            dist_obj, params, k_params, params_text = fit_result
            logpdf = dist_obj.logpdf(values, *params)
            if np.any(~np.isfinite(logpdf)):
                continue
            ks_stat, ks_pvalue = stats.kstest(values, dist_obj.cdf, args=params)
            fitted_results.append(
                {
                    "name": name,
                    "dist_obj": dist_obj,
                    "params": params,
                    "params_text": params_text,
                    "k": k_params,
                    "ks_stat": float(ks_stat),
                    "ks_pvalue": float(ks_pvalue),
                }
            )
        except Exception:
            continue

    def _sort_key(item: Dict[str, object]) -> Tuple[float, float]:
        """排序键：优先 KS_pvalue 降序，其次 KS_stat 升序（仅用于打破并列）。"""
        ks_p = item.get("ks_pvalue", float("nan"))
        try:
            ks_p_f = float(ks_p)  # type: ignore[arg-type]
        except Exception:
            ks_p_f = float("nan")
        if not np.isfinite(ks_p_f):
            ks_p_f = -1.0
        ks_stat = item.get("ks_stat", float("inf"))
        try:
            ks_stat_f = float(ks_stat)  # type: ignore[arg-type]
        except Exception:
            ks_stat_f = float("inf")
        if not np.isfinite(ks_stat_f):
            ks_stat_f = float("inf")

        return (-ks_p_f, ks_stat_f)

    fitted_results.sort(key=_sort_key)
    return fitted_results


def get_min_max_interval(values: np.ndarray) -> Tuple[float, float]:
    """获取样本的最小/最大值区间，用作后续绘图与概率计算的上下阈值。"""
    x_left = float(np.min(values))
    x_right = float(np.max(values))
    return x_left, x_right


def empirical_cdf(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """计算经验分布函数（ECDF）坐标点。"""
    sorted_vals = np.sort(values)
    n = len(sorted_vals)
    probs = np.arange(1, n + 1, dtype=float) / n
    return sorted_vals, probs


def get_plot_grid(values: np.ndarray) -> np.ndarray:
    """生成绘图横轴网格，适度扩展边界以保证曲线可读性。"""
    v_min = float(np.min(values))
    v_max = float(np.max(values))
    if v_min == v_max:
        pad = max(1.0, abs(v_min) * 0.1)
        return np.linspace(v_min - pad, v_max + pad, 400)
    pad = (v_max - v_min) * 0.08
    return np.linspace(v_min - pad, v_max + pad, 500)


def try_build_kde(values: np.ndarray, grid_x: np.ndarray) -> Optional[np.ndarray]:
    """尝试计算 KDE 曲线，样本不足或退化分布时返回 None。"""
    if len(values) < 2:
        return None
    if float(np.std(values)) <= 1e-12:
        return None
    try:
        kde = stats.gaussian_kde(values)
        return kde(grid_x)
    except Exception:
        return None


def wrap_plot_title(title: str, width: int = 70) -> str:
    """将过长标题自动换行，避免显示被截断或与图例重叠。"""
    return textwrap.fill(title, width=int(width), break_long_words=False, break_on_hyphens=False)


def apply_legend_inside(loc: str = "best", fontsize: float = 9.0) -> None:
    """将图例放在图内的合适位置，并用半透明底色降低遮挡感。"""
    ax = plt.gca()
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    ax.legend(
        handles,
        labels,
        loc=str(loc),
        fontsize=float(fontsize),
        frameon=True,
        framealpha=0.85,
        facecolor="white",
        edgecolor="#BBBBBB",
    )


def draw_empirical_plot(
    activity_name: str,
    y_name: str,
    values: np.ndarray,
    basic_stats: Dict[str, float],
    output_path: Path,
) -> None:
    """绘制经验分布图（Histogram + KDE + 关键统计线）。"""
    grid_x = get_plot_grid(values)
    kde_y = try_build_kde(values, grid_x)

    plt.figure(figsize=(9, 5.5))
    plt.hist(values, bins="auto", density=True, alpha=0.35, color="#4E79A7", label="Histogram (density)")
    if kde_y is not None:
        plt.plot(grid_x, kde_y, color="#E15759", linewidth=2.0, label="KDE")
    plt.axvline(basic_stats["mean"], color="#76B7B2", linestyle="--", linewidth=1.4, label="Mean")
    plt.axvline(basic_stats["median"], color="#59A14F", linestyle="--", linewidth=1.4, label="Median")
    plt.axvline(basic_stats["q10"], color="#F28E2B", linestyle=":", linewidth=1.4, label="Q10")
    plt.axvline(basic_stats["q90"], color="#F28E2B", linestyle=":", linewidth=1.4, label="Q90")
    plt.title(wrap_plot_title(f"{activity_name} - {y_name} Empirical Distribution"))
    plt.xlabel(y_name)
    plt.ylabel("Density")
    plt.grid(alpha=0.2)
    apply_legend_inside(loc="upper right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=220)
    plt.close()


def draw_fit_plot(
    activity_name: str,
    y_name: str,
    values: np.ndarray,
    best_fit: Dict[str, object],
    output_path: Path,
) -> None:
    """绘制拟合对比图（Histogram + KDE + 最佳拟合 PDF + min/max 参考线）。"""
    grid_x = get_plot_grid(values)
    kde_y = try_build_kde(values, grid_x)

    dist_obj = best_fit["dist_obj"]
    params = best_fit["params"]
    pdf_y = dist_obj.pdf(grid_x, *params)

    plt.figure(figsize=(9, 5.5))
    plt.hist(values, bins="auto", density=True, alpha=0.30, color="#4E79A7", label="Histogram (density)")
    if kde_y is not None:
        plt.plot(grid_x, kde_y, color="#E15759", linewidth=2.0, label="KDE")
    plt.plot(grid_x, pdf_y, color="#2CA02C", linewidth=2.2, label=f"Best Fit PDF ({best_fit['name']})")
    x_left, x_right = get_min_max_interval(values)
    plt.axvline(x_left, color="#2CA02C", linestyle="--", linewidth=1.3, label="Min/Max")
    plt.axvline(x_right, color="#2CA02C", linestyle="--", linewidth=1.3)
    plt.title(wrap_plot_title(f"{activity_name} - {y_name} Best-Fit Distribution"))
    plt.xlabel(y_name)
    plt.ylabel("Density")
    plt.grid(alpha=0.2)
    apply_legend_inside(loc="upper right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=220)
    plt.close()


def draw_cdf_plot(
    activity_name: str,
    y_name: str,
    values: np.ndarray,
    best_fit: Dict[str, object],
    output_path: Path,
) -> None:
    """绘制 CDF 对比图（经验 CDF vs 最佳模型 CDF）。"""
    xs, ecdf = empirical_cdf(values)
    x_left, x_right = get_min_max_interval(values)
    if x_left == x_right:
        pad = max(1.0, abs(x_left) * 0.1)
        grid_x = np.linspace(x_left - pad, x_right + pad, 500)
    else:
        grid_x = np.linspace(x_left, x_right, 500)

    dist_obj = best_fit["dist_obj"]
    params = best_fit["params"]
    model_cdf = dist_obj.cdf(grid_x, *params)

    plt.figure(figsize=(9, 5.5))
    plt.step(xs, ecdf, where="post", color="#4E79A7", linewidth=1.8, label="Empirical CDF")
    plt.plot(grid_x, model_cdf, color="#E15759", linewidth=2.2, label=f"Model CDF ({best_fit['name']})")
    plt.title(wrap_plot_title(f"{activity_name} - {y_name} CDF Comparison"))
    plt.xlabel(y_name)
    plt.ylabel("Cumulative Probability")
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.2)
    apply_legend_inside(loc="lower right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=220)
    plt.close()


def get_distribution_pdf_formula(dist_name: str) -> str:
    """返回各候选分布的 PDF 公式文本（与 SciPy 参数化一致，loc 固定为 0）。"""
    if dist_name == "Normal":
        return "f(x) = 1/(σ*sqrt(2π)) * exp(-(x-μ)^2/(2σ^2))"
    if dist_name == "Lognormal":
        return "f(x) = 1/(x*s*sqrt(2π)) * exp(-(ln(x)-ln(scale))^2/(2*s^2)), x>0"
    if dist_name == "Gamma":
        return "f(x) = x^(α-1) * exp(-x/θ) / (Γ(α)*θ^α), x>0"
    if dist_name == "Weibull":
        return "f(x) = (k/λ) * (x/λ)^(k-1) * exp(-(x/λ)^k), x>0"
    return "f(x) = PDF of the selected distribution"


def get_distribution_param_meaning(dist_name: str) -> str:
    """返回各候选分布的参数含义（与 SciPy 参数化一致）。"""
    if dist_name == "Normal":
        return "μ=mean, σ=std"
    if dist_name == "Lognormal":
        return "shape=s, scale=scale (loc=0); ln(X) ~ Normal(ln(scale), s^2)"
    if dist_name == "Gamma":
        return "shape=α, scale=θ (loc=0)"
    if dist_name == "Weibull":
        return "shape=k, scale=λ (loc=0)"
    return "parameters follow SciPy distribution parameterization"


def compute_truncated_normalization(dist_obj: object, params: Tuple[float, ...], x_left: float, x_right: float) -> float:
    """计算区间截断归一化常数 Z=F(b)-F(a)。"""
    cdf_left = float(dist_obj.cdf(x_left, *params))
    cdf_right = float(dist_obj.cdf(x_right, *params))
    z = float(cdf_right - cdf_left)
    return z


def truncated_pdf_curve(
    dist_obj: object,
    params: Tuple[float, ...],
    x_left: float,
    x_right: float,
    grid_size: int = 800,
) -> Optional[Dict[str, object]]:
    """计算截断分布在 [a,b] 上的密度曲线，并验证数值积分≈1。"""
    width = float(x_right - x_left)
    if width <= 1e-12:
        return None

    z = compute_truncated_normalization(dist_obj, params, x_left, x_right)
    if z <= 1e-12:
        return None

    grid_x = np.linspace(float(x_left), float(x_right), int(grid_size))
    base_pdf = dist_obj.pdf(grid_x, *params)
    base_pdf = np.asarray(base_pdf, dtype=float)
    pdf_y = base_pdf / float(z)
    pdf_y = np.clip(pdf_y, 0.0, np.inf)
    integral_numeric = float(np.trapz(pdf_y, grid_x))
    return {
        "x_left": float(x_left),
        "x_right": float(x_right),
        "z": float(z),
        "grid_x": grid_x,
        "pdf_y": pdf_y,
        "integral": integral_numeric,
    }


def draw_probability_fit_plot(
    activity_name: str,
    y_name: str,
    values: np.ndarray,
    output_path: Path,
    best_fit: Dict[str, object],
) -> None:
    """绘制“密度直方图 + 截断归一化后的拟合 PDF 曲线”（确保区间内积分=1）。"""
    x_left, x_right = get_min_max_interval(values)
    dist_obj = best_fit["dist_obj"]
    params = best_fit["params"]
    dist_name = str(best_fit["name"])

    trunc_info = truncated_pdf_curve(dist_obj, params, x_left, x_right)
    if trunc_info is None:
        return

    grid_x = np.asarray(trunc_info["grid_x"], dtype=float)
    pdf_y = np.asarray(trunc_info["pdf_y"], dtype=float)
    integral_numeric = float(trunc_info["integral"])
    z = float(trunc_info["z"])

    plt.figure(figsize=(9, 5.5))
    plt.hist(
        values,
        bins="auto",
        range=(x_left, x_right),
        density=True,
        alpha=0.35,
        color="#4E79A7",
        label="Histogram (density)",
    )
    plt.plot(grid_x, pdf_y, color="#E15759", linewidth=2.4, label=f"Truncated PDF Fit ({dist_name})")
    plt.xlim(x_left, x_right)
    plt.title(wrap_plot_title(f"{activity_name} - {y_name} Density Histogram + Truncated PDF Fit"))
    plt.xlabel(f"{y_name}")
    plt.ylabel("Probability Density")
    plt.grid(alpha=0.2)
    apply_legend_inside(loc="lower right")

    info_lines = [
        f"x interval: [{x_left:.3f}, {x_right:.3f}]",
        f"Z = F(b)-F(a) = {z:.6f}",
        "Normalization: ∫_a^b f_trunc(x) dx = 1",
        f"Numeric integral: {integral_numeric:.6f}",
    ]
    plt.gca().text(
        0.015,
        0.98,
        "\n".join(info_lines),
        transform=plt.gca().transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.92, "edgecolor": "#999999"},
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=220)
    plt.close()


def write_distribution_summary(
    output_path: Path,
    activity_name: str,
    y_name: str,
    values: np.ndarray,
    basic_stats: Dict[str, float],
    fitted_results: List[Dict[str, object]],
    best_fit: Dict[str, object],
    interval_fit_info: Optional[Dict[str, object]] = None,
    category_field: Optional[str] = None,
    category_value: Optional[str] = None,
) -> None:
    """输出每个 activity 的分布建模摘要文本（以 KS p-value 作为模型选择依据）。"""
    p10 = basic_stats["q10"]
    p90 = basic_stats["q90"]
    x_left, x_right = get_min_max_interval(values)
    dist_obj = best_fit["dist_obj"]
    params = best_fit["params"]
    dist_name = str(best_fit["name"])
    dist_symbol_map = {
        "Normal": "stats.norm",
        "Lognormal": "stats.lognorm",
        "Gamma": "stats.gamma",
        "Weibull": "stats.weibull_min",
    }
    dist_symbol = dist_symbol_map.get(dist_name, "stats.norm")

    p10_p90_prob = float(dist_obj.cdf(p90, *params) - dist_obj.cdf(p10, *params))

    lines = [
        f"Activity: {activity_name}",
        f"因变量: {y_name}",
        f"分类字段: {category_field if category_field else '无'}",
        f"分类取值: {category_value if category_value else '无'}",
        "数据策略: 全量样本（无剔除、无截断、无异常值过滤）",
        f"样本数 n: {len(values)}",
        "",
        "描述统计:",
        f"- min={basic_stats['min']:.6f}",
        f"- max={basic_stats['max']:.6f}",
        f"- mean={basic_stats['mean']:.6f}",
        f"- std={basic_stats['std']:.6f}",
        f"- median={basic_stats['median']:.6f}",
        f"- q10={basic_stats['q10']:.6f}",
        f"- q90={basic_stats['q90']:.6f}",
        f"- skewness={basic_stats['skewness']:.6f}",
        "",
        "候选分布拟合结果（按 KS_pvalue 降序；并列时按 KS_stat 升序）:",
    ]

    for item in fitted_results:
        lines.append(
            f"- {item['name']}: KS_stat={float(item['ks_stat']):.4f}, "
            f"KS_pvalue={float(item['ks_pvalue']):.4f}, params=({item['params_text']})"
        )

    lines.extend(
        [
            "",
            f"最终模型: {best_fit['name']}",
            f"最终参数: {best_fit['params_text']}",
            "模型选择规则: 在可拟合候选中取 KS_pvalue 最大（并列时取 KS_stat 最小）。",
            "",
            "阈值区间（用于绘图与后续概率说明）:",
            f"- min-max=[{x_left:.6f}, {x_right:.6f}]",
            f"- P10-P90=[{p10:.6f}, {p90:.6f}]",
        ]
    )

    lines.extend(
        [
            "",
            "概率计算公式:",
            "- 对任意区间 [a, b]，P(a<=Y<=b)=F(b)-F(a)，其中 F 为最终模型的 CDF。",
            f"- 模型估计下，P(P10-P90)={p10_p90_prob:.6f}",
            "",
            "概率密度曲线公式（用于 probability_fit 图）:",
            f"- 基础分布 PDF: {get_distribution_pdf_formula(dist_name)}",
            f"- 参数含义: {get_distribution_param_meaning(dist_name)}",
            "- 截断区间: a=min, b=max",
            "- 归一化常数: Z = F(b) - F(a)",
            "- 截断后的概率密度:",
            "  f_trunc(x) = { f(x)/Z,  a<=x<=b ;  0, otherwise }",
            "- 归一化性质: ∫_a^b f_trunc(x)dx = 1",
            "",
            "随机采样方法:",
            "- 逆变换法: 先采样 u~Uniform(0,1)，再取 y=F^{-1}(u)。",
            f"- Python 直接采样: Y ~ {best_fit['name']}({best_fit['params_text']})。",
            "",
            "采样伪代码:",
            "```python",
            "from scipy import stats",
            f"# model = {dist_name}",
            f"# params = {tuple(float(p) for p in params)}",
            f"dist = {dist_symbol}",
            "samples = dist.rvs(*params, size=1000, random_state=42)",
            "```",
        ]
    )

    if interval_fit_info is not None:
        integral_numeric = float(interval_fit_info.get("integral", 0.0))
        z = float(interval_fit_info.get("z", 0.0))
        lines.extend(
            [
                "",
                "概率密度拟合曲线（截断分布，min-max 区间归一化）:",
                f"- Endpoints: a={x_left:.6f}, b={x_right:.6f}",
                f"- Z = F(b)-F(a) = {z:.10f}",
                "- Normalization: ∫_a^b f_trunc(x)dx = 1",
                f"- Numeric integral: {integral_numeric:.8f}",
            ]
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_distribution_analysis(
    activity_name: str,
    y_name: str,
    values: np.ndarray,
    output_dir: Path,
    file_prefix: str,
    category_field: Optional[str] = None,
    category_value: Optional[str] = None,
) -> None:
    """对给定样本执行分布建模、输出 4 张图和 distribution_summary.txt。"""
    basic_stats = calculate_basic_stats(values)
    fitted_results = fit_candidate_distributions(values)
    if not fitted_results:
        raise ValueError("所有候选分布拟合失败")
    best_fit = fitted_results[0]
    x_left, x_right = get_min_max_interval(values)

    output_dir.mkdir(parents=True, exist_ok=True)
    empirical_plot_path = output_dir / f"{file_prefix}_distribution_empirical.png"
    fit_plot_path = output_dir / f"{file_prefix}_distribution_fit.png"
    cdf_plot_path = output_dir / f"{file_prefix}_distribution_cdf.png"
    probability_fit_plot_path = output_dir / f"{file_prefix}_distribution_probability_fit.png"
    summary_txt_path = output_dir / "distribution_summary.txt"

    draw_empirical_plot(activity_name, y_name, values, basic_stats, empirical_plot_path)
    draw_fit_plot(activity_name, y_name, values, best_fit, fit_plot_path)
    draw_cdf_plot(activity_name, y_name, values, best_fit, cdf_plot_path)

    dist_obj = best_fit["dist_obj"]
    params = best_fit["params"]
    interval_fit_info = truncated_pdf_curve(dist_obj, params, x_left, x_right)
    draw_probability_fit_plot(activity_name, y_name, values, probability_fit_plot_path, best_fit)
    write_distribution_summary(
        summary_txt_path,
        activity_name=activity_name,
        y_name=y_name,
        values=values,
        basic_stats=basic_stats,
        fitted_results=fitted_results,
        best_fit=best_fit,
        interval_fit_info=interval_fit_info,
        category_field=category_field,
        category_value=category_value,
    )


def process_single_excel(excel_path: Path) -> int:
    """处理单个活动 Excel：输出到 PValue 文件夹（有分类则输出到 PValue/by_category/...）。"""
    df_raw = pd.read_excel(excel_path, sheet_name=0, header=None)
    y_name, y_row_idx, y_series = extract_y_series(df_raw)
    activity_dir = excel_path.parent
    activity_name = activity_dir.name
    output_root_dir = activity_dir / "PValue"

    valid_pairs = [(idx, float(val)) for idx, val in enumerate(y_series) if val is not None]
    if not valid_pairs:
        raise ValueError(f"未找到可解析的 {y_name} 数据")

    all_values = np.array([item[1] for item in valid_pairs], dtype=float)

    category_info = find_category_row(df_raw, skip_row_indices=[y_row_idx])
    if category_info is None:
        run_distribution_analysis(
            activity_name=activity_name,
            y_name=y_name,
            values=all_values,
            output_dir=output_root_dir,
            file_prefix=activity_name,
        )
        return 1

    category_field, category_raw_values = category_info
    category_pairs: List[Tuple[str, float]] = []
    for idx, y_val in valid_pairs:
        raw = category_raw_values[idx] if idx < len(category_raw_values) else ""
        label = normalize_category_label(raw)
        category_pairs.append((label, y_val))

    unique_categories = sorted({item[0] for item in category_pairs})
    if not unique_categories:
        return 0

    processed = 0
    category_base_dir = output_root_dir / "by_category" / sanitize_path_component(category_field)
    for category_value in unique_categories:
        sub_values = np.array([pair[1] for pair in category_pairs if pair[0] == category_value], dtype=float)
        if len(sub_values) < 2:
            continue
        category_dir = category_base_dir / sanitize_path_component(category_value)
        category_display_name = f"{activity_name} | {category_field}={category_value}"
        run_distribution_analysis(
            activity_name=category_display_name,
            y_name=y_name,
            values=sub_values,
            output_dir=category_dir,
            file_prefix=sanitize_path_component(activity_name),
            category_field=category_field,
            category_value=category_value,
        )
        processed += 1

    return processed


def main() -> None:
    """批量处理根目录下所有活动 Excel（按 KS p-value 选择分布，输出到 PValue）。"""
    project_root = find_project_root(Path(__file__).resolve())
    activity_root = project_root / "Activity"
    scan_root = activity_root if activity_root.exists() else project_root
    excel_files = sorted([p for p in scan_root.glob("*/*.xlsx") if not p.name.startswith("~$")])

    processed = 0
    failed: List[Tuple[str, str]] = []
    for excel_path in excel_files:
        try:
            processed += int(process_single_excel(excel_path))
        except Exception as error:
            failed.append((excel_path.parent.name, str(error)))

    print(f"processed_groups={processed}")
    print(f"failed={len(failed)}")
    if failed:
        print("failed_details:")
        for name, reason in failed:
            print(f"- {name}: {reason}")


if __name__ == "__main__":
    main()

