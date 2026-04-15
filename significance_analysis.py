"""
基于 per-seed 结果做显著性分析。

输入：evaluation_results_thesis_v2/all_results.json（或任意包含 per_seed 的结果文件）
输出：
  - significance_pairwise.csv
  - significance_vs_baseline.csv
  - significance_report.md

用法：
  python significance_analysis.py --input evaluation_results_thesis_v2/all_results.json
  python significance_analysis.py --input evaluation_results_thesis_v2/all_results.json --baseline CQL --metric Mean
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.stats import ttest_ind
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False


def load_results(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_seed_metric(all_results: Dict, metric: str) -> Dict[Tuple[str, str], List[float]]:
    """提取每个 (dataset, algorithm) 的 seed 级指标序列。"""
    out: Dict[Tuple[str, str], List[float]] = {}
    for dataset, algo_map in all_results.items():
        for algo, res in algo_map.items():
            per_seed = res.get("per_seed", [])
            vals = []
            for item in per_seed:
                v = item.get("summary", {}).get(metric)
                if v is not None:
                    vals.append(float(v))
            if vals:
                out[(dataset, algo)] = vals
    return out


def bootstrap_ci_diff(a: np.ndarray, b: np.ndarray, n_boot=5000, alpha=0.05, seed=42):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        diffs[i] = np.mean(sa) - np.mean(sb)
    lo = float(np.percentile(diffs, 100 * (alpha / 2)))
    hi = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    return lo, hi


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = ((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)
    if pooled <= 0:
        return float("nan")
    return float((np.mean(a) - np.mean(b)) / np.sqrt(pooled))


def pairwise_tests(seed_data: Dict[Tuple[str, str], List[float]]) -> pd.DataFrame:
    rows = []
    datasets = sorted({k[0] for k in seed_data.keys()})
    for ds in datasets:
        algos = sorted([k[1] for k in seed_data.keys() if k[0] == ds])
        for i in range(len(algos)):
            for j in range(i + 1, len(algos)):
                a_name, b_name = algos[i], algos[j]
                a = np.asarray(seed_data[(ds, a_name)], dtype=np.float64)
                b = np.asarray(seed_data[(ds, b_name)], dtype=np.float64)

                mean_a = float(np.mean(a))
                mean_b = float(np.mean(b))
                diff = mean_a - mean_b
                ci_lo, ci_hi = bootstrap_ci_diff(a, b)
                d = cohens_d(a, b)

                if SCIPY_OK and len(a) >= 2 and len(b) >= 2:
                    p = float(ttest_ind(a, b, equal_var=False).pvalue)
                else:
                    p = float("nan")

                rows.append(
                    {
                        "dataset": ds,
                        "algo_a": a_name,
                        "algo_b": b_name,
                        "n_seed_a": len(a),
                        "n_seed_b": len(b),
                        "mean_a": mean_a,
                        "mean_b": mean_b,
                        "mean_diff_a_minus_b": diff,
                        "bootstrap_ci_low": ci_lo,
                        "bootstrap_ci_high": ci_hi,
                        "cohens_d": d,
                        "p_value_ttest": p,
                        "significant_0.05": bool(p < 0.05) if not np.isnan(p) else False,
                    }
                )
    return pd.DataFrame(rows)


def baseline_tests(seed_data: Dict[Tuple[str, str], List[float]], baseline: str) -> pd.DataFrame:
    rows = []
    datasets = sorted({k[0] for k in seed_data.keys()})
    for ds in datasets:
        base_key = (ds, baseline)
        if base_key not in seed_data:
            continue
        b = np.asarray(seed_data[base_key], dtype=np.float64)
        algos = sorted([k[1] for k in seed_data.keys() if k[0] == ds and k[1] != baseline])
        for algo in algos:
            a = np.asarray(seed_data[(ds, algo)], dtype=np.float64)
            mean_a = float(np.mean(a))
            mean_b = float(np.mean(b))
            diff = mean_a - mean_b
            ci_lo, ci_hi = bootstrap_ci_diff(a, b)
            d = cohens_d(a, b)

            if SCIPY_OK and len(a) >= 2 and len(b) >= 2:
                p = float(ttest_ind(a, b, equal_var=False).pvalue)
            else:
                p = float("nan")

            rows.append(
                {
                    "dataset": ds,
                    "algo": algo,
                    "baseline": baseline,
                    "n_seed_algo": len(a),
                    "n_seed_baseline": len(b),
                    "mean_algo": mean_a,
                    "mean_baseline": mean_b,
                    "mean_diff_algo_minus_baseline": diff,
                    "bootstrap_ci_low": ci_lo,
                    "bootstrap_ci_high": ci_hi,
                    "cohens_d": d,
                    "p_value_ttest": p,
                    "significant_0.05": bool(p < 0.05) if not np.isnan(p) else False,
                }
            )
    return pd.DataFrame(rows)


def write_report(out_dir: Path, metric: str, baseline: str, pairwise_df: pd.DataFrame, base_df: pd.DataFrame):
    lines = []
    lines.append("# 显著性分析报告")
    lines.append("")
    lines.append(f"- 指标: `{metric}`")
    lines.append(f"- 基线算法: `{baseline}`")
    lines.append(f"- t-test 可用: `{SCIPY_OK}`")
    lines.append("")

    if len(base_df):
        sig_cnt = int(base_df["significant_0.05"].sum())
        lines.append("## 相对基线结果")
        lines.append(f"- 显著优于/劣于基线（p < 0.05）的比较数: {sig_cnt}/{len(base_df)}")
        lines.append("")
        top = base_df.sort_values("mean_diff_algo_minus_baseline", ascending=False).head(10)
        lines.append("### Top-10 差值（相对基线）")
        lines.append(top[["dataset", "algo", "mean_diff_algo_minus_baseline", "bootstrap_ci_low", "bootstrap_ci_high", "p_value_ttest"]].to_string(index=False))
        lines.append("")

    if len(pairwise_df):
        lines.append("## 全量两两比较")
        lines.append(f"- 比较总数: {len(pairwise_df)}")
        lines.append(f"- 显著比较数 (p < 0.05): {int(pairwise_df['significant_0.05'].sum())}")
        lines.append("")

    (out_dir / "significance_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Seed 级显著性分析工具")
    parser.add_argument("--input", type=str, required=True, help="all_results.json 路径")
    parser.add_argument("--outdir", type=str, default="thesis_significance", help="输出目录")
    parser.add_argument("--metric", type=str, default="Mean", help="summary 内的指标名，如 Mean/IQM")
    parser.add_argument("--baseline", type=str, default="CQL", help="基线算法")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = load_results(input_path)
    seed_data = collect_seed_metric(all_results, metric=args.metric)
    if not seed_data:
        raise ValueError("未找到 per_seed 指标数据，请确认使用了 SAVE_PER_SEED_RESULTS=True 重新运行实验")

    pairwise_df = pairwise_tests(seed_data)
    base_df = baseline_tests(seed_data, baseline=args.baseline)

    pairwise_df.to_csv(out_dir / "significance_pairwise.csv", index=False, encoding="utf-8-sig")
    base_df.to_csv(out_dir / "significance_vs_baseline.csv", index=False, encoding="utf-8-sig")
    write_report(out_dir, args.metric, args.baseline, pairwise_df, base_df)

    print(f"显著性分析完成，输出目录: {out_dir}")
    for p in sorted(out_dir.glob("*")):
        print(f"- {p.name}")


if __name__ == "__main__":
    main()
