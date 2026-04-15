"""
毕业设计结果分析脚本。

功能:
1. 从 all_results.json 导出论文可用表格（CSV + Excel + LaTeX）
2. 生成按数据集排名、按算法汇总、按算法类别汇总
3. 生成包含图像路径与说明的 Markdown 报告

用法示例:
    python analyze_results_for_thesis.py --mode quick
    python analyze_results_for_thesis.py --mode full
    python analyze_results_for_thesis.py --input evaluation_results_full/all_results.json --outdir thesis_tables_full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


ALGO_CATEGORY = {
    "BCQ": "model-free",
    "CQL": "model-free",
    "IQL": "model-free",
    "DecisionTransformer": "transformer",
    "DiscreteDecisionTransformer": "transformer",
    "MOPO": "model-based",
    "COMBO": "model-based",
}


FIGURE_NOTES = {
    "performance_comparison": "归一化分数总体对比，反映算法在各数据集上的绝对性能。",
    "performance_with_std": "均值和标准差对比，体现不同算法跨种子的稳定性。",
    "convergence_speed": "达到 90% 最优表现所需步数，越小表示收敛更快。",
    "learning_curves": "训练回报随 epoch 变化，用于观察训练动态和震荡情况。",
    "internal_metrics": "动作熵、平滑性、OOD 比例与策略熵，辅助归因分析。",
    "training_variance": "训练过程波动强度，评估优化稳定性。",
    "final_vs_best": "最终表现与峰值表现比值，越接近 1 越稳定。",
    "iqm_comparison": "IQM 鲁棒指标对比，降低极端样本影响。",
}


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _flatten(all_results: Dict[str, Any]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for dataset, algos in all_results.items():
        env_type = dataset.split("/")[0] if "/" in dataset else "unknown"
        for algo, result in algos.items():
            summary = result.get("summary", {})
            dynamics = result.get("dynamics", {})
            internal = result.get("internal", {})
            rows.append(
                {
                    "dataset": dataset,
                    "env_type": env_type,
                    "algorithm": algo,
                    "category": ALGO_CATEGORY.get(algo, "unknown"),
                    "IQM": summary.get("IQM", np.nan),
                    "Std_IQM": summary.get("Std_IQM", np.nan),
                    "Mean": summary.get("Mean", np.nan),
                    "Std_Mean": summary.get("Std_Mean", np.nan),
                    "Median": summary.get("Median", np.nan),
                    "Raw_Mean": summary.get("Raw_Mean", np.nan),
                    "Raw_Std": summary.get("Raw_Std", np.nan),
                    "best_return": dynamics.get("best", np.nan),
                    "final_return": dynamics.get("final", np.nan),
                    "convergence_step": dynamics.get("convergence_step", np.nan),
                    "final_vs_best_ratio": dynamics.get("final_vs_best_ratio", np.nan),
                    "variance": dynamics.get("variance", np.nan),
                    "std": dynamics.get("std", np.nan),
                    "action_entropy": internal.get("action_entropy", np.nan),
                    "action_smoothness": internal.get("action_smoothness", np.nan),
                    "mean_ood_ratio": internal.get("mean_ood_ratio", np.nan),
                    "mean_policy_entropy": internal.get("mean_policy_entropy", np.nan),
                    "train_time_sec": result.get("train_time", np.nan),
                }
            )
    return pd.DataFrame(rows)


def _build_tables(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    ranking = df.copy()
    ranking["rank_in_dataset"] = (
        ranking.groupby("dataset")["Mean"].rank(method="min", ascending=False).astype("Int64")
    )
    ranking = ranking.sort_values(["dataset", "rank_in_dataset", "algorithm"])

    winners = (
        ranking.sort_values(["dataset", "Mean"], ascending=[True, False])
        .groupby("dataset", as_index=False)
        .first()[["dataset", "algorithm"]]
        .rename(columns={"algorithm": "winner"})
    )
    win_counts = winners["winner"].value_counts().rename_axis("algorithm").reset_index(name="win_count")

    overall = (
        df.groupby("algorithm", as_index=False)
        .agg(
            category=("category", "first"),
            n_datasets=("dataset", "nunique"),
            mean_of_mean=("Mean", "mean"),
            std_of_mean=("Mean", "std"),
            mean_of_iqm=("IQM", "mean"),
            std_of_iqm=("IQM", "std"),
            mean_raw_return=("Raw_Mean", "mean"),
            mean_convergence_step=("convergence_step", "mean"),
            mean_train_time_sec=("train_time_sec", "mean"),
        )
        .merge(win_counts, on="algorithm", how="left")
        .fillna({"win_count": 0})
        .sort_values(["mean_of_mean", "mean_of_iqm"], ascending=False)
    )
    overall["win_count"] = overall["win_count"].astype(int)

    category = (
        df.groupby(["category", "env_type"], as_index=False)
        .agg(
            n_rows=("algorithm", "count"),
            n_algorithms=("algorithm", "nunique"),
            mean_score=("Mean", "mean"),
            std_score=("Mean", "std"),
            mean_iqm=("IQM", "mean"),
            std_iqm=("IQM", "std"),
            mean_raw_return=("Raw_Mean", "mean"),
        )
        .sort_values(["env_type", "mean_score"], ascending=[True, False])
    )

    return {
        "detailed": df,
        "ranking": ranking,
        "overall": overall,
        "category": category,
    }


def _write_markdown_report(out_dir: Path, result_root: Path, tables: Dict[str, pd.DataFrame]) -> None:
    overall = tables["overall"]
    ranking = tables["ranking"]

    top_algo = overall.iloc[0]["algorithm"] if len(overall) else "N/A"
    top_score = overall.iloc[0]["mean_of_mean"] if len(overall) else np.nan

    lines = []
    lines.append("# 性能比较分析报告")
    lines.append("")
    lines.append("## 关键结论")
    lines.append(f"- 跨数据集平均归一化分数最高的算法: `{top_algo}` ({top_score:.3f})")
    lines.append("- 详细排名见 `02_dataset_ranking.csv`，全局汇总见 `03_overall_algo_summary.csv`。")
    lines.append("")

    lines.append("## 图像与说明")
    figures_dir = result_root / "figures"
    for env_type in ["atari", "mujoco"]:
        lines.append("")
        lines.append(f"### {env_type.upper()}")
        for key, note in FIGURE_NOTES.items():
            fig = figures_dir / f"{env_type}_{key}.png"
            if fig.exists():
                rel = fig.as_posix()
                lines.append(f"- `{fig.name}`: {note}")
                lines.append(f"  ![]({rel})")

    lines.append("")
    lines.append("## 数据集内最佳算法")
    top_by_dataset = (
        ranking.sort_values(["dataset", "Mean"], ascending=[True, False])
        .groupby("dataset", as_index=False)
        .first()[["dataset", "algorithm", "Mean", "IQM"]]
    )
    lines.append(top_by_dataset.to_markdown(index=False))

    (out_dir / "performance_report.md").write_text("\n".join(lines), encoding="utf-8")


def analyze(input_json: Path, out_dir: Path, result_root: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not input_json.exists():
        raise FileNotFoundError(f"未找到结果文件: {input_json}")
    all_results = _load_json(input_json)
    df = _flatten(all_results)
    if df.empty:
        raise ValueError(f"未从 {input_json} 读取到有效结果")

    tables = _build_tables(df)

    tables["detailed"].to_csv(out_dir / "01_detailed_metrics.csv", index=False, encoding="utf-8-sig")
    tables["ranking"].to_csv(out_dir / "02_dataset_ranking.csv", index=False, encoding="utf-8-sig")
    tables["overall"].to_csv(out_dir / "03_overall_algo_summary.csv", index=False, encoding="utf-8-sig")
    tables["category"].to_csv(out_dir / "04_category_summary.csv", index=False, encoding="utf-8-sig")

    excel_path = out_dir / "thesis_summary.xlsx"
    excel_saved = False
    for engine in ["xlsxwriter", "openpyxl"]:
        try:
            with pd.ExcelWriter(excel_path, engine=engine) as writer:
                tables["detailed"].to_excel(writer, index=False, sheet_name="detailed")
                tables["ranking"].to_excel(writer, index=False, sheet_name="dataset_ranking")
                tables["overall"].to_excel(writer, index=False, sheet_name="overall")
                tables["category"].to_excel(writer, index=False, sheet_name="category")
            excel_saved = True
            break
        except Exception:
            continue

    if not excel_saved:
        print("提示: 未安装 xlsxwriter/openpyxl，已跳过 Excel 导出。")

    (out_dir / "latex_overall_table.tex").write_text(
        tables["overall"].to_latex(index=False, float_format="%.3f"),
        encoding="utf-8",
    )
    (out_dir / "latex_dataset_ranking.tex").write_text(
        tables["ranking"][["dataset", "algorithm", "Mean", "IQM", "rank_in_dataset"]]
        .to_latex(index=False, float_format="%.3f"),
        encoding="utf-8",
    )

    _write_markdown_report(out_dir, result_root, tables)

    print(f"分析完成，输出目录: {out_dir}")
    for f in sorted(out_dir.glob("*")):
        print(f"- {f.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="毕业设计论文结果分析工具")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--input", type=str, default=None, help="all_results.json 路径")
    parser.add_argument("--outdir", type=str, default=None, help="输出目录")
    args = parser.parse_args()

    if args.input:
        input_json = Path(args.input)
        result_root = input_json.parent
    else:
        result_root = Path(f"evaluation_results_{args.mode}")
        input_json = result_root / "all_results.json"

    out_dir = Path(args.outdir) if args.outdir else Path(f"thesis_tables_{args.mode}")
    analyze(input_json=input_json, out_dir=out_dir, result_root=result_root)


if __name__ == "__main__":
    main()
