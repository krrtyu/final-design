"""
生成论文“实验结果分析”章节草稿（中文模板）。

输入：
  - 结果汇总目录（thesis_tables_*）
  - 显著性检验目录（thesis_significance_*）

输出：
  - paper_analysis_template.md

示例：
  python generate_paper_analysis_template.py \
    --tables thesis_tables_thesis_v2 \
    --sig thesis_significance_v2 \
    --out paper_analysis_template.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _safe_read_csv(path: Path):
    if not path.exists():
        return None
    return pd.read_csv(path)


def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    return f"{v:.{nd}f}"


def build_template(tables_dir: Path, sig_dir: Path) -> str:
    overall = _safe_read_csv(tables_dir / "03_overall_algo_summary.csv")
    category = _safe_read_csv(tables_dir / "04_category_summary.csv")
    ranking = _safe_read_csv(tables_dir / "02_dataset_ranking.csv")
    sig_base = _safe_read_csv(sig_dir / "significance_vs_baseline.csv")

    lines = []
    lines.append("# 实验结果分析（自动草稿）")
    lines.append("")

    if overall is not None and len(overall):
        top = overall.iloc[0]
        lines.append("## 1. 总体性能对比")
        lines.append(
            f"从跨数据集平均归一化分数（mean_of_mean）来看，`{top['algorithm']}` 的整体表现最佳，"
            f"其平均分为 {_fmt(top.get('mean_of_mean'))}，平均 IQM 为 {_fmt(top.get('mean_of_iqm'))}。"
        )
        lines.append(
            "从算法胜场（win_count）角度看，建议结合 `03_overall_algo_summary.csv` 中的 `win_count` 字段，"
            "判断算法在不同任务上的稳定领先程度。"
        )
        lines.append("")
    else:
        lines.append("## 1. 总体性能对比")
        lines.append("未检测到 `03_overall_algo_summary.csv`，请先运行结果汇总脚本。")
        lines.append("")

    if category is not None and len(category):
        lines.append("## 2. 不同算法类别比较（Model-free / Transformer / Model-based）")
        for env in sorted(category["env_type"].dropna().unique().tolist()):
            sub = category[category["env_type"] == env].sort_values("mean_score", ascending=False)
            if len(sub) == 0:
                continue
            best = sub.iloc[0]
            lines.append(
                f"在 `{env}` 场景下，`{best['category']}` 类别平均分最高（mean_score={_fmt(best.get('mean_score'))}，"
                f"mean_iqm={_fmt(best.get('mean_iqm'))}）。"
            )
        lines.append(
            "该结果说明不同任务族对算法归纳偏置存在差异：Atari 更依赖离散决策稳定性，"
            "MuJoCo 更依赖连续控制与分布外泛化能力。"
        )
        lines.append("")

    if ranking is not None and len(ranking):
        lines.append("## 3. 数据集级别结果与现象")
        ds_top = (
            ranking.sort_values(["dataset", "Mean"], ascending=[True, False])
            .groupby("dataset", as_index=False)
            .first()[["dataset", "algorithm", "Mean", "IQM"]]
        )
        lines.append("以下为每个数据集的最优算法（按 Mean）：")
        lines.append("")
        lines.append(ds_top.to_markdown(index=False) if len(ds_top) else "无")
        lines.append("")
        lines.append(
            "对于出现大量 0 分或低分的数据集，可结合学习曲线和动作统计进一步分析："
            "常见原因包括奖励稀疏、离线数据覆盖不足、训练步数不足、以及算法保守性过高。"
        )
        lines.append("")

    lines.append("## 4. 显著性检验结论")
    if sig_base is not None and len(sig_base):
        sig_cnt = int(sig_base["significant_0.05"].fillna(False).astype(bool).sum())
        total = int(len(sig_base))
        lines.append(
            f"以基线算法进行对比时，达到统计显著（p < 0.05）的比较数为 {sig_cnt}/{total}。"
        )
        top_gain = sig_base.sort_values("mean_diff_algo_minus_baseline", ascending=False).head(5)
        lines.append("代表性收益最高的 5 组对比如下：")
        lines.append("")
        lines.append(
            top_gain[
                [
                    "dataset",
                    "algo",
                    "baseline",
                    "mean_diff_algo_minus_baseline",
                    "bootstrap_ci_low",
                    "bootstrap_ci_high",
                    "p_value_ttest",
                ]
            ].to_markdown(index=False)
        )
        lines.append("")
    else:
        lines.append("未检测到显著性结果文件，请先运行 significance_analysis.py。")
        lines.append("")

    lines.append("## 5. 归因分析写作建议")
    lines.append("- **性能差异来源**：从数据分布覆盖、动作空间类型、奖励稀疏性三个维度解释。")
    lines.append("- **稳定性来源**：结合 `Std_Mean`、`final_vs_best_ratio`、学习曲线震荡幅度分析。")
    lines.append("- **泛化能力**：结合 OOD Ratio 与最终回报，讨论策略是否过拟合行为数据分布。")
    lines.append("- **失败案例**：挑选 1-2 个低分数据集做反例，提升论文可信度。")
    lines.append("")

    lines.append("## 6. 可直接替换的论文段落模板")
    lines.append(
        "在本研究的离线强化学习实验中，我们分别在 Atari 与 MuJoCo 数据集上对多类算法进行了系统比较。"
        "从总体指标看，{最佳算法}在跨数据集平均归一化分数上取得最优表现，说明其在不同任务间具有更好的泛化能力。"
        "进一步地，显著性检验结果表明，相对于基线算法{基线算法}，该方法在{若干数据集}上达到统计显著提升（p < 0.05）。"
        "此外，通过学习曲线与内部指标分析可以发现，算法性能差异不仅体现在最终回报，还体现在训练稳定性与分布外行为控制能力上。"
    )

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="生成论文实验分析章节草稿")
    parser.add_argument("--tables", type=str, default="thesis_tables_thesis_v2", help="结果表目录")
    parser.add_argument("--sig", type=str, default="thesis_significance_v2", help="显著性结果目录")
    parser.add_argument("--out", type=str, default="paper_analysis_template.md", help="输出 markdown 文件")
    args = parser.parse_args()

    tables_dir = Path(args.tables)
    sig_dir = Path(args.sig)
    out_path = Path(args.out)

    content = build_template(tables_dir=tables_dir, sig_dir=sig_dir)
    out_path.write_text(content, encoding="utf-8")
    print(f"已生成: {out_path}")


if __name__ == "__main__":
    main()
