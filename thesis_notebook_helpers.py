"""Jupyter 下展示实验图片与自动说明。"""

from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display


FIGURE_NOTES = {
    "performance_comparison": "归一化分数总体对比，反映算法在各数据集上的最终表现。",
    "performance_with_std": "均值和标准差并列展示，反映稳定性与跨种子波动。",
    "convergence_speed": "达到 90% 最优表现步数，越小收敛越快。",
    "learning_curves": "学习曲线展示随 epoch 的提升趋势和震荡情况。",
    "internal_metrics": "动作熵、平滑性、OOD 比例与策略熵，用于归因分析。",
    "training_variance": "训练方差对比，观察训练过程稳定性。",
    "final_vs_best": "最终性能/峰值性能比值，越接近 1 说明后期退化更少。",
    "iqm_comparison": "IQM 鲁棒指标对比，减少极端值对结论的影响。",
}


def show_performance_section(mode="full"):
    result_root = Path(f"evaluation_results_{mode}")
    figures_dir = result_root / "figures"
    tables_dir = result_root / "tables"

    display(Markdown(f"## 性能比较可视化 ({mode})"))

    for env_type in ["atari", "mujoco"]:
        display(Markdown(f"### {env_type.upper()}"))
        for key, note in FIGURE_NOTES.items():
            fig = figures_dir / f"{env_type}_{key}.png"
            if fig.exists():
                display(Markdown(f"**{fig.name}**  \n{note}"))
                display(Markdown(f"![]({fig.as_posix()})"))

        summary_csv = tables_dir / f"{env_type}_summary.csv"
        if summary_csv.exists():
            display(Markdown(f"**{env_type.upper()} 算法汇总表**"))
            df = pd.read_csv(summary_csv)
            display(df)


def show_ranking_table(mode="full"):
    csv_path = Path(f"thesis_tables_{mode}/02_dataset_ranking.csv")
    if not csv_path.exists():
        raise FileNotFoundError(
            f"未找到 {csv_path}，请先运行: python analyze_results_for_thesis.py --mode {mode}"
        )
    df = pd.read_csv(csv_path)
    display(Markdown(f"## 数据集内算法排名 ({mode})"))
    display(df)
