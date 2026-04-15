"""
毕业设计论文版实验入口 v2。

目标：
1) 相比 full 提高统计稳定性
2) 保存每个 seed 的独立结果，便于显著性分析与附录复现
3) 输出到独立目录，避免覆盖 evaluation_full 的结果
"""

from pathlib import Path

import evaluation_full as full


def apply_thesis_v2_config():
    # 训练预算（中高配，兼顾时间与质量）
    full.Config.N_TRAIN_STEPS = 50000
    full.Config.N_STEPS_PER_EPOCH = 1000

    # 统计稳定性
    full.Config.NUM_SEEDS = 5
    full.Config.NUM_EVAL_EPISODES = 30
    full.Config.EVAL_EPOCH_INTERVAL = 2

    # Atari 数据量
    full.Config.MAX_ATARI_EPISODES = 200
    full.Config.ATARI_TARGET_DIM = 1024

    # 评估随机化（避免轨迹完全重复）
    full.Config.DISCRETE_EVAL_EPSILON = 0.03
    full.Config.ATARI_NOOP_MAX = 30

    # 保存 seed 级别结果
    full.Config.SAVE_PER_SEED_RESULTS = True

    # 独立输出目录
    result_dir = Path("./evaluation_results_thesis_v2")
    result_dir.mkdir(exist_ok=True)
    full.RESULTS_DIR = result_dir
    full.FIGURES_DIR = result_dir / "figures"
    full.FIGURES_DIR.mkdir(exist_ok=True)
    full.TABLES_DIR = result_dir / "tables"
    full.TABLES_DIR.mkdir(exist_ok=True)


if __name__ == "__main__":
    apply_thesis_v2_config()
    full.main()
