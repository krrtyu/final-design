"""
毕业设计论文版实验入口。

在不改动 evaluation_full.py 主体逻辑的前提下，覆盖关键超参数，
用于获得更稳定、更可分析的结果分布。
"""

from evaluation_full import Config, main


def apply_thesis_config():
    # 训练预算
    Config.N_TRAIN_STEPS = 30000
    Config.N_STEPS_PER_EPOCH = 1000

    # 统计稳定性
    Config.NUM_SEEDS = 3
    Config.NUM_EVAL_EPISODES = 20
    Config.EVAL_EPOCH_INTERVAL = 2

    # Atari 数据量
    Config.MAX_ATARI_EPISODES = 100
    Config.ATARI_TARGET_DIM = 512
    Config.DISCRETE_EVAL_EPSILON = 0.03
    Config.ATARI_NOOP_MAX = 30


if __name__ == "__main__":
    apply_thesis_config()
    main()
