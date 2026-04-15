# 离线强化学习算法性能比较与归因分析（毕业设计项目）

本项目用于离线强化学习（Offline RL）实验，覆盖 Atari（离散动作）与 MuJoCo（连续动作）两类任务。

你可以用它完成以下工作：

- 训练并评估多种离线 RL 算法（含自定义离散 Decision Transformer）
- 生成性能对比图、汇总表、JSON 原始结果
- 自动导出论文可用表格、显著性检验结果、分析草稿模板

如果你有基础的离线强化学习知识，可以直接按本文档完成从训练到答辩材料整理的全流程。

---

## 1. 项目文件说明

核心实验文件：

- `evaluation_quick.py`
  - 快速版本，适合检查流程是否跑通
  - 训练预算较小，结果不建议作为最终论文结论
- `evaluation_full.py`
  - 标准完整版实验主程序
  - 包含训练、评估、绘图、导表、导 JSON
- `discrete_decision_transformer.py`
  - 自定义离散动作版 Decision Transformer（用于 Atari）
  - 解决某些 `d3rlpy` 版本下离散 DT 不可用的问题
- `check_atari_env.py`
  - Atari 依赖与环境注册检查
- `inspect_atari_datasets.py`
  - 检查 Atari 数据集质量（episode 数、回报分布、奖励稀疏度、动作分布）

论文分析与报告文件：

- `analyze_results_for_thesis.py`
  - 从 `all_results.json` 生成论文汇总表（CSV/Excel/LaTeX）和 `performance_report.md`
- `significance_analysis.py`
  - 基于 seed 级结果做显著性分析（pairwise、vs baseline）
- `generate_paper_analysis_template.py`
  - 自动生成“实验结果分析”章节草稿
- `thesis_notebook_helpers.py`
  - 在 Jupyter 中展示图像、表格与说明

配置入口文件：

- `evaluation_thesis.py`
  - 论文版参数（中等预算）
- `evaluation_thesis_v2.py`
  - 论文终版参数（更高预算，含 per-seed 结果导出）
  - 同时启用离散评估随机化与更高 Atari 观测维度

流程文档：

- `notebook_quickstart.md`
- `thesis_workflow.md`

---

## 2. 运行顺序（建议严格按此顺序）

### 第 0 步：准备环境

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn torch
pip install gymnasium[accept-rom-license] ale-py minari d3rlpy
```

论文分析相关可选依赖：

```bash
pip install xlsxwriter tabulate openpyxl
```

### 第 1 步：检查 Atari 环境

```bash
python check_atari_env.py
```

建议在正式训练前执行数据集体检：

```bash
python inspect_atari_datasets.py --save-csv atari_dataset_report.csv
```

### 第 2 步：先跑快速版（可选但推荐）

```bash
python evaluation_quick.py
```

目的：确认代码与依赖链路无误。

### 第 3 步：跑论文主实验（推荐 v2）

推荐终版：

```bash
python evaluation_thesis_v2.py
```

如果机器算力有限，可先用：

```bash
python evaluation_thesis.py
```

### 第 4 步：生成论文汇总表与图文报告

针对 v2 结果：

```bash
python analyze_results_for_thesis.py --input evaluation_results_thesis_v2/all_results.json --outdir thesis_tables_thesis_v2
```

### 第 5 步：做显著性检验（推荐）

```bash
python significance_analysis.py --input evaluation_results_thesis_v2/all_results.json --outdir thesis_significance_v2 --metric Mean --baseline CQL
```

### 第 6 步：自动生成论文分析草稿

```bash
python generate_paper_analysis_template.py --tables thesis_tables_thesis_v2 --sig thesis_significance_v2 --out paper_analysis_template.md
```

### 第 7 步：Notebook 可视化展示（答辩用）

```python
from thesis_notebook_helpers import show_performance_section, show_ranking_table

show_performance_section(mode="full")
show_ranking_table(mode="full")
```

说明：如果你使用 `evaluation_thesis_v2.py`，请优先展示 `evaluation_results_thesis_v2/` 和 `thesis_tables_thesis_v2/` 的结果。

---

## 3. 实验配置与参数

### 3.1 quick / full / thesis 配置对比

| 配置入口 | Train Steps | Steps/Epoch | Seeds | Eval Episodes | Eval Interval | Atari Max Episodes |
|---|---:|---:|---:|---:|---:|---:|
| `evaluation_quick.py` | 500 | 100 | 1 | 3 | 2 | 10 |
| `evaluation_full.py` | 10000 | 500 | 3 | 10 | 2 | 10 |
| `evaluation_thesis.py` | 30000 | 1000 | 3 | 20 | 2 | 100 |
| `evaluation_thesis_v2.py` | 50000 | 1000 | 5 | 30 | 2 | 200 |

附加参数（论文版）：

- `evaluation_thesis.py`: `ATARI_TARGET_DIM=512`, `DISCRETE_EVAL_EPSILON=0.03`, `ATARI_NOOP_MAX=30`
- `evaluation_thesis_v2.py`: `ATARI_TARGET_DIM=1024`, `DISCRETE_EVAL_EPSILON=0.03`, `ATARI_NOOP_MAX=30`

### 3.2 算法列表

- 连续动作（MuJoCo）
  - `DecisionTransformer`
  - `BCQ`
  - `CQL`
  - `IQL`
- 离散动作（Atari）
  - `DecisionTransformer`（自定义离散 DT 实现）
  - `BCQ`（`DiscreteBCQ`）
  - `CQL`（`DiscreteCQL`）

### 3.3 训练超参数（代码中的当前默认）

`d3rlpy` 算法配置（在 `train_algo` 内）：

- 连续
  - `BCQConfig(batch_size=256)`
  - `CQLConfig(batch_size=256)`
  - `IQLConfig(batch_size=256)`
  - `DecisionTransformerConfig(batch_size=64)`
- 离散
  - `DiscreteBCQConfig(batch_size=256, learning_rate=1e-4, reward_scaler=ClipRewardScaler(-1,1))`
  - `DiscreteCQLConfig(batch_size=256, learning_rate=1e-4, alpha=0.1, reward_scaler=ClipRewardScaler(-1,1))`

自定义离散 DT（`discrete_decision_transformer.py`）：

- `context_len=20`
- `hidden_size=128`
- `n_heads=4`
- `n_layers=2`
- `lr=3e-4`
- `weight_decay=1e-4`
- `batch_size=64`
- 损失函数：交叉熵（离散动作分类）

### 3.4 评估时长设置

- 连续任务每个 episode 最多 `500` 步
- 离散任务每个 episode 最多 `2000` 步

---

## 4. 数据处理流程（从 Minari 到训练样本）

在 `load_minari_dataset` 中，主要流程如下：

1. 读取 Minari 数据集（按数据集名）
2. 遍历 episode，提取 `observations/actions/rewards`
3. Atari 观测预处理
   - 灰度化（按通道求均值）
   - 展平
   - 降维到 `ATARI_TARGET_DIM`（full 默认 256，论文版提高到 512/1024）
4. 动作处理
   - 连续动作转为 `float32`
   - 离散动作转为 `int32`
5. 对齐长度（`obs/act/reward` 取最小长度）
6. 构造 `terminals`（每条 episode 最后一步为 `True`）
7. 拼接为全局数组，构建 `MDPDataset`

说明：`terminals` 用于划分轨迹，尤其是自定义离散 DT 的 RTG 计算与序列采样。

---

## 5. 训练与评估实现流程

主流程（`main`）：

1. 遍历 Atari 与 MuJoCo 数据集列表
2. 对每个数据集调用 `run_dataset`
3. 在 `run_dataset` 内按算法、seed 训练并评估
4. 汇总 `summary/dynamics/internal` 指标
5. 输出图像、表格、JSON

`run_dataset` 的关键步骤：

1. 加载并预处理数据
2. 构建 `MDPDataset`
3. 为当前数据集确定 `target_return`
4. 按算法循环：
   - 调 `train_algo`
   - 调 `evaluate_algo`
   - 写入 collector（回报、动作、OOD、熵等）
5. 按 seed 聚合结果

`train_algo` 说明：

- 非 DT 算法走 `d3rlpy` 标准 `fit`
- Atari 的 `DecisionTransformer` 走自定义 `DiscreteDecisionTransformer.fit_from_dataset`
- 训练中会按 `EVAL_EPOCH_INTERVAL` 做在线回调评估，记录学习曲线点

`evaluate_algo` 说明：

- 与环境实时交互，计算每个 episode 的 `raw return`
- 再通过 `ScoreNormalizer` 转为 `normalized score`
- 采集动作序列并计算 OOD 与策略熵

---

## 6. 指标定义与解释（答辩重点）

### 6.1 主性能指标

- `Raw Return`：环境真实累计奖励
- `Normalized Score`：归一化得分
  - 公式：`100 * (raw - random) / (expert - random)`
  - 再裁剪到 `[0, 100]`
- `IQM`：四分位均值（更鲁棒）

### 6.2 训练动态指标

- `best`：训练回调评估中的最高回报
- `final`：训练回调最后一次评估回报
- `convergence_step`：首次达到 `0.9 * best` 的 step
- `final_vs_best_ratio`：末段平均与峰值比值

说明：若回报有负值，`final_vs_best_ratio` 可能出现负数或大幅波动，需结合任务性质解释。

### 6.3 内部行为指标

- `Action Entropy`：动作分布熵
- `Action Smoothness`：相邻动作变化幅度（离散动作为一阶差分绝对值均值）
- `OOD Ratio`：动作分布偏移分数（JS divergence 形式，值越大表示与离线数据动作分布差异越大）
  - 离散：策略动作分布与数据集动作分布的 JS divergence
  - 连续：逐维直方图分布与数据集对比后的 JS divergence 均值
- `Policy Entropy`：策略采样动作的经验熵

### 6.4 各指标计算公式（论文可直接引用）

以下记号用于公式说明：

- 单次评估 episode 回报记为 \(R_i\)
- 评估 episode 总数为 \(N\)
- 归一化随机/专家参考回报分别为 \(R_{rand}, R_{expert}\)
- 训练回调评估序列记为 \(\{r_t\}_{t=1}^T\)
- 动作序列记为 \(\{a_t\}_{t=1}^L\)

1) `Raw Return`

\[
R_i = \sum_{t=1}^{T_i} r_t
\]

2) `Normalized Score`

\[
S_i = 100 \cdot \frac{R_i - R_{rand}}{R_{expert} - R_{rand}},\quad S_i \leftarrow \text{clip}(S_i, 0, 100)
\]

3) `Mean / Std / Median`

\[
\text{Mean}=\frac{1}{N}\sum_{i=1}^N S_i,
\quad
\text{Std}=\sqrt{\frac{1}{N}\sum_{i=1}^N(S_i-\text{Mean})^2},
\quad
\text{Median}=\text{median}(\{S_i\})
\]

4) `IQM`（Interquartile Mean）

- 将 \(\{S_i\}\) 排序后，仅保留 \([25\%,75\%]\) 区间样本并求均值。

5) `best / final / variance / std`（训练动态）

\[
\text{best}=\max_t r_t,
\quad
\text{final}=r_T,
\quad
\text{variance}=\text{Var}(\{r_t\}),
\quad
\text{std}=\sqrt{\text{variance}}
\]

6) `convergence_step`

- 设阈值 \(\tau = 0.9 \cdot \max_t r_t\)
- 在训练回调序列中，取首次满足 \(r_t \ge \tau\) 的 step 作为收敛步

7) `final_vs_best_ratio`

- 取最后 10% 回调点平均值 \(\bar r_{tail}\)，再与 \(|best|\) 比值：

\[
\text{final\_vs\_best\_ratio} = \frac{\bar r_{tail}}{\max(|best|, 10^{-6})}
\]

8) `Action Entropy`

- 离散动作：统计动作频率 \(p(a)\)，计算 Shannon entropy

\[
H_{action}=-\sum_a p(a)\log p(a)
\]

- 连续动作：对前若干维构造直方图/多维直方图后同样计算熵。

9) `Action Smoothness`

- 连续动作：

\[
\frac{1}{L-1}\sum_{t=2}^{L} \|a_t-a_{t-1}\|_2
\]

- 离散动作：

\[
\frac{1}{L-1}\sum_{t=2}^{L}|a_t-a_{t-1}|
\]

10) `OOD Ratio`（已改造为“动作分布偏移分数”）

- 离散动作：策略动作分布与数据集动作分布的 Jensen-Shannon divergence (JSD)

\[
JSD(P,Q)=\frac{1}{2}KL(P\|M)+\frac{1}{2}KL(Q\|M),\; M=\frac{P+Q}{2}
\]

- 连续动作：逐维做直方图，计算每一维 JSD 后取均值。

11) `Policy Entropy`

- 与 `Action Entropy` 类似，但针对策略 rollout 的动作分布单独估计，用于衡量策略不确定性/多样性。

### 6.5 排名方法（每个维度如何排序）

在论文与答辩中建议明确“高优还是低优”后再做排名：

- 越高越好：`Normalized Score`, `IQM`, `Raw Return`, `final_vs_best_ratio`（接近 1 更稳）
- 越低越好：`Std`, `Convergence Step`, `Train Time (s)`
- 需结合任务解释：`OOD Ratio`, `Action Entropy`, `Policy Entropy`, `Action Smoothness`

对于“需结合任务解释”的指标，建议以主指标（Normalized/IQM）分层后再比较，避免单独以某一行为指标决定优劣。

### 6.6 Jupyter 中按“各维度”自动排名（可直接使用）

```python
import pandas as pd
import numpy as np
from pathlib import Path

base = Path("evaluation_results_thesis_v2/tables")
df_atari = pd.read_csv(base / "atari_full_results.csv")
df_mujoco = pd.read_csv(base / "mujoco_full_results.csv")
df = pd.concat([df_atari.assign(EnvType="Atari"), df_mujoco.assign(EnvType="MuJoCo")], ignore_index=True)

num_cols = [
    "Normalized Score", "Std", "Raw Return", "Raw Std", "IQM",
    "Best Return", "Final Return", "Convergence Step", "Final/Best Ratio",
    "Train Time (s)", "Action Entropy", "OOD Ratio", "OOD Ratio (6dp)", "Policy Entropy"
]
for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# 每个维度的排序方向（True 表示升序，即越小越好）
metric_order = {
    "Normalized Score": False,
    "IQM": False,
    "Raw Return": False,
    "Std": True,
    "Convergence Step": True,
    "Train Time (s)": True,
    "Final/Best Ratio": False,
    "OOD Ratio": True,
    "Policy Entropy": False,
    "Action Entropy": False,
}

def rank_by_metric(df_in, metric, ascending):
    t = (
        df_in.groupby(["EnvType", "Algorithm"], as_index=False)[metric]
        .mean()
        .sort_values(["EnvType", metric], ascending=[True, ascending])
    )
    t["Rank"] = t.groupby("EnvType")[metric].rank(method="min", ascending=ascending).astype(int)
    return t

rank_tables = {}
for m, asc in metric_order.items():
    if m in df.columns:
        rank_tables[m] = rank_by_metric(df, m, asc)

# 示例：查看主指标与鲁棒指标排名
display(rank_tables["Normalized Score"])
display(rank_tables["IQM"])

# 导出所有维度排名
out_dir = Path("thesis_tables_thesis_v2/metric_rankings")
out_dir.mkdir(parents=True, exist_ok=True)
for m, t in rank_tables.items():
    fname = m.replace("/", "_").replace(" ", "_")
    t.to_csv(out_dir / f"ranking_{fname}.csv", index=False, encoding="utf-8-sig")
print("Saved to", out_dir)
```

---

## 7. 输出文件结构

以 `evaluation_results_thesis_v2/` 为例：

- `figures/`
  - `*_performance_comparison.png`
  - `*_performance_with_std.png`
  - `*_convergence_speed.png`
  - `*_learning_curves.png`
  - `*_internal_metrics.png`
  - `*_training_variance.png`
  - `*_final_vs_best.png`
  - `*_iqm_comparison.png`
- `tables/`
  - `atari_full_results.csv`
  - `mujoco_full_results.csv`
  - `*_iqm_results.csv`
  - `*_summary.csv`
  - `*_results.json`
- `all_results.json`
  - v2 下包含 `per_seed`（用于显著性检验）

---

## 8. 常见现象与排查建议

### 8.1 Atari 部分算法分数为 0

可能原因：

- 奖励稀疏（尤其 BattleZone/Breakout）
- 数据覆盖不足（`MAX_ATARI_EPISODES` 太小）
- 训练预算不足
- 归一化裁剪导致低分映射为 0

建议：

- 用 `evaluation_thesis_v2.py` 而不是 full 默认参数
- 关注 IQM 与多 seed 统计，不看单次 episode

### 8.2 回调打印的 `Epoch x: y` 跳变很大

- 这是训练中在线评估的“少量 episode 平均 raw return”
- 不是 loss，样本数小会抖动明显

### 8.3 OOD 显示 0.0000

- 可能是值非常小被四舍五入
- 查看 `OOD Ratio (6dp)` 列确认真实数值

---

## 9. 答辩建议（如何讲这套系统）

建议按以下结构讲：

1. 研究问题：离线 RL 算法跨任务性能差异与归因
2. 实验设计：Atari + MuJoCo、多算法、多 seed
3. 工程实现：统一训练评估管线 + 自定义离散 DT
4. 指标体系：性能、稳定性、行为统计、OOD
5. 结果结论：总体排名 + 类别对比 + 显著性检验
6. 失败案例分析：低分数据集的原因与改进方向

建议重点展示：

- `thesis_tables_thesis_v2/03_overall_algo_summary.csv`
- `thesis_tables_thesis_v2/04_category_summary.csv`
- `thesis_significance_v2/significance_vs_baseline.csv`
- `paper_analysis_template.md`（作为讲稿底稿）

---

## 10. 一键命令备忘

```bash
# 1) 论文终版实验
python evaluation_thesis_v2.py

# 2) 论文汇总表
python analyze_results_for_thesis.py --input evaluation_results_thesis_v2/all_results.json --outdir thesis_tables_thesis_v2

# 3) 显著性检验
python significance_analysis.py --input evaluation_results_thesis_v2/all_results.json --outdir thesis_significance_v2 --metric Mean --baseline CQL

# 4) 论文分析草稿
python generate_paper_analysis_template.py --tables thesis_tables_thesis_v2 --sig thesis_significance_v2 --out paper_analysis_template.md
```
