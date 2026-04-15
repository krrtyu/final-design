# 毕业设计性能比较工作流

## 1) 运行实验

快速版:

```bash
python evaluation_quick.py
```

完整版:

```bash
python evaluation_full.py
```

论文版（推荐）:

```bash
python evaluation_thesis.py
```

论文版终版（推荐用于最终论文图表与统计检验）:

```bash
python evaluation_thesis_v2.py
```

## 2) 生成论文表格和报告

对 quick 结果分析:

```bash
python analyze_results_for_thesis.py --mode quick
```

对 full 结果分析:

```bash
python analyze_results_for_thesis.py --mode full
```

若使用论文版终版结果（v2）：

```bash
python analyze_results_for_thesis.py --input evaluation_results_thesis_v2/all_results.json --outdir thesis_tables_thesis_v2
```

## 2.1) 运行显著性检验（可选但推荐）

```bash
python significance_analysis.py --input evaluation_results_thesis_v2/all_results.json --outdir thesis_significance_v2 --metric Mean --baseline CQL
```

## 2.2) 自动生成论文分析草稿（推荐）

```bash
python generate_paper_analysis_template.py --tables thesis_tables_thesis_v2 --sig thesis_significance_v2 --out paper_analysis_template.md
```

输出目录默认分别为:

- `thesis_tables_quick/`
- `thesis_tables_full/`

其中 `performance_report.md` 会包含图片路径和解释说明。

## 3) 在 Jupyter 中展示图片与说明

```python
from thesis_notebook_helpers import show_performance_section, show_ranking_table

# 展示 full 结果图与说明
show_performance_section(mode="full")

# 展示 full 的数据集排名表
show_ranking_table(mode="full")
```

## 4) 论文写作建议

- 优先使用 `thesis_tables_full/03_overall_algo_summary.csv` 作为主结论表。
- 使用 `thesis_tables_full/04_category_summary.csv` 讨论 model-free / model-based / transformer 三类方法差异。
- 对异常值数据集，结合 `*_learning_curves.png` 与 `*_internal_metrics.png` 做归因分析。
