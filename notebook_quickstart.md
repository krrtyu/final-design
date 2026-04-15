# Jupyter Notebook 快速运行指南

下面的内容可以直接按 cell 粘贴到 Notebook 里执行。

```python
# Cell 1: 检查 Python 版本
import sys
print(sys.version)
```

```python
# Cell 2: 安装依赖（Notebook 内）
import sys
import subprocess

packages = [
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "scipy",
    "scikit-learn",
    "gymnasium[accept-rom-license]",
    "ale-py",
    "minari",
    "torch",
    "d3rlpy",
]

subprocess.check_call([sys.executable, "-m", "pip", "install", *packages])
```

```python
# Cell 3: 验证 Atari 环境（可选）
from check_atari_env import check_ale_py
check_ale_py()
```

```python
# Cell 4: 运行 quick 版本
from evaluation_quick import main
main()
```

```python
# Cell 5: 运行 full 版本（耗时更长）
from evaluation_full import main
main()
```

```python
# Cell 5.1: 运行论文版配置（推荐）
import evaluation_thesis
evaluation_thesis.apply_thesis_config()

from evaluation_full import main
main()
```

```python
# Cell 5.2: 运行论文版终版配置（推荐最终结果）
import evaluation_thesis_v2
evaluation_thesis_v2.apply_thesis_v2_config()

import evaluation_full
evaluation_full.main()
```

```python
# Cell 6: 生成论文可用表格（quick 或 full 二选一）
import sys
import subprocess

subprocess.check_call([sys.executable, "analyze_results_for_thesis.py", "--mode", "full"])
```

```python
# Cell 7: 在 Notebook 展示图像并附说明
from thesis_notebook_helpers import show_performance_section, show_ranking_table

show_performance_section(mode="full")
show_ranking_table(mode="full")
```

结果目录：

- quick: `evaluation_results_quick/`
- full: `evaluation_results_full/`
