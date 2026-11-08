# Part C — Student-t copula

## 最重要的一件事：引擎不在这个目录里

**不要在这里另写一套 t copula 引擎。** `core/copula.py` 已经是 Gaussian 和 Student-t 的
共用引擎，T 的接入点只有**两个函数里的两个分支**，现在都明确抛 `NotImplementedError`，
并且 `tests/test_copula.py::InterfaceTests` 钉着这个行为（你实现完要把那条测试改掉）。

这个目录放的是：`run_t.py`（跑情景、出 capital，照 `part_b_gauss/run_gauss.py` 的样子写）
和你自己的 notebook。

## 两个要改的分支

### 1. `core/copula.py` 的 `default_thresholds()`

阈值改用 t 分布的分位数，保持目标 PD 不变：

```python
if model == "T":
    from scipy.stats import t
    return t.ppf(pd_1y, df=nu)
```

### 2. `core/copula.py` 的 `draw_latent_variables()`

先生成**和 Gaussian 完全一样**的相关潜变量，然后每个情景抽一个卡方缩放：

```python
latent = market * a + sector * b + residual * residual_loading   # 与 GAUSS 相同
if model == "T":
    scale = np.sqrt(scale_rng.chisquare(nu, size=(size, 1)) / nu)
    latent = latent / scale        # 注意 size=(size, 1)：整行共享一个缩放
```

**同一个情景（同一行）的所有发行人必须共享这一个缩放值**，不能每家单独抽 —— 每家单独抽会
把尾部相关性抽掉，退化成边际 t 而不是 t copula。`scale_rng` 已经从
`SeedSequence(seed).spawn(2)` 分出来并一路传进来了，专门留给这一步，直接用。

下游的损失、VaR/ES、bootstrap、发行人/block 归因、CSV 输出全部原样复用，不用动。

## 自由度 ν

`data_v1/nu_estimate.csv` 是**键值形式**，不是一行普通参数表：

```python
import pandas as pd
nu_values = pd.read_csv(ROOT / "data_v1/nu_estimate.csv", index_col=0).iloc[:, 0]
nu = float(nu_values.loc["nu_hat"])   # 约 9.552036，95% 区间 [9.098, 10.053]
```

## 从 core 拿什么

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import load_inputs, run_model, save_results

universe, positions = load_inputs(ROOT / "data_v1")
result = run_model(universe, positions, model="T", nu=nu, scenario="base",
                   n_sims=1_000_000, seed=772, recovery=0.40)
save_results(result, ROOT / "results")
```

`result` 是普通字典：`summary`（dict）、`issuers` / `blocks`（DataFrame）、
`losses`（每个情景的组合损失数组）。

## 实现完要补的验证

1. **PD 不变**：模拟违约频率仍对得上 `universe.csv` 的 `pd_1y`（照
   `part_b_gauss/validate_gauss.py::check_default_probabilities` 的做法）。
2. **大 ν 收敛到 Gaussian**：ν = 1000 时 VaR/ES 应该接近 GAUSS 基准（71.368 / 94.830 百万美元）。
3. **尾部相关性**：同 ν 下 T 的联合违约比 Gaussian 多，ES/VaR 比值更大。
4. **ν sweep**：至少跑 ν = 4、9.55、30，和 Gaussian 并排比。

## 输出约定

写到仓库根的 `results/`，文件名 `results_T_<scenario>.csv`，情景名照 data spec
（`base`、`nu_4` 等）。`save_results()` 会按 `model` + `scenario` 自动命名，不用自己拼。

## 数据纪律

`data_v1/` 是已发布的只读快照，不要改它的 CSV。
