# MF772 Gaussian copula 实现说明

本部分实现 project plan 中 Pair B 负责的 Gaussian copula：一年违约模拟、99.9% VaR 和 ES、bootstrap 区间、发行人贡献、相关性检查和回收率测试。`copula.py` 同时作为后续 Student-t copula 和实验 runner 的公共接口。

代码使用普通函数、pandas 表格和 NumPy 数组，按“读数据 → 算发行人损失 → 模拟违约 → 计算风险 → 保存结果”的顺序组织。

## 从 Jupyter Notebook 开始阅读

`Gaussian_Copula_Exploration.ipynb` 是按探索过程编排的完整版本：先查看真实数据，手算一笔债券与同名 CDS，再观察因子和违约标记，用十个数字理解 VaR/ES，之后才运行百万次模拟、bootstrap、敏感性分析及验证。每节包含中文解释和中间结果，已保留实际运行输出。

Notebook 内包含全部核心计算代码，不依赖导入本项目的 `.py` 文件；仍需同级的 `data_v1` 数据包。安装并打开：

```powershell
python -m pip install -r requirements-notebook.txt
jupyter notebook Gaussian_Copula_Exploration.ipynb
```

选择 Python 内核后，从上到下运行，或使用 Restart Kernel and Run All。正式参数位于第一节：100 万次模拟、200 次 bootstrap。Notebook 输出另存于 `results/notebook`。下文脚本版本继续保留，供组员运行和对照。

## 数据和文件

直接读取现有 `data_v1`，不改写已发布的 CSV。计划早期提到 `positions.csv`，当前数据包对应文件是 `portfolio.csv`。实际基础账簿有 115 笔头寸、105 家发行人，包括 60 笔 IG 债券、40 笔 HY 债券、10 笔卖出 CDS 保护和 5 笔买入保护。实现使用这份账簿，而不是重新按早期计划中的 50/35 个债券名称选名。

| 文件 | 作用 |
| --- | --- |
| `Gaussian_Copula_Exploration.ipynb` | 带中文探索过程、中间结果和图表的完整 Notebook |
| `copula.py` | 公共模拟引擎、风险统计、发行人损失、CSV 输出 |
| `run_gaussian.py` | Gaussian 基准和敏感性情景的运行入口 |
| `correlation_checks.py` | 理论相关性、股票相关性比较、2020 年载荷重估 |
| `validate_gaussian.py` | PD、潜变量相关性、Vasicek 和小账簿验证 |
| `tests/test_copula.py` | 损失方向、离散 ES、接口和输入检查等单元测试 |
| `data_v1/universe.csv` | 全部 225 家发行人的 PD、载荷、行业等信息 |
| `data_v1/portfolio.csv` | 基础账簿每笔头寸及其当前估值 |
| `results/` | 运行得到的表格和图 |

## 运行方法

在项目目录打开终端，安装依赖后运行：

```powershell
python -m pip install -r requirements.txt
python run_gaussian.py
```

默认参数是 1,000,000 次模拟、随机种子 772、99.9% 置信水平、200 次 bootstrap，基准回收率为 40%。先检查程序是否能运行时，可以降低模拟次数：

```powershell
python run_gaussian.py --n-sims 20000 --n-bootstrap 30 --output-dir results/smoke
```

小规模运行只适合检查代码流程，正式的 99.9% 尾部结果使用计划要求的 100 万次模拟。

```powershell
python run_gaussian.py --scenario all
python validate_gaussian.py
python -m unittest discover -s tests -v
```

`--scenario all` 依次运行以下情景；也可以用 `--scenario` 单独选择一项。

| 情景 | 相对基准的变化 |
| --- | --- |
| `base` | 40% 回收率，使用 v1 载荷 |
| `lgd75` | 回收率改为 25%，即 LGD 75% |
| `load_up25` | a、b 同时乘以 1.25，系统方差上限 0.95 |
| `load_down25` | a、b 同时乘以 0.75 |
| `load_2020` | 用 2020 年周收益重新估计载荷 |

`load_2020` 需要 `data_v1/inputs/equity_weekly.csv`。`--data-dir`、`--output-dir`、`--seed` 和 `--batch-size` 可以调整输入目录、输出目录、种子和分批大小。重新运行会覆盖同名结果文件。

## 损失如何计算

`direction` 表示违约风险方向：LONG 在违约时亏损，包括持有债券和卖出保护；SHORT 在违约时盈利，包括买入保护。`notional_usd` 始终为正，`notional_signed_usd` 对 LONG 为正、SHORT 为负。

每笔头寸的违约损失为：

```text
loss_if_default = (1 - recovery) * notional_signed_usd + pnl_usd
```

这里的损失是从估值日当前价值到违约结算价值的下降。债券的 `pnl_usd` 是净价市值减去面值；CDS 的 `pnl_usd` 是对持有人的当前盯市价值。模型不计应计利息、未来票息或 CDS 保费持有收益，也不模拟未违约时的市场价值变化。

同一发行人的所有头寸先相加，再使用同一个违约事件。例如，同面值债券和买入保护会抵消名义本金对应的 LGD 部分，但仍保留两笔头寸当前估值形成的净 P&L。净损失可以为负，不将对冲收益截为零。

## Gaussian 模拟的步骤

每个情景抽取一个市场标准正态因子、每个行业一个独立标准正态因子，以及每家发行人一个独立标准正态残差。发行人 i 的潜变量为：

```text
X_i = a_i * market + b_i * sector_i + sqrt(1 - a_i^2 - b_i^2) * residual_i
```

当 `X_i < norm.ppf(pd_1y_i)` 时，发行人在未来一年内违约。所有发行人的违约损失相加，就是该情景的组合损失。同业名称的理论潜变量相关性为 `a_i*a_j + b_i*b_j`，不同行业为 `a_i*a_j`。这是潜变量相关性，不是二元违约指标的相关性。

所有情景保持完整的 225 家发行人，并按 `issuer_id` 排序；行业也采用固定排序。使用相同种子可以让不同回收率、载荷或头寸方案共享基础正态随机数。分批运行用于控制临时数组的内存大小，不改变 Gaussian 随机数序列。比较情景时不要删除暂时没有头寸的发行人。

## VaR 和 ES 的口径

`capital_usd` 就是 99.9% VaR，没有再减去预期损失。VaR 使用经验分布的反函数，即达到指定累计概率的最小损失值。

ES 平均最差的 0.1% 情景；如果边界不足一个完整情景，使用相应比例。边界损失相同时，贡献计算对这些情景均分权重。这避免了直接取 `loss >= VaR` 在离散损失分布中把过多情景纳入尾部。

`contribution_usd` 是发行人在组合 ES 尾部中的平均损失贡献，所有发行人之和等于 ES。block 表也使用同一个组合尾部，因此各 block 之和等于 ES。`incremental_var_usd` 是“完整组合 VaR 减去移除该发行人全部头寸后的 VaR”，使用相同模拟情景；这些增量通常不能相加得到组合 VaR。

Bootstrap 对已模拟的组合损失分布重新抽样，输出百分位法 95% 区间。代码先合并相同损失值，再抽取多项分布计数，这与普通非参数 bootstrap 等价。区间只反映固定输入下的 Monte Carlo 抽样误差，不包含 PD、载荷或回收率估计的不确定性。

## 输出文件

数据说明提出一个 CSV 同时放汇总和发行人两张表。为便于 pandas 和团队 runner 读取，这里分成结构一致的独立 CSV：

| 文件示例 | 内容 |
| --- | --- |
| `results_GAUSS_base.csv` | 一行情景汇总 |
| `results_GAUSS_base_issuers.csv` | 每家发行人的 ES 贡献、增量 VaR、模拟 PD |
| `results_GAUSS_base_blocks.csv` | 每个账簿模块的 ES 贡献 |
| `gaussian_summary.csv` | 本次运行全部情景的汇总 |
| `convergence_GAUSS_base.csv` 和 `.png` | 相同模拟序列不同前缀长度的 VaR、ES |
| `top_issuers_GAUSS_base.png` | ES 贡献最大的十家发行人 |
| `loading_summary.csv` | 各行业载荷及系统方差概况 |
| `equity_correlation_pairs.csv` | 理论与股票样本相关性的逐对比较 |
| `loadings_2020.csv` | 2020 情景使用的载荷与来源 |

汇总中的 `ci_lo_usd`、`ci_hi_usd` 是 VaR 区间；`es_ci_lo_usd`、`es_ci_hi_usd` 是 ES 区间。`n_sims`、`seed`、`n_bootstrap`、`recovery` 和运行时间等字段用于复现。

## 验证检查与数据限制

本次正式运行使用 Python 3.13.9、NumPy 2.4.1、pandas 3.0.0、SciPy 1.17.0。固定种子 772，每个情景 100 万次模拟、200 次 bootstrap。结果单位为百万美元：

| 情景 | 99.9% VaR | 99.9% ES |
| --- | ---: | ---: |
| base | 71.368 | 94.830 |
| lgd75 | 90.868 | 120.843 |
| load_up25 | 114.977 | 159.237 |
| load_down25 | 43.972 | 54.653 |
| load_2020 | 146.460 | 205.584 |

基准 VaR 的 bootstrap 95% 区间为 [70.132, 72.448]，ES 区间为 [92.868, 96.630] 百万美元。14 项单元测试和 5 项数值验证全部通过。完整中文说明见 `docs/Gaussian_Copula_Implementation_CN.pdf`。

`validate_gaussian.py` 将结果写入 `validation_checks.csv`、`validation_pd.csv` 和 `validation_latent_correlation.csv`。检查内容包括模拟 PD 与目标 PD、潜变量样本相关性与理论相关性、均匀组合的 Vasicek 对照，以及十家发行人账簿的完整运行。单元测试另外检查确定性的计算细节。股票样本相关性与模型不完全一致是模型拟合差异，不应和随机数引擎是否正确混为一谈。

v1 中部分载荷来自同行中位数，而非该发行人自身回归；这些来源保存在 `loading_source`。Communications 使用 XLC，直接回归从 2018 年 6 月 29 日开始，实际为 433 周，不能表述为所有载荷均使用十年回归。股票相关性比较记录每对名称的实际周数和代理股票代码。

2020 载荷沿用 v1 的直接估计资格，在 2020 年至少有 26 周完整收益时重新回归；其他名称使用压力窗口的同行中位数。负载荷设为零，系统方差封顶为 0.95。该结果是较短样本下的敏感性测试。

`portfolio.csv` 的 `isin` 列存在源脚本误写方法对象形成的字符串。pandas 可以读取该 CSV，模型不使用这列，因此无需修改发布数据。未来若使用 ISIN 进行债券匹配，应由数据负责人修复并发布新版本。

## 给 Student-t 和实验 runner 的接口

公共调用如下，返回普通字典，方便后续代码直接使用：

```python
from copula import load_inputs, run_model, save_results

universe, positions = load_inputs("data_v1")
result = run_model(universe, positions, model="GAUSS", scenario="base",
                   n_sims=1_000_000, seed=772, recovery=0.40)
save_results(result, "results")
# result["summary"]: 汇总字典
# result["issuers"]、result["blocks"]: DataFrame
# result["losses"]: 每个模拟情景的组合损失数组
```

目前 `model="T"` 明确抛出 `NotImplementedError`；尚未生成 Student-t 或 SA 结果。Student-t 接入只需完成 `default_thresholds()` 和 `draw_latent_variables()` 的 T 分支：

1. 阈值改用 `scipy.stats.t.ppf(pd_1y, df=nu)`，保持目标 PD 不变。
2. 先生成同样的相关 Gaussian 潜变量。每个情景用 `scale_rng.chisquare(nu)` 抽取一个独立值，将这一整行潜变量除以 `sqrt(chi2_draw / nu)`。同一行所有发行人共享这个缩放，不能每家单独抽取。
3. 复用现有损失、VaR、ES、bootstrap 和输出代码；补充 PD 不变、大自由度接近 Gaussian、尾部相关性和 ν sweep 验证。

`nu_estimate.csv` 是键值形式，不是一行普通参数表；可这样取当前估计值：

```python
import pandas as pd
nu_values = pd.read_csv("data_v1/nu_estimate.csv", index_col=0).iloc[:, 0]
nu = float(nu_values.loc["nu_hat"])  # 约 9.552036
```

Pair A 后续提供的集中度或 CDS 对冲头寸，可以直接作为新的 `positions` 传入 `run_model()`，或用 `--positions` 读取；评级下调后的 PD 应修改 `universe` 副本中的 `pd_1y`。CDX 先拆成发行人 CDS 头寸，所有情景继续使用同一完整发行人集合。这些实验的具体选名和头寸构建仍由对应负责人完成。

## 提交代码

数据包含有许可数据。按 project plan 提交或分享时，只提交代码、依赖说明和获准分享的结果，不重新分发 `data_v1` 或包含原始数据的 ZIP。
