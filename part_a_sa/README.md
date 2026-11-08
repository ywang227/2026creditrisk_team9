# Part A — 标准法（SA）

这个目录放 Pair A 的东西：一个能一次跑出 K_SA 的 script，和（如果需要）一个逐步查看的 notebook。
命名跟 Part B 对齐就行，例如 `run_sa.py`。

## 从 core 拿什么

`core` 是三个模型共用的接口，不要自己再读一遍 CSV 或自己写一套校验：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import load_inputs, validate_inputs, position_losses

universe, positions = load_inputs(ROOT / "data_v1")
```

- `load_inputs(data_dir)` 读 `universe.csv` + `portfolio.csv` 并跑完整校验，返回两个 DataFrame。
- `validate_inputs(universe, positions)` 单独校验你自己构造的头寸表（集中度、对冲情景等）。
- SA 要用的列都在这两张表里：`rw_sa`、`lgd_sa`、`notional_usd`、`notional_signed_usd`、
  `pnl_usd`、`rating_final`、`block`，以及 `data_v1/cdx_members.csv` 的指数成分（穿透拆分）。

`core` 里的模拟和 VaR/ES 那套（`simulate_defaults`、`var_es`、`bootstrap_intervals`）是
copula 用的，SA 不需要。

## 符号约定（别重新定义）

`direction` 是**违约风险方向**，不是买卖方向：`LONG` = 违约时亏损（持有债券、卖出保护），
`SHORT` = 违约时盈利（买入保护）。`notional_usd` 永远为正，`notional_signed_usd` 带符号。

SA 的 JTD 按 `data_v1/README.md`：`JTD_long = max(lgd_sa * N + pnl, 0)`，
`JTD_short = min(lgd_sa * N + pnl, 0)`，N 用 `notional_usd`。

## 输出约定

写到仓库根的 `results/`，文件名 `results_SA_<scenario>.csv`（汇总一行）+
`results_SA_<scenario>_issuers.csv`（每家一行）。三个模型共用这一个目录，最终报告要把
SA / GAUSS / T 并排比较。汇总列参考 `results/results_GAUSS_base.csv`：`capital_usd` 对 SA
就是 K_SA，`es_usd` / `ci_*` / `n_sims` / `seed` 留空。

## 数据纪律

`data_v1/` 是已发布的只读快照（估值日 2026-10-14），**不要在本地改它的 CSV**。发现数据问题
告诉数据负责人，由其改 `data_v1/scripts/` 里的脚本重跑并发布 v2。
