# Bloomberg 导出清单 — 2026-10-14

**T = 2026-10-14（周三）。所有价格和报价都取这一天的收盘。**
拿不到当天的，取 T 之前最近一个交易日，并把实际日期填进该行的 `*_date` 列。

**原始导出件一律存进 `data/raw/`，不要改动。** 清洗由 `scripts/clean_bloomberg.py` 做
（我在你拿回样本后写）。只要原件在，处理过的 CSV 随时能重建。

统一约定：UTF-8 逗号分隔，第一行是列名，日期 `YYYY-MM-DD`，
spread 用 bp，债券价格按每 100 面值，金额 USD mm，PD/回收率写小数（`0.0015` 不写 `0.15%`）。
**主键 `issuer_id` = Bloomberg 发行人 ticker，四份文件必须拼写完全一致。**

---

## 1 ▸ CDX 成分名单 → `issuers.csv`（约 225 行）

> 今天最该先拉的就是这份 —— 它不是价格数据，第 2、3、5 份都要照着它的名单去拉。

**怎么找：** `CDX IG CDSI GEN 5Y Corp` 和 `CDX HY CDSI GEN 5Y Corp` → `DES` → `Members`（或 `MEMB`），
确认是 **当期系列（on-the-run）**，导出成分表。备选：S&P Global (Markit) 官网的 index annex。

| 要导的列 | Bloomberg 字段 / 来源 | 例 |
|---|---|---|
| `issuer_id` | 发行人 ticker | `ABC` |
| `issuer_name` | 公司名 | `ABC Corp` |
| `index` | 这个名字来自哪个指数 | `IG` / `HY` |
| `series` | 当期系列号 | `45` |
| `sector` | **BICS level-1** 行业 | `Consumer Discretionary` |
| `equity_ticker` | 上市股票代码，没有留空 | `ABC` |

**回来后我们再填两列：** `sector_etf`（按下表机械映射）、`block`（选组合时填，没选中的填 `NA`）。

**行业 → ETF 对应表（SPDR Select Sector）**

| BICS 行业 | ETF | BICS 行业 | ETF |
|---|---|---|---|
| Communications | `XLC` | Health Care | `XLV` |
| Consumer Discretionary | `XLY` | Industrials | `XLI` |
| Consumer Staples | `XLP` | Materials | `XLB` |
| Energy | `XLE` | Real Estate | `XLRE` |
| Financials | `XLF` | Technology | `XLK` |
| Utilities | `XLU` | | |

> 没有股票代码的名字（常见于 HY 的私有化/被收购主体），在 `equity_proxy` 列填**母公司股票代码**；
> 连母公司都没有就填 `SECTOR_AVG`，模型会用该行业 ETF 代替。这列可以回来再补。

---

## 2 ▸ 评级与代表性债券 → `bonds.csv`（约 100 行，每名一只）

**怎么找：** 对每个入选发行人 `<ticker> Corp` → `SRCH` / `BOND SEARCH`，按下面条件筛，导出。

**选债条件**

- 美元计价 · **固定利率** · **senior unsecured** · **不可转债**
- 剩余期限 **3–7 年**
- 存量 **≥ $500mm**
- 多只都符合 → 取剩余期限**最接近 5 年**的那只
- 一只都不符合 → 放宽到 2–10 年，并在 `note` 列写明原因

| 列 | Bloomberg 字段 | 例 |
|---|---|---|
| `issuer_id` | 同 `issuers.csv`，拼写必须一致 | `ABC` |
| `isin` | `ID_ISIN` | `US0001AA1234`（12 位） |
| `coupon` | `CPN`，百分数 | `4.75` |
| `maturity` | `MATURITY` | `2031-01-15` |
| `seniority` | `PAYMENT_RANK` → `SENIOR` / `SUB` | `SENIOR` |
| `amt_outstanding` | `AMT_OUTSTANDING`，USD mm | `1500` |
| `price_clean` | `PX_LAST`，**净价**，每 100 面值 | `96.40` |
| `accrued` | `INT_ACC`，应计利息，每 100 | `1.12` |
| `rating_sp` | `RTG_SP`，**发行人长期评级** | `BB+` |
| `rating_moody` | `RTG_MOODY` | `Ba1` |
| `price_date` | 实际取价日 | `2026-10-14` |

**评级规则：** 用 S&P 长期发行人评级，**保留 +/−**。没有 S&P 的用 Moody's 换算
（`Baa2 → BBB`，`Ba1 → BB+`），并在 `note` 里注明换算过。
回来填 `rating_used` 列（最终采用的那个，S&P 标度）。

⚠️ **`price_clean` 要净价不是全价。** 全价 = 净价 + 应计，validator 会按 20–150 的区间查净价，
导错了会直接报错。

---

## 3 ▸ 单名 CDS + CDX 指数报价 → `cds.csv`（约 102 行）

**怎么找：** 单名 `<ticker> CDS USD SR 5Y Corp` → `DES` / `CDSW`；指数 `CDX IG CDSI GEN 5Y Corp`、`CDX HY CDSI GEN 5Y Corp`。

**合约规格：** 美元 · senior unsecured · 北美标准条款 **XR14** · **5Y** · 指数取当期系列 5Y。

| 列 | 内容 | 例 |
|---|---|---|
| `id` | 单名填 `issuer_id`；指数填 `CDX_IG` / `CDX_HY` | `ABC` |
| `type` | `SINGLE` / `INDEX` | `SINGLE` |
| `quote_unit` | `BP`（spread）或 `PRICE` | `BP` |
| `quote_5y_mid` / `_bid` / `_ask` | 5Y 报价 | `235 / 230 / 240` |
| `coupon_bp` | 标准息票：IG `100`，HY `500` | `500` |
| `recovery_quoted` | 报价用的回收率假设，通常 `0.40` | `0.40` |
| `doc_clause` | 合约条款 | `XR14` |
| `series` | **仅指数行**填系列号 | `45` |
| `quote_date` | 报价日 | `2026-10-14` |

⚠️ **`CDX_HY` 按价格报，不按 spread** —— 它的 `quote_unit` 填 `PRICE`，值类似 `94.75`。
`CDX_IG` 按 spread，填 `BP`。validator 会按这一列分流做区间检查，填反了会报错。

⚠️ **拿不到 bid/ask 就留空，绝对不要自己补。** 空着是合法的，validator 允许；
编出来的报价会污染 Extension 2 的对冲成本计算。

**可选（有余力再拉）：** `spread_1y / 2y / 3y / 7y / 10y` 期限结构，用于 bootstrap 隐含 PD 的 stretch goal。

---

## 4 ▸ 一年期违约率表 → `pd_table.csv`（17 行）

**来源：** S&P Global Ratings《Annual Global Corporate Default and Rating Transition Study》最新一版。
官网可能需注册；Bloomberg 或 BU 图书馆数据库也能找到。**PDF 原件存进 `data/raw/`，最终报告要引用。**

**取哪张表：** *Global corporate average cumulative default rates*，取 **year 1** 那一列，
样本期取报告里最长的（通常 1981 年起）。

**要 17 个档位（带修饰符）：**
`AAA, AA+, AA, AA-, A+, A, A-, BBB+, BBB, BBB-, BB+, BB, BB-, B+, B, B-, CCC/C`

> 报告只给大类（AAA/AA/A/…）而没有修饰符时，把大类的值套到每个修饰符上，
> 并在 `data/sources.md` 里写明这么做了。

| 列 | 内容 |
|---|---|
| `rating` | 评级档 |
| `pd_1y` | 报告原值，**写成小数**（`0.26%` → `0.0026`） |
| `source` | 报告年份 + 表号，如 `S&P 2026 study, Table 9` |

`pd_1y_floored` 列回来由脚本算（`max(pd_1y, 0.0003)`，MAR33 的 3bp 下限）。

---

## 5 ▸ 周度股价 → `equity_weekly.csv`（**不用 Bloomberg**）

这份从 Yahoo Finance 拉，等 `issuers.csv` 的名单定了之后我写脚本跑，你今天不用管。
窗口 **2016-10-07 → 2026-10-09**，523 个周五。

---

## 带回来之后

1. 原始导出件**原样**丢进 `data/raw/`
2. 告诉我每个文件叫什么、大概长什么样（有表头废话吗？分隔符？日期格式？）
3. 我据此写 `scripts/clean_bloomberg.py`，跑出 `data/` 下的三个 CSV
4. `python scripts/validate_data.py` 逐条告诉你还差什么

---

## 终端上的自查

- [ ] 四份文件的 `issuer_id` 能互相对上（拼写、大小写完全一致）
- [ ] 每个入选名字都有：评级、行业、债券、股票代码或 proxy
- [ ] 价格是**净价**，spread 是 **bp**，PD 是**小数**
- [ ] `CDX_HY` 的 `quote_unit = PRICE`，`CDX_IG` 的 `= BP`
- [ ] 所有 `*_date` 都是 `2026-10-14`（例外写进 `note`）
- [ ] 拿不到的报价**留空**，没有编过数
- [ ] 每份文件在 `data/sources.md` 登记：来源、拉取日、谁拉的、怎么拉的
