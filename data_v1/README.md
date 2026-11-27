# MF772 数据包 v1（估值日 2026-10-14）

三个模型（SA、高斯 copula、t copula）**只读本文件夹里的文件**，不直接读 Bloomberg / Yahoo 原始数据，
也不在本地修改这些 CSV。发现数据问题请告诉数据负责人，由其修改脚本、重跑并发布 v2。

## 文件

| 文件 | 内容 | 用在哪里 |
| --- | --- | --- |
| `portfolio.csv` | 基础账簿的全部头寸，一笔一行（115 笔，105 家发行人） | 三个模型 |
| `universe.csv` | 225 家 CDX 成分的评级、PD、风险权重、载荷 a 和 b、行业 | SA 用 `rw_sa`；copula 用 `pd_1y`、`a`、`b`、`sector` |
| `cdx_members.csv` | CDX.NA.IG / HY series 47 成分及权重（IG 每家 0.8%，HY 每家 1%） | 扩展 2 指数对冲的穿透拆分 |
| `nu_estimate.csv` | t copula 自由度：ν̂ = 9.55，95% 区间 [9.10, 10.05] | t copula |
| `pd_table.csv` | S&P 2025 研究 Table 26 一年违约率，含 3bp 下限 | 堕落天使测试时按新评级查 PD |
| `book.csv` | 选名结果（每家一行） | 参考 |
| `book_random.csv` | 20 组随机对照名单（`seed` × 100 家） | 稳健性检查 |
| `inputs/` | `issuers`、`bonds`、`cds`、`pd_table`、`equity_weekly`（523 周 × 221 个 ticker 的周度复权价格） | 重新估计载荷（2020 压力窗口、52 周重叠收益）和复现；日常建模不需要 |
| `scripts/` | `build_universe.py` → `estimate_nu.py` → `select_book.py` → `build_portfolio.py`，读 `inputs/`，按此顺序可完整重建（运行前把 `inputs/` 内的文件放到脚本旁的 `data/` 文件夹） | 复现 |

## 选名逻辑与依据（225 → 105 家）

基础账簿 = 100 家债券账簿（60 IG + 40 HY）+ 5 家仅以 CDS 形式持有的金融机构，全部来自 CDX.NA.IG / HY
series 47 的 225 个成分。核心原则：**账簿是 CDX 指数的缩小版**，名额按指数本身的行业 × 评级构成分配。
选名只用评级、行业、数据可得性和流动性，没有用任何资本数字、载荷或利差，规则在计算资本之前固定。

### 第一步：资格筛选（225 → 167）

| 条件 | 具体要求 | 依据 |
| --- | --- | --- |
| 有合格债券 | USD、固定利率、高级无担保、非可转债、存量 ≥ $500mm；剩余期限 3–7 年中最接近 5 年，没有时放宽到 2–10 年 | MAR22.12（LGD 按优先级）；对齐 CDS 标准 5 年期限 |
| 股票载荷可直接估计 | 自己的股票或同集团上市主体，≥ 515 周历史，美元计价，不是 PE 股东替代 | MAR33.20(2)：相关性须基于利差或上市股价，十年数据 |

被排除 58 家：只缺债券 23 家，只缺股票数据 22 家，两者都缺 13 家。它们仍保留 PD 和载荷，用于指数对冲的违约模拟。

- 评级取 S&P 与 Moody's 中较差者（MAR22.24 FAQ1），PD 用同一评级。
- IG/HY 按最终评级划分（BBB− 及以上为 IG），不按指数成员身份（MAR22.24 风险权重只看评级）。
  因此 CCL、F、OXY、VST（IG 指数成员）和 URI（HY 指数成员，S&P BBB− / Moody's Ba1）均计入 HY。

### 第二步：名额分配（按指数构成）

- IG 60 个名额按全部 IG 评级成分的"行业 × 评级档（AAA/AA/A/BBB）"比例分配；
  HY 40 个名额按 BB、B 级成分的"行业 × 评级档"比例分配（提案：HY 账簿为 BB、B 级债券）。最大余数法取整。
- 原始成分表显示两个指数都是**等权**（IG 每家 0.8%，HY 每家 1%），所以按家数分配就等于按指数权重分配。
- 约 100 家、60/40 的理由：60 家只占 IG 指数约一半，指数对冲在 SA 下才会产生账簿外空头（HBR 可测）；
  保留有限颗粒度（MAR33.29）；40 家 HY 可在 BB（15%）、B（30%）两档各放多家。

### 第三步：缺额顺延

某格候选不足时全部入选，缺的名额依次让给：同行业相邻评级档 → 同评级档其他行业 → 相邻评级档任意行业，
每次给相对指数最欠缺的格。实际只发生 3 次，均在 HY：Financials/B → Financials/BB，
Technology/B → Technology/BB，Technology/B → Energy/B。

### 第四步：格内排序（流动性）

1. CDS 报价类型：TWO_WAY > SINGLE > SHARED_CURVE > NONE（与 ICE 结算价相关系数分别为 0.997、0.59、0.20）
2. 自己的股票优先于母公司替代
3. 债券存量大者优先
4. 发行人代码字母序（只为结果唯一）

### 金融业 CDS 模块（10 家）

卖出保护：AIG、PRU、MET、RDN、ALL、LNC（保险），ALLY、AXP、PNC、COF（银行 / 消费金融）。
不受指数比例约束，刻意让金融业权重高于指数，测试行业集中度（EBA 2013 组合 21；MAR22.22 金融不单独成桶）。
其中 AIG、PRU、MET、RDN、ALLY 已在 IG 债券账簿中，另 5 家只以 CDS 形式出现。

### 结果与稳健性

- IG 各行业占比与指数偏差均在 2 个百分点以内。HY 中 Technology（2.5% vs 6.5%）、Industrials（2.5% vs 4.3%）、
  B 档（37.5% vs 44.1%）偏低，均因数据齐全的候选不足。
- BBB− 共 10 家（堕落天使测试）；59 家有 TWO_WAY 报价（基差组合候选）。
- `book_random.csv` 的 20 组随机名单格子和名额与主名单相同，格内随机抽取，与主名单重合 61%–72%，用于检查结论是否依赖具体名称。

### 依据类型汇总

| 规则 | 依据类型 |
| --- | --- |
| 名称范围 = CDX series 47；HY 只取 BB、B | 提案 |
| 债券条件、股票数据条件、较差评级、按评级分 IG/HY | 监管（MAR22.12、MAR33.20(2)、MAR22.24） |
| 名额按指数比例 | 数据事实（等权）+ 按比例分层抽样 |
| 模块化设计、金融模块 | 监管先例（EBA 2013） |
| 约 100 家、60/40、缺额顺延顺序、格内排序 | 研究设计选择，事先固定，并用随机名单做稳健性检查 |

完整论证见文档《MF772 基础账簿选名逻辑与依据》。

## 账簿构成（portfolio.csv）

| 模块 | 笔数 | 工具 | 方向 | 每笔名义本金 |
| --- | --- | --- | --- | --- |
| IG bond book | 60 | 债券 | LONG | $10mm |
| HY bond book | 40 | 债券 | LONG | $10mm |
| Financials CDS block | 10 | 卖出 5Y CDS 保护 | LONG | $10mm |
| CDS-bond basis | 5 | 买入 5Y CDS 保护（AMZN、VZ、WMT、F、YUM） | SHORT | $10mm |

基差组合 = 债券账簿中已有的该发行人债券 + 这里买入的保护，两者同为高级无担保，SA 下按同一债务人轧差（MAR22.19）。
总名义本金 $1,150mm，各情景保持不变。

**已知问题（2026-11-27 记录，暂不修改数据）：** `portfolio.csv` 100 行债券的 `isin` 列内容有误。原因是 `scripts/build_portfolio.py` 第 71 行写成了 `isin=b.isin`，取到的是 pandas 的 `Series.isin` 方法，应为 `isin=b["isin"]`。三个模型都不读这一列，结果不受影响；为免改动各次运行记录的输入哈希，冻结前不重新生成 `data_v1`，留待下一版数据修正。正确的 ISIN 见 `inputs/bonds.csv`。

## 数据对三个模型的支持

| 模型 | 需要什么 | 现有数据 | 状态 |
| --- | --- | --- | --- |
| A 标准法 SA | 名义本金、市值（算 P&L）、LGD、期限、评级→风险权重、指数成分（穿透拆分） | `portfolio.csv`（来自 `inputs/bonds.csv`）有净价和应计利息，100 只债券全部有价格；全部为高级无担保（LGD 75%），剩余期限都超过 2 年（不需要期限缩放）；`universe.csv` 有最终评级和风险权重；`cdx_members.csv` 有 225 个成分 | ✅ |
| B 高斯 copula | 每家 PD、市场载荷 a、行业载荷 b、行业分组、回收率 | `universe.csv` 中 225 家都有 PD、a、b，没有缺失；行业来自 BICS；回收率按提案用 40% | ✅ |
| C t copula | 同上，再加自由度 ν | `nu_estimate.csv`：ν̂ = 9.55，区间 [9.10, 10.05] | ✅ |
| 验证 | 模拟违约频率对照 PD、Vasicek 对照 | 只需要上面这些输入 | ✅ |

模型是"站在估值日看未来一年"，不需要每天的数据。十年股价只用于校准 a、b、ν，结果已在 `universe.csv`、
`nu_estimate.csv` 中；只有重新估计载荷（如 2020 压力窗口）时才用 `inputs/equity_weekly.csv`。

## 符号约定（MAR22.10、MAR22.14）

- `direction`：**LONG = 违约时亏损**（持有债券、卖出保护），**SHORT = 违约时盈利**（买入保护）。与买卖方向无关。
- `notional_usd` 永远为正；`notional_signed_usd` LONG 为正、SHORT 为负。
- `pnl_usd`：债券 = MV − 名义本金，MV = 净价 × 名义本金 / 100（应计利息单列在 `accrued`，不计入）；
  CDS = 对持有人的盯市价值。
- SA：`JTD_long = max(lgd_sa × N + pnl, 0)`，`JTD_short = min(lgd_sa × N + pnl, 0)`（为负数），N 用 **`notional_signed_usd`**（空头为负；用 `notional_usd` 会让买入保护的 JTD 变成 0）。
- copula：每家净违约损失 ℓᵢ = 该发行人所有头寸违约时的价值下降之和，净空头时为负。
  基准回收率 R = 40%（LGD 60%），另跑一次 LGD 75%。

## CDS 估值方法

平坦违约强度：λ = s / (1 − R)，R = 40%；无风险利率 r = 5%（2026-10-14 美国国债 5 年期 par yield）；
到期日 2031-12-20，每季度 IMM 日付息。RPV01 = Σ Δtₖ · exp(−(r + λ) tₖ)。
买方价值 = (s − c) × RPV01 × N，卖方取相反数。s = `cds_spread_bp`，c = `cds_coupon_bp`（合约实际票息，100 或 500）。
AXP、PNC、COF 的 `cds_quote_type` 为 SHARED_CURVE（行业曲线值），报告中需注明。

## 统一输出格式

每个模型、每个情景输出一个 CSV，文件名 `results_<model>_<scenario>.csv`，两张表：

汇总（一行）：

| 列 | 含义 |
| --- | --- |
| `model` | `SA` / `GAUSS` / `T` |
| `scenario` | `base`、`fallen_angel`、`conc_len_20pct`、`load_up25`、`nu_4` 等 |
| `capital_usd` | SA：K_SA；copula：99.9% VaR |
| `es_usd` | copula：99.9% ES（SA 留空） |
| `ci_lo_usd`, `ci_hi_usd` | copula：bootstrap 95% 区间（SA 留空） |
| `n_sims`, `seed` | copula 模拟次数与随机种子（SA 留空） |

分发行人贡献（每家一行）：`issuer_id`、`contribution_usd`（SA：RW × 净 JTD；copula：尾部情景中的平均损失贡献）。

## 版本

v1 = 2026-10-14 数据快照，选名规则见文档《MF772 基础账簿选名逻辑与依据》。所有规则是各脚本顶部的常量。
