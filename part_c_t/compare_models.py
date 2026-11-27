"""Collect every model's results into comparison tables and the shared figures.

Run after the runners have written results/:
    python part_c_t/compare_models.py

Nothing is simulated here. The script reads results_<MODEL>_<scenario>.csv for
whichever of SA, GAUSS and T exist, so the standardised charge joins every table
and figure the moment Pair A writes results_SA_<scenario>.csv.

Tables: results.csv (long), comparison_models.csv, change_in_capital.csv,
nu_sweep.csv, comparison_by_rating.csv, comparison_by_block.csv,
comparison_by_block_lgd75.csv, top_issuers_GAUSS_vs_T.csv, and, once
run_experiments.py has run a hedge, hedge_comparison.csv and hedge_ranking.csv.
Figures: baseline_by_block.png, baseline_by_block_lgd75.png, ratio_by_rating.png,
nu_sweep_T.png, tail_dependence_T_base.png, tornado.png (capital: SA charge and
copula 99.9% VaR), tornado_es.png (copula ES), top_issuers_T_base.png,
convergence_T_base.png, and hedge_effectiveness.png once a hedge has been run.

The base book prices SA at its regulatory 75% LGD and the copulas at 60% (40%
recovery), so baseline_by_block.png says so and baseline_by_block_lgd75.png
repeats the split with every method at 75% LGD (the copulas' lgd75 scenario).

Every input is read from one folder, results/ by default. The noise rule's
paired intervals come from paired_intervals.csv in that folder (written by
part_c_t/paired_intervals.py); a row is used only if its VaR and ES match the
results file, so an interval can never describe an older run.

Comparing the copulas with the standardised charge by block or by rating needs
one measure on both sides. The copula engines allocate ES, so their
contributions add up to ES; the standardised charge's add up to the charge. Each
copula's contributions are therefore also scaled by its own VaR / ES, so they
add up to that model's capital (99.9% VaR), and every copula-to-SA ratio is
computed on those capital allocations. The scaling keeps each name's share of
the tail; it is the usual way to turn an ES allocation into a capital one.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import load_inputs

MODELS = ["SA", "GAUSS", "T"]
MODEL_NAMES = {"SA": "Standardised", "GAUSS": "Gaussian copula", "T": "Student-t copula"}
# Colour follows the model in every figure, never its rank or position.
MODEL_COLOURS = {"GAUSS": "#2a78d6", "T": "#eb6834", "SA": "#1baf7a"}
SURFACE, INK, INK_SECONDARY, INK_MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"

BLOCK_ORDER = ["IG bond book", "HY bond book", "Financials CDS block", "CDS-bond basis"]
RATING_ORDER = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
                "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C"]
# Row labels for the change-in-capital table and the tornado chart. A scenario
# that is not listed here (a Pair A stress book, say) is shown under its own name.
STRESS_LABELS = {
    "lgd75": "Recovery 25% (LGD 75%)",
    "load_up25": "Loadings +25%",
    "load_down25": "Loadings −25%",
    "load_2020": "Loadings re-fit on 2020",
    "nu_4": "ν = 4",
    "nu_8": "ν = 8",
    "nu_15": "ν = 15",
    "nu_30": "ν = 30",
    "gaussian_limit": "ν → ∞ (Gaussian)",
    # Week 3 stress books (standard v2.0, part 2)
    "fallen_angel": "Fallen angels: 10 BBB− to BB+",
    "conc_len_05pct": "Lennar (BBB) 5% of bonds",
    "conc_len_10pct": "Lennar (BBB) 10% of bonds",
    "conc_len_20pct": "Lennar (BBB) 20% of bonds",
    "conc_bby_05pct": "Best Buy (BBB+) 5% of bonds",
    "conc_bby_10pct": "Best Buy (BBB+) 10% of bonds",
    "conc_bby_20pct": "Best Buy (BBB+) 20% of bonds",
    "conc_sector_x2": "Consumer Discretionary bonds ×2",
    # Rating-neutral concentration (professor's suggestion; part_c_t/build_rating_neutral_books.py)
    "conc_len_20pct_bbbfund": "Lennar 20%, BBB-funded",
    "conc_bby_20pct_bbbfund": "Best Buy 20%, BBB-funded",
    # Week 4 hedge packages (standard v2.0, part 3)
    "hedge_a": "(a) Matching, copula top five",
    "hedge_a_sa": "(a-SA) Matching, SA top five",
    "hedge_b": "(b) Sector proxies",
    "hedge_c": "(c) CDX IG + HY index",
    "hedge_b_eqcost": "(b) Proxies at the cost of (a)",
    "hedge_c_eqcost": "(c) Index at the cost of (a)",
}
# How each hedge package is compared (standard 3.3 and 3.6): (a), (b) and (c)
# are ranked at equal notional, and (a) with the resized (b) and (c) at equal
# cost; (a-SA) is USD 50mm, not 60mm, so it sits beside (a), unranked.
HEDGE_VIEWS = {
    "hedge_a": ("equal_notional", "equal_cost"),
    "hedge_b": ("equal_notional",),
    "hedge_c": ("equal_notional",),
    "hedge_a_sa": (),
    "hedge_b_eqcost": ("equal_cost",),
    "hedge_c_eqcost": ("equal_cost",),
}
PACKAGE_LETTER = {"hedge_a": "a", "hedge_a_sa": "a-SA", "hedge_b": "b", "hedge_c": "c",
                  "hedge_b_eqcost": "b", "hedge_c_eqcost": "c"}
NOISE = "within simulation noise"

# Methods compared on the week 3 stress books and week 4 hedges: SA (Pair A),
# Gaussian (Pair B) and Student-t (Pair C). The base book and the assumption
# scenarios always compare every method that has results.
BOOK_MODELS = ["SA", "GAUSS", "T"]
PAIRED_COLUMNS = ["diff_ci_lo_usd", "diff_ci_hi_usd", "noise",
                  "es_diff_ci_lo_usd", "es_diff_ci_hi_usd", "es_noise"]


# ----------------------------------------------------------------- tables

def collect_summaries(results_dir):
    """Every one-row summary in results/, whichever model wrote it."""
    frames = []
    for path in sorted(results_dir.glob("results_*.csv")):
        if path.stem.endswith(("_issuers", "_blocks")):
            continue
        frame = pd.read_csv(path)
        if len(frame) == 1 and {"model", "scenario", "capital_usd"} <= set(frame.columns):
            frames.append(frame)
    if not frames:
        raise SystemExit(f"No results_<MODEL>_<scenario>.csv summaries in {results_dir}")
    table = pd.concat(frames, ignore_index=True)
    table["model"] = pd.Categorical(table.model, MODELS, ordered=True)
    return table.sort_values(["scenario", "model"]).reset_index(drop=True)


def comparable(table):
    """Copula rows that share the reference run's seed and scenario count.

    Scenarios are compared on common random numbers, so a smoke run or another
    seed must not be mixed into a comparison. SA has neither and always passes.
    """
    copulas = table[table.model != "SA"]
    reference = copulas[copulas.scenario == "base"]
    if reference.empty:
        raise SystemExit("No copula base scenario found; run the runners first")
    n_sims, seed = reference.n_sims.max(), reference.seed.iloc[0]
    keep = (table.model == "SA") | ((table.n_sims == n_sims) & (table.seed == seed))
    return table[keep], int(n_sims), int(seed)


def model_comparison(table):
    """One row per scenario that more than one model has run."""
    wide = table.pivot(index="scenario", columns="model", values="capital_usd")
    es = table.pivot(index="scenario", columns="model", values="es_usd")
    rows = pd.DataFrame(index=wide.index)
    for model in MODELS:
        if model in wide:
            rows[f"{model.lower()}_capital_usd"] = wide[model]
    for model in ["GAUSS", "T"]:
        if model in es:
            rows[f"{model.lower()}_es_usd"] = es[model]
    if {"GAUSS", "T"} <= set(wide.columns):
        rows["t_over_gauss_capital"] = wide["T"] / wide["GAUSS"]
        rows["t_over_gauss_es"] = es["T"] / es["GAUSS"]
    if "SA" in wide:
        for model in ["GAUSS", "T"]:
            if model in wide:
                rows[f"{model.lower()}_over_sa"] = wide[model] / wide["SA"]
    capital_columns = [c for c in rows.columns if c.endswith("_capital_usd")]
    rows = rows[rows[capital_columns].notna().sum(axis=1) >= 2]
    first = [name for name in ["base", "lgd75"] if name in rows.index]
    return rows.loc[first + [name for name in rows.index if name not in first]].reset_index()


def capital_changes(table, paired=None):
    """Change of each model's capital (and copula ES) against that model's own base.

    With paired intervals, each copula row also carries the 95% interval of the
    paired difference and the noise rule's label, for VaR and for ES.
    """
    rows = []
    for model, group in table.groupby("model", observed=True):
        runs = group.set_index("scenario")
        if "base" not in runs.index:
            continue
        base = runs.loc["base"]
        for scenario, run in runs.iterrows():
            if scenario != "base":
                rows.append({"model": model, "scenario": scenario,
                             "base_capital_usd": base.capital_usd, "capital_usd": run.capital_usd,
                             "base_es_usd": base.es_usd, "es_usd": run.es_usd})
        # The nu sweep ends at the Gaussian model itself.
        if model == "T" and "base" in table[table.model == "GAUSS"].scenario.values:
            gauss = table[(table.model == "GAUSS") & (table.scenario == "base")].iloc[0]
            rows.append({"model": model, "scenario": "gaussian_limit",
                         "base_capital_usd": base.capital_usd, "capital_usd": gauss.capital_usd,
                         "base_es_usd": base.es_usd, "es_usd": gauss.es_usd})
    changes = pd.DataFrame(rows)
    changes["model"] = changes.model.astype(str)
    changes["change_usd"] = changes.capital_usd - changes.base_capital_usd
    changes["change_pct"] = changes.change_usd / changes.base_capital_usd
    changes["es_change_usd"] = changes.es_usd - changes.base_es_usd
    changes["es_change_pct"] = changes.es_change_usd / changes.base_es_usd
    changes["label"] = changes.scenario.map(STRESS_LABELS).fillna(changes.scenario)
    return attach_paired(changes, paired)


def read_paired(results_dir, table):
    """paired_intervals.csv rows that describe the runs now in results/.

    A row whose VaR or ES differs from the results file belongs to an older run
    and is dropped, with a warning, rather than labelling a newer number.
    """
    path = results_dir / "paired_intervals.csv"
    if not path.exists():
        print("No paired_intervals.csv; run part_c_t/paired_intervals.py for the noise rule")
        return None
    paired = pd.read_csv(path)
    runs = table[table.model != "SA"].assign(model=lambda t: t.model.astype(str))
    runs = runs.set_index(["model", "scenario"])[["var_usd", "es_usd"]]
    # gaussian_limit is the Gaussian base itself.
    if ("GAUSS", "base") in runs.index:
        runs.loc[("T", "gaussian_limit"), :] = runs.loc[("GAUSS", "base")].to_numpy()
    current = runs.reindex(pd.MultiIndex.from_frame(paired[["model", "scenario"]]))
    fresh = (paired.matches_results.astype(bool).to_numpy()
             & np.isclose(paired.var_usd, current.var_usd, rtol=1e-12, atol=1e-3)
             & np.isclose(paired.es_usd, current.es_usd, rtol=1e-12, atol=1e-3))
    if (~fresh).any():
        stale = paired.loc[~fresh, ["model", "scenario"]].astype(str).agg(" ".join, axis=1)
        print("Paired intervals left out, results changed since they were computed "
              f"(rerun part_c_t/paired_intervals.py): {', '.join(stale)}")
    return paired[fresh]


def attach_paired(changes, paired):
    if paired is None or paired.empty:
        for column in PAIRED_COLUMNS:
            changes[column] = np.nan
        return changes
    return changes.merge(paired[["model", "scenario"] + PAIRED_COLUMNS],
                         on=["model", "scenario"], how="left")


def nu_sweep(table):
    """The base book at every nu that has been run, ending at the Gaussian limit."""
    sweep = table[(table.model == "T")
                  & (table.scenario.eq("base") | table.scenario.str.fullmatch(r"nu_[0-9p]+"))]
    sweep = sweep.sort_values("nu")
    gauss = table[(table.model == "GAUSS") & (table.scenario == "base")]
    sweep = pd.concat([sweep, gauss.assign(nu=np.inf)], ignore_index=True)
    columns = ["model", "scenario", "nu", "var_usd", "ci_lo_usd", "ci_hi_usd",
               "es_usd", "es_ci_lo_usd", "es_ci_hi_usd"]
    sweep = sweep[columns].copy()
    sweep["es_over_var"] = sweep.es_usd / sweep.var_usd
    if len(gauss):
        sweep["var_over_gauss"] = sweep.var_usd / gauss.var_usd.iloc[0]
        sweep["es_over_gauss"] = sweep.es_usd / gauss.es_usd.iloc[0]
    return sweep


def issuer_table(results_dir, model, scenario="base"):
    path = results_dir / f"results_{model}_{scenario}_issuers.csv"
    return pd.read_csv(path) if path.exists() else None


def capital_scale(results_dir, model, scenario="base"):
    """VaR / ES of a copula run, which turns ES contributions into capital ones."""
    path = results_dir / f"results_{model}_{scenario}.csv"
    if model == "SA" or not path.exists():
        return 1.0
    summary = pd.read_csv(path).iloc[0]
    return float(summary.var_usd / summary.es_usd)


def issuer_comparison(results_dir, universe, positions):
    """Per issuer: what each model attributes to it.

    <model>_contribution_usd is what the engine reports (SA: the charge;
    copulas: ES). <model>_capital_usd is the same allocation on the capital
    scale, so all three add up to each model's capital number.
    """
    book = positions.groupby("issuer_id").agg(
        positions=("position_id", "size"), net_notional_usd=("notional_signed_usd", "sum"))
    merged = universe[["issuer_id", "sector", "rating_final", "pd_1y", "rw_sa"]].merge(
        book, on="issuer_id")
    for model in MODELS:
        table = issuer_table(results_dir, model)
        if table is not None:
            merged = merged.merge(
                table[["issuer_id", "contribution_usd"]].rename(
                    columns={"contribution_usd": f"{model.lower()}_contribution_usd"}),
                on="issuer_id", how="left")
            merged[f"{model.lower()}_capital_usd"] = (
                merged[f"{model.lower()}_contribution_usd"] * capital_scale(results_dir, model))
    return merged


def add_ratios(table):
    """Student-t over Gaussian on ES, and each copula over SA on the capital scale."""
    if {"gauss_contribution_usd", "t_contribution_usd"} <= set(table.columns):
        table["t_over_gauss_es"] = table.t_contribution_usd / table.gauss_contribution_usd
    if "sa_capital_usd" in table:
        # A group with no standardised charge (a net short, say) has no ratio.
        charged = table.sa_capital_usd.where(table.sa_capital_usd > 0)
        for model in ["gauss", "t"]:
            if f"{model}_capital_usd" in table:
                table[f"{model}_over_sa"] = table[f"{model}_capital_usd"] / charged
    return table


def rating_comparison(issuers):
    """Contributions by rating notch, and the copula-to-standardised capital ratio."""
    value_columns = [c for c in issuers.columns
                     if c.endswith("_contribution_usd") or c.endswith("_capital_usd")]
    by = issuers.groupby("rating_final").agg(
        names=("issuer_id", "size"), pd_1y=("pd_1y", "first"), rw_sa=("rw_sa", "first"),
        net_notional_usd=("net_notional_usd", "sum"),
        **{c: (c, "sum") for c in value_columns})
    by = by.reindex([r for r in RATING_ORDER if r in by.index]).reset_index()
    return add_ratios(by)


def block_comparison(results_dir, scenario="base"):
    """Contributions by book block, on the engines' own scale and on the capital scale.

    `scenario` picks the run: "base", or "lgd75" for the like-for-like view in
    which the copulas use the standardised charge's 75% LGD. Returns None when
    no model has block results for that scenario.
    """
    frames = []
    for model in MODELS:
        path = results_dir / f"results_{model}_{scenario}_blocks.csv"
        if path.exists():
            contribution = pd.read_csv(path).set_index("block").contribution_usd
            frames.append(contribution.rename(f"{model.lower()}_contribution_usd"))
            frames.append((contribution * capital_scale(results_dir, model, scenario))
                          .rename(f"{model.lower()}_capital_usd"))
    if not frames:
        return None
    blocks = pd.concat(frames, axis=1)
    order = [b for b in BLOCK_ORDER if b in blocks.index]
    blocks = blocks.loc[order + [b for b in blocks.index if b not in order]]
    total = blocks.sum().to_frame().T.assign(block="Total").set_index("block")
    return add_ratios(pd.concat([blocks, total]).rename_axis("block").reset_index())


def book_methods(table, experiments, book_models=None):
    """Keep only BOOK_MODELS on the stress books and hedges; say what was left out or missing."""
    book_models = BOOK_MODELS if book_models is None else book_models
    if experiments is None:
        return table
    books = set(experiments.label)
    model = table.model.astype(str)
    left_out = table[table.scenario.isin(books) & ~model.isin(book_models)]
    if len(left_out):
        names = sorted(set(left_out.model.astype(str)))
        print(f"Book results for {', '.join(MODEL_NAMES[m] for m in names)} are in the results "
              "folder but not compared; add them to BOOK_MODELS in compare_models.py")
    for m in book_models:
        have = set(table.scenario[model == m])
        missing = sorted(books - have)
        if missing:
            print(f"{MODEL_NAMES[m]}: no results yet for {len(missing)} of {len(books)} books "
                  f"({', '.join(missing[:4])}{', ...' if len(missing) > 4 else ''})")
    return table.drop(left_out.index)


def read_experiments(results_dir):
    """The kind (stress or hedge) of each scenario run_experiments.py has run."""
    path = results_dir / "experiments.csv"
    return pd.read_csv(path) if path.exists() else None


def quote_mix(costs):
    """Per package: how many of its names are quoted two-way, e.g. "1 of 5 two-way"."""
    two_way = costs.quote_type.eq("TWO_WAY").groupby(costs.package).sum()
    names = costs.groupby("package").issuer_id.size()
    return {package: f"{two_way[package]} of {names[package]} two-way" for package in names.index}


def hedge_comparison(changes, costs=None, experiments=None):
    """The hedge table of the standard (section 3.6), one row per hedge and method.

    Capital saved is base capital minus hedged capital under that method; its
    interval is the paired interval of the change, sign reversed. Ranks are
    within each method and view, 1 = most capital saved; (a-SA) is unranked.
    Efficiency uses annual cost at the 5Y mid and is indicative (H6), as is
    every equal-cost row.
    """
    hedges = changes[changes.kind == "hedge"].copy()
    if hedges.empty:
        return None
    # A hedge outside the standard's packages is listed, unranked, under its own name.
    views = lambda label: HEDGE_VIEWS.get(label, ())
    hedges["package"] = hedges.scenario.map(STRESS_LABELS).fillna(hedges.scenario)
    hedges["hedge_notional_usd"] = np.nan
    if costs is not None:
        cost = costs.groupby("package").annual_cost_usd.sum()
        size = costs.groupby("package").notional_usd.sum()
        hedges["annual_cost_usd"] = hedges.scenario.map(cost)
        hedges["hedge_notional_usd"] = hedges.scenario.map(size)
        hedges["quote_mix"] = hedges.scenario.map(quote_mix(costs)).fillna("")
    else:
        hedges["annual_cost_usd"] = np.nan
        hedges["quote_mix"] = ""
    if experiments is not None:
        # Fall back on the runner's figures for a hedge the cost file does not list.
        listed = experiments[experiments.kind == "hedge"].drop_duplicates("label")
        listed = listed.set_index("label")
        hedges["hedge_notional_usd"] = hedges.hedge_notional_usd.fillna(
            hedges.scenario.map(listed.hedge_notional_usd))
        hedges["annual_cost_usd"] = hedges.annual_cost_usd.fillna(
            hedges.scenario.map(listed.hedge_cost_usd))
    rows = hedges.rename(columns={"capital_usd": "hedged_capital_usd", "es_usd": "hedged_es_usd"})
    rows["capital_saved_usd"] = rows.base_capital_usd - rows.hedged_capital_usd
    rows["saved_ci_lo_usd"] = -rows.diff_ci_hi_usd
    rows["saved_ci_hi_usd"] = -rows.diff_ci_lo_usd
    rows["es_saved_usd"] = rows.base_es_usd - rows.hedged_es_usd
    rows["es_saved_ci_lo_usd"] = -rows.es_diff_ci_hi_usd
    rows["es_saved_ci_hi_usd"] = -rows.es_diff_ci_lo_usd
    for prefix, saved, base in [("", "capital_saved_usd", "base_capital_usd"),
                                ("es_", "es_saved_usd", "base_es_usd")]:
        rows[f"{prefix}effectiveness_pct"] = 100 * rows[saved] / rows[base]
        rows[f"{prefix}efficiency"] = rows[saved] / rows.annual_cost_usd
        rows[f"{prefix}saved_per_mm_usd"] = rows[saved] / (rows.hedge_notional_usd / 1e6)
        for view in ["equal_notional", "equal_cost"]:
            member = rows.scenario.map(lambda label: view in views(label))
            column = f"{prefix}rank_{view}"
            rows[column] = np.nan
            ranked = rows[member & rows[saved].notna()]
            rows.loc[ranked.index, column] = (ranked.groupby("model")[saved]
                                              .rank(ascending=False, method="min"))
    rows["view"] = rows.scenario.map(lambda label: " and ".join(
        v.replace("_", " ") for v in views(label))
        or ("beside (a), unranked" if label == "hedge_a_sa" else "unranked"))
    rows["note"] = np.where(rows.scenario.str.endswith("_eqcost"), "indicative (equal cost)",
                            "efficiency indicative")
    rows.loc[rows.model == "SA", PAIRED_COLUMNS] = np.nan
    order = {label: i for i, label in enumerate(HEDGE_VIEWS)}
    rows = rows.assign(_h=rows.scenario.map(order).fillna(len(order)), _m=rows.model.map(
        {m: i for i, m in enumerate(MODELS)})).sort_values(["_h", "_m"])
    columns = ["scenario", "package", "model", "view", "hedge_notional_usd", "annual_cost_usd",
               "quote_mix", "base_capital_usd", "hedged_capital_usd", "capital_saved_usd",
               "saved_ci_lo_usd", "saved_ci_hi_usd", "noise", "effectiveness_pct", "efficiency",
               "saved_per_mm_usd", "rank_equal_notional", "rank_equal_cost",
               "base_es_usd", "hedged_es_usd", "es_saved_usd", "es_saved_ci_lo_usd",
               "es_saved_ci_hi_usd", "es_noise", "es_effectiveness_pct", "es_efficiency",
               "es_saved_per_mm_usd", "es_rank_equal_notional", "es_rank_equal_cost", "note"]
    return rows[columns].rename(columns={"scenario": "label"}).reset_index(drop=True)


def hedge_ranking(hedges):
    """Does each method rank the packages in the same order? One row per view and measure."""
    rows = []
    for view in ["equal_notional", "equal_cost"]:
        for measure, prefix in [("capital (VaR for copulas)", ""), ("ES", "es_")]:
            column = f"{prefix}rank_{view}"
            orders = {}
            for model in MODELS:
                ranked = hedges[(hedges.model == model) & hedges[column].notna()]
                if len(ranked):
                    ranked = ranked.sort_values(column)
                    orders[model] = " > ".join(ranked.label.map(PACKAGE_LETTER)
                                               .fillna(ranked.label))
            if not orders:
                continue
            row = {"view": view.replace("_", " "), "measure": measure,
                   "methods": ", ".join(orders)}
            row.update({f"{m.lower()}_order": orders[m] for m in orders})
            # Agreement needs at least two methods to compare.
            row["same_order"] = len(set(orders.values())) == 1 if len(orders) > 1 else np.nan
            rows.append(row)
    table = pd.DataFrame(rows)
    columns = ["view", "measure", "methods"] + [f"{m.lower()}_order" for m in MODELS
                                                if f"{m.lower()}_order" in table] + ["same_order"]
    return table[columns] if len(table) else table


# ---------------------------------------------------------------- figures

def millions(value, _position=None):
    return f"{value / 1e6:,.0f}"


def new_figure(width, height, columns=1):
    fig, axes = plt.subplots(1, columns, figsize=(width, height), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes[0]:
        ax.set_facecolor(SURFACE)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=INK_MUTED, length=0, labelsize=8.5)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes[0]


def titled(ax, title, subtitle=None, note=None):
    """Bold title, then a subtitle line and optional note lines under it (a string or a list)."""
    notes = note if isinstance(note, (list, tuple)) else [note]
    lines = [s for s in [subtitle, *notes] if s]
    ax.set_title(title, loc="left", color=INK, fontsize=10.5, fontweight="bold",
                 pad=10 + 15 * len(lines))
    for index, words in enumerate(reversed(lines)):
        ax.annotate(words, (0, 1), xycoords="axes fraction", xytext=(0, 7 + 15 * index),
                    textcoords="offset points", color=INK_SECONDARY, fontsize=8.5)


def line(ax, x, y, model, label, hollow=False):
    colour = MODEL_COLOURS[model]
    ax.plot(x, y, color=colour, linewidth=2, solid_capstyle="round", zorder=3)
    ax.plot(x, y, linestyle="none", marker="o", markersize=7.5, zorder=4, label=label,
            markerfacecolor=SURFACE if hollow else colour,
            markeredgecolor=colour if hollow else SURFACE, markeredgewidth=1.6)


def legend(ax, **kwargs):
    return ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_SECONDARY,
                     handlelength=1.4, **kwargs)


def rounded_barh(ax, y, values, thickness, colour, radius_px=4):
    """Bars from zero, square at the baseline and rounded at the data end.

    Call it after the axis limits and the axes position are final: the corner
    radius is fixed in pixels, so it is converted through the data transform.
    """
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    radius_x, radius_y = radius_px / abs(x1 - x0), radius_px / abs(y1 - y0)
    for centre, value in zip(y, values):
        bottom, top = centre - thickness / 2, centre + thickness / 2
        rx = np.sign(value) * min(radius_x, abs(value) / 2)
        ry = min(radius_y, thickness / 2)
        vertices = [(0, bottom), (value - rx, bottom), (value, bottom), (value, bottom + ry),
                    (value, top - ry), (value, top), (value - rx, top), (0, top), (0, bottom)]
        codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
                 MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
                 MplPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MplPath(vertices, codes), linewidth=0, facecolor=colour))


def save(fig, path):
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_nu_sweep(sweep, path):
    """Capital against the degrees of freedom, ending at the Gaussian model."""
    student = sweep[sweep.model == "T"].reset_index(drop=True)
    gauss = sweep[sweep.model == "GAUSS"]
    positions = np.arange(len(student))
    labels = [f"{nu:g}" for nu in student.nu.round(2)]
    estimate = int(np.flatnonzero(student.scenario == "base")[0])
    labels[estimate] += "\n(estimate)"
    fig, (ax,) = new_figure(7.0, 4.2)
    for column, name, hollow in [("es_usd", "ES", True), ("var_usd", "VaR = capital", False)]:
        line(ax, positions, student[column], "T",
             MODEL_NAMES["T"] if not hollow else None, hollow)
        ax.annotate(name, (positions[0], student[column].iloc[0]), xytext=(-9, 0),
                    textcoords="offset points", ha="right", va="center",
                    color=INK_SECONDARY, fontsize=8.5)
        ax.annotate(f"{student[column].iloc[estimate] / 1e6:,.1f}",
                    (positions[estimate], student[column].iloc[estimate]),
                    xytext=(7, 7), textcoords="offset points", color=INK, fontsize=8.5)
    if len(gauss):
        at = len(student)
        for column, hollow in [("es_usd", True), ("var_usd", False)]:
            line(ax, [at], gauss[column], "GAUSS",
                 MODEL_NAMES["GAUSS"] if not hollow else None, hollow)
            ax.annotate(f"{gauss[column].iloc[0] / 1e6:,.1f}", (at, gauss[column].iloc[0]),
                        xytext=(7, 7), textcoords="offset points", color=INK, fontsize=8.5)
        positions = np.append(positions, at)
        labels.append("∞")
    ax.set_xticks(positions, labels)
    ax.set_xlim(-0.85, positions[-1] + 0.6)
    ax.set_ylim(0, 1.1 * sweep.es_ci_hi_usd.max())
    ax.yaxis.set_major_formatter(FuncFormatter(millions))
    ax.set_xlabel("Degrees of freedom ν", color=INK_SECONDARY, fontsize=9)
    titled(ax, "Fewer degrees of freedom, more capital",
           "99.9% VaR (filled) and ES (hollow) of the base book, USD millions")
    legend(ax, loc="upper right")
    fig.subplots_adjust(left=0.085, right=0.975, top=0.86, bottom=0.17)
    save(fig, path)


def plot_tail_dependence(counts, profile, path):
    """Same PDs and correlations; what changes is how often names default together."""
    fig, (left, right) = new_figure(9.0, 4.1, columns=2)
    shown = counts[(counts.at_least <= 30) & (counts.gauss_probability > 0)]
    x = np.arange(len(shown))
    line(left, x, shown.gauss_probability, "GAUSS", MODEL_NAMES["GAUSS"])
    line(left, x, shown.t_probability, "T", MODEL_NAMES["T"])
    left.set_yscale("log")
    left.set_xticks(x, [f"≥ {k}" for k in shown.at_least])
    left.yaxis.set_major_formatter(FuncFormatter(
        lambda value, _: f"{value:.0%}" if value >= 0.01 else f"{value:.2%}"
        if value >= 0.0001 else f"{value:.3%}"))
    left.tick_params(which="minor", length=0)
    left.set_xlim(-0.35, x[-1] + 0.95)
    last = shown.iloc[-1]
    left.annotate(f"{last.t_over_gauss:.0f}× as\noften",
                  (x[-1], np.sqrt(last.t_probability * last.gauss_probability)),
                  xytext=(11, 0), textcoords="offset points", va="center",
                  color=INK, fontsize=8.5)
    left.set_xlabel("Book names defaulting in the same year", color=INK_SECONDARY, fontsize=9)
    titled(left, "Many defaults at once are far more likely",
           "Probability of at least k defaults among the 105 book names (log scale)")
    legend(left, loc="lower left")

    x = np.arange(len(profile))
    line(right, x, profile.gauss_var_usd, "GAUSS", MODEL_NAMES["GAUSS"])
    line(right, x, profile.t_var_usd, "T", MODEL_NAMES["T"])
    right.set_xticks(x, [f"{c * 100:g}%" for c in profile.confidence])
    right.set_ylim(0, None)
    right.yaxis.set_major_formatter(FuncFormatter(millions))
    capital = profile[np.isclose(profile.confidence, 0.999)]
    if len(capital):
        at = int(capital.index[0])
        right.annotate(f"{capital.var_ratio.iloc[0]:.2f}× at 99.9%",
                       (at, capital.t_var_usd.iloc[0]), xytext=(-8, 8),
                       textcoords="offset points", ha="right", color=INK, fontsize=8.5)
    right.set_xlabel("Confidence level", color=INK_SECONDARY, fontsize=9)
    titled(right, "The gap opens up in the tail",
           "VaR of the base book by confidence level, USD millions")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.85, bottom=0.15, wspace=0.2)
    save(fig, path)


def grouped_rows(table, value, label_order, models, gaps=None, noise_column="noise"):
    """y positions for a bar chart whose rows hold one to three model bars.

    Each row gets only as many slots as it has values, so a row that one model
    alone was run on (the nu sweep, say) carries no empty slots. `gaps` widens
    the space before chosen rows, to separate groups of rows. Each placed bar is
    (model, y, value, faded): faded marks a copula change within simulation noise,
    read from `noise_column` ("noise" for capital, "es_noise" for ES).
    """
    slot, gap = 0.3, 0.42
    placed, ticks, y = [], [], 0.0
    for label in label_order:
        y += (gaps or {}).get(label, 0.0)
        present = [m for m in models
                   if ((table.label == label) & (table.model == m)).any()]
        for index, model in enumerate(present):
            row = table[(table.label == label) & (table.model == model)].iloc[0]
            faded = row.get(noise_column, "") == NOISE
            placed.append((model, y + (index + 0.5) * slot, row[value], faded))
        ticks.append(y + slot * len(present) / 2)
        y += slot * len(present) + gap
    return placed, ticks, y - gap


def bar_rows(ax, placed, models, text_of):
    """Draw grouped_rows() output: rounded bars plus a value label at each end."""
    for model in models:
        for faded in [False, True]:
            mine = [(y, v) for m, y, v, f in placed if m == model and f == faded]
            colour = to_rgba(MODEL_COLOURS[model], 0.32 if faded else 1.0)
            rounded_barh(ax, [y for y, _ in mine], [v for _, v in mine], 0.26, colour)
        for _, position, value, _ in [b for b in placed if b[0] == model]:
            ax.annotate(text_of(value), (value, position),
                        xytext=(4 if value >= 0 else -4, 0), textcoords="offset points",
                        ha="left" if value >= 0 else "right", va="center",
                        color=INK_SECONDARY, fontsize=8)


def bar_frame(height, extra_top=0.0, left=0.29):
    fig, (ax,) = new_figure(7.4, 0.36 * height + 2.0 + extra_top)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_ylim(height + 0.25, -0.25)
    fig.subplots_adjust(left=left, right=0.975,
                        top=1 - (0.62 + extra_top) / fig.get_figheight(),
                        bottom=0.8 / fig.get_figheight())
    return fig, ax


def bar_finish(ax, ticks, labels, models, formatter):
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=9)
    ax.spines["bottom"].set_visible(False)
    ax.xaxis.set_major_formatter(FuncFormatter(formatter))
    handles = [Patch(facecolor=MODEL_COLOURS[m], label=MODEL_NAMES[m]) for m in models]
    ax.figure.legend(handles=handles, frameon=False, fontsize=8.5, labelcolor=INK_SECONDARY,
                     handlelength=1.4, ncols=len(models), loc="lower left",
                     bbox_to_anchor=(ax.get_position().x0 - 0.01, 0.01))


def plot_tornado(changes, path, experiments=None, measure="capital"):
    """Change in each model's capital, one input changed at a time, in % of its own base.

    Base capital differs by method (76.5, 71.4 and 115.8), so the bars are
    relative (standard S5); USD millions stay in change_in_capital.csv. Hedges
    are not stress tests and are left out. A standardised charge that an
    assumption cannot move is drawn as no bar and said once under the title;
    a copula change within simulation noise is drawn faded.

    measure="es" draws the copulas' 99.9% ES (CVaR) instead, with the ES noise
    labels; the standardised charge has no ES, so it has no bars there.
    """
    if measure == "es":
        value, noise_column = "es_change_pct", "es_noise"
        changes = changes[changes.model != "SA"].dropna(subset=[value])
    else:
        value, noise_column = "change_pct", "noise"
    shown = changes[changes.kind != "hedge"].copy()
    if experiments is not None:
        hedges = set(experiments.loc[experiments.kind == "hedge", "label"])
        shown = shown[~shown.scenario.isin(hedges)]
    sa_flat = shown[(shown.model == "SA") & (shown.change_usd.abs() < 1)]
    shown = shown.drop(sa_flat.index)
    order = (shown.assign(size=shown[value].abs()).groupby("label")["size"].max()
             .sort_values(ascending=False).index.tolist())
    models = [m for m in MODELS if m in set(shown.model)]
    placed, ticks, height = grouped_rows(shown, value, order, models,
                                         noise_column=noise_column)
    notes = []
    if measure == "es":
        notes.append("Copulas only: the standardised charge has no expected shortfall.")
    elif len(sa_flat):
        notes.append("No SA bar: the standardised charge does not move under assumption changes.")
    if any(faded for *_, faded in placed):
        notes.append("Faded bars: within simulation noise (paired 95% interval includes zero).")
    fig, ax = bar_frame(height, extra_top=0.22 * len(notes))
    lo, hi = min(shown[value].min(), 0), max(shown[value].max(), 0)
    ax.set_xlim(lo - 0.13 * (hi - lo), hi + 0.13 * (hi - lo))
    bar_rows(ax, placed, models, lambda v: f"{v:+.1%}")
    if measure == "es":
        title, subtitle = ("What moves copula expected shortfall",
                           "Change in 99.9% ES (CVaR) against each copula's own base book, "
                           "% of that base")
    else:
        title = ("What moves capital" if "SA" in set(changes.model)
                 else "What moves copula capital")
        subtitle = "Change in capital against each model's own base book, % of that base"
    titled(ax, title, subtitle, notes)
    bar_finish(ax, ticks, order, models, lambda v, _: f"{v:+.0%}" if abs(v) > 1e-12 else "0")
    save(fig, path)


BASELINE_NOTES = {
    "base": ("Base book; copula ES contributions scaled to each model's 99.9% VaR, USD millions",
             "LGD differs: SA at its regulatory 75%, the copulas at 60% (40% recovery)."),
    "lgd75": ("Like for like: every method at 75% LGD (copulas' lgd75 scenario), USD millions",
              "Copula ES contributions scaled to each model's 99.9% VaR; SA is unchanged."),
}


def plot_baseline_blocks(blocks, path, scenario="base"):
    """Each model's capital split by book block, all on the capital scale."""
    models = [m for m in MODELS if f"{m.lower()}_capital_usd" in blocks]
    table = blocks.melt(id_vars="block", value_vars=[f"{m.lower()}_capital_usd" for m in models],
                        var_name="model", value_name="capital_usd")
    table["model"] = table.model.str.replace("_capital_usd", "").str.upper()
    table = table.rename(columns={"block": "label"}).dropna(subset=["capital_usd"])
    order = [b for b in blocks.block if b != "Total"] + ["Total"]
    placed, ticks, height = grouped_rows(table, "capital_usd", order, models)
    fig, ax = bar_frame(height, extra_top=0.22, left=0.24)
    lo, hi = min(table.capital_usd.min(), 0), table.capital_usd.max()
    ax.set_xlim(lo - 0.08 * (hi - lo), hi * 1.12)
    ax.axhline(ticks[-1] - 0.15 * len(models) - 0.21, color=AXIS, linewidth=0.8)
    bar_rows(ax, placed, models, lambda v: f"{v / 1e6:,.1f}")
    subtitle, note = BASELINE_NOTES[scenario]
    titled(ax, "Where the three capital numbers come from", subtitle, note)
    bar_finish(ax, ticks, order, models, millions)
    save(fig, path)


def plot_ratio_by_rating(by_rating, path):
    """Copula capital over the standardised charge, notch by notch, on a log scale.

    Lines join the notches that share one standardised risk weight, so the
    pattern inside each band is what the eye follows.
    """
    rows = by_rating.dropna(subset=["gauss_over_sa"]).reset_index(drop=True)
    x = np.arange(len(rows))
    fig, (ax,) = new_figure(8.0, 4.5)
    ax.set_yscale("log")
    ax.tick_params(which="minor", length=0)
    bands = rows.rw_sa.ne(rows.rw_sa.shift()).cumsum()
    for band, group in rows.groupby(bands):
        start, end = group.index.min(), group.index.max()
        if band % 2 == 0:  # shade every other risk-weight band
            ax.axvspan(start - 0.5, end + 0.5, color=GRID, alpha=0.45, linewidth=0)
        ax.annotate(f"RW {group.rw_sa.iloc[0] * 100:g}%",
                    ((start + end) / 2, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, -5), textcoords="offset points", ha="center", va="top",
                    color=INK_SECONDARY, fontsize=8)
        for model in ["GAUSS", "T"]:
            ax.plot(group.index, group[f"{model.lower()}_over_sa"], color=MODEL_COLOURS[model],
                    linewidth=2, solid_capstyle="round", zorder=3)
    for model in ["GAUSS", "T"]:
        ax.plot(x, rows[f"{model.lower()}_over_sa"], linestyle="none", marker="o",
                markersize=6.5, markerfacecolor=MODEL_COLOURS[model], markeredgecolor=SURFACE,
                markeredgewidth=1.4, zorder=4, label=MODEL_NAMES[model])
    ax.axhline(1, color=INK_MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("copula = standardised", (-0.4, 1), xytext=(0, 5),
                textcoords="offset points", ha="left", color=INK_SECONDARY, fontsize=8)
    ax.set_xticks(x, [f"{r}\n{p:.2%}" for r, p in zip(rows.rating_final, rows.pd_1y)])
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_yticks([0.5, 1, 2, 5, 10])
    ax.set_ylim(0.45, 26)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}\u00d7"))
    ax.set_xlabel("Rating notch and one-year PD", color=INK_SECONDARY, fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.2)
    titled(ax, "Within each SA risk weight, copula capital rises with the PD",
           "Copula capital allocation over the standardised charge, base book, log scale")
    legend(ax, loc="upper right", bbox_to_anchor=(1, 0.93))
    save(fig, path)


def plot_hedges(hedges, path):
    """Share of each model's capital that each hedge package removes.

    Rows follow the standard's two views: (a), (b) and (c) at equal notional,
    with (a-SA) beside (a); then (b) and (c) resized to the cost of (a). The
    value label carries the package's rank within that method and view.
    """
    shown = hedges.assign(label=hedges.package, value=hedges.effectiveness_pct / 100)
    order = [STRESS_LABELS[k] for k in HEDGE_VIEWS if STRESS_LABELS[k] in set(shown.label)]
    order += sorted(set(shown.label) - set(order))
    models = [m for m in MODELS if m in set(shown.model)]
    eqcost = [STRESS_LABELS[k] for k in ["hedge_b_eqcost", "hedge_c_eqcost"]]
    first_eqcost = next((label for label in order if label in eqcost), None)
    placed, ticks, height = grouped_rows(shown, "value", order, models,
                                         gaps={first_eqcost: 0.5} if first_eqcost else None)
    # grouped_rows places bars label by label, model by model: the same order here.
    keys = [(label, model) for label in order for model in models
            if ((shown.label == label) & (shown.model == model)).any()]
    fig, ax = bar_frame(height, extra_top=0.22 * (1 + any(f for *_, f in placed)))
    hi = max(shown.value.max(), 0)
    ax.set_xlim(-0.004, hi * 1.3)
    bar_rows(ax, placed, models, lambda v: f"{v:.1%}")
    for (label, model), (_, y, value, _) in zip(keys, placed):
        row = shown[(shown.label == label) & (shown.model == model)].iloc[0]
        position = row.rank_equal_cost if label in eqcost else row.rank_equal_notional
        if pd.notna(position):
            ax.annotate(f"#{position:.0f}", (value, y), xytext=(34, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=8,
                        fontweight="bold")
    if first_eqcost:
        divider = ticks[order.index(first_eqcost)] - 0.15 * len(models) - 0.46
        ax.axhline(divider, color=AXIS, linewidth=0.8)
        ax.annotate("At the annual cost of (a), indicative", (0, divider), xytext=(2, -11),
                    textcoords="offset points", color=INK_SECONDARY, fontsize=8)
    orders = {m: " > ".join(f"({PACKAGE_LETTER[k]})" for k in sorted(
        [k for k in ["hedge_a", "hedge_b", "hedge_c"] if k in set(hedges.label)],
        key=lambda k: hedges[(hedges.label == k) & (hedges.model == m)].rank_equal_notional
        .min())) for m in models}
    same = len(set(orders.values())) == 1 and len(models) > 1
    notes = ["#n: rank within the method; (a-SA) is USD 50mm and unranked."]
    if any(faded for *_, faded in placed):
        notes.append("Faded: within simulation noise (paired 95% interval includes zero).")
    methods = "All three methods" if len(models) == 3 else "Both methods"
    titled(ax, f"{methods} rank the packages {next(iter(orders.values()))}" if same
           else "The methods rank the hedge packages differently",
           "Capital each package removes, % of each model's own unhedged base", notes)
    bar_finish(ax, ticks, order, models, lambda v, _: f"{v:.0%}")
    save(fig, path)


def plot_top_issuers(issuers, path, count=10):
    """The largest Student-t tail contributors, with the Gaussian figure beside each."""
    top = issuers.nlargest(count, "t_contribution_usd").iloc[::-1].reset_index(drop=True)
    y = np.arange(len(top))
    fig, (ax,) = new_figure(7.0, 0.36 * count + 1.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.hlines(y, top.gauss_contribution_usd, top.t_contribution_usd, color=AXIS, linewidth=2)
    for model in ["GAUSS", "T"]:
        ax.plot(top[f"{model.lower()}_contribution_usd"], y, linestyle="none", marker="o",
                markersize=8.5, markerfacecolor=MODEL_COLOURS[model],
                markeredgecolor=SURFACE, markeredgewidth=1.6, label=MODEL_NAMES[model],
                zorder=3)
    ax.set_yticks(y, [f"{row.issuer_id}  {row.rating_final}" for row in top.itertuples()])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=9)
    ax.set_xlim(0, None)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:,.1f}"))
    titled(ax, "Largest tail contributors",
           "Issuer contribution to 99.9% ES on the base book, USD millions")
    legend(ax, loc="lower right")
    fig.subplots_adjust(left=0.19, right=0.97, top=1 - 0.62 / fig.get_figheight(),
                        bottom=0.42 / fig.get_figheight())
    save(fig, path)


def plot_convergence(convergence, path):
    """VaR and ES over longer prefixes of the same simulation."""
    fig, (ax,) = new_figure(7.0, 4.0)
    x = np.arange(len(convergence))
    for column, name, hollow in [("es_usd", "ES 99.9%", True), ("var_usd", "VaR 99.9%", False)]:
        line(ax, x, convergence[column], "T", None, hollow)
        ax.annotate(name, (x[-1], convergence[column].iloc[-1]), xytext=(0, 9),
                    textcoords="offset points", ha="right", color=INK_SECONDARY, fontsize=8.5)
    ax.set_xticks(x, [f"{n:,}" for n in convergence.n_sims])
    ax.set_xlim(-0.4, x[-1] + 0.4)
    ax.set_ylim(0, 1.15 * convergence.es_usd.max())
    ax.yaxis.set_major_formatter(FuncFormatter(millions))
    ax.set_xlabel("Number of scenarios (prefixes of one run)", color=INK_SECONDARY, fontsize=9)
    titled(ax, "Student-t capital convergence", "Base book at the estimated ν, USD millions")
    fig.subplots_adjust(left=0.085, right=0.975, top=0.86, bottom=0.14)
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_v1")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--costs", type=Path, default=Path("books/hedge_costs.csv"),
                        help="Pair A's hedge cost file (standard 3.4)")
    parser.add_argument("--no-figures", action="store_true", help="Write the tables only")
    args = parser.parse_args()
    out = args.results_dir
    universe, positions = load_inputs(args.data_dir)

    everything = collect_summaries(out)
    everything.to_csv(out / "results.csv", index=False)
    table, n_sims, seed = comparable(everything)
    skipped = len(everything) - len(table)
    print(f"{len(everything)} summaries in {out.name}/; comparing the {len(table)} at "
          f"{n_sims:,} scenarios and seed {seed}"
          + (f" ({skipped} from other runs left out)" if skipped else ""))
    missing = [MODEL_NAMES[m] for m in MODELS if m not in set(table.model)]
    if missing:
        print(f"No results yet for: {', '.join(missing)}")

    experiments = read_experiments(out)
    table = book_methods(table, experiments)
    print("Stress books and hedges compared for: "
          + ", ".join(MODEL_NAMES[m] for m in BOOK_MODELS))
    comparison = model_comparison(table)
    comparison.to_csv(out / "comparison_models.csv", index=False)
    paired = read_paired(out, table)
    changes = capital_changes(table, paired)
    changes["kind"] = "assumption"
    if experiments is not None:
        kinds = experiments.drop_duplicates("label").set_index("label").kind
        changes["kind"] = changes.scenario.map(kinds).fillna("assumption")
    kind_order = {"assumption": 0, "stress": 1, "hedge": 2}
    changes = (changes.assign(_k=changes.kind.map(kind_order),
                              _m=changes.model.map({m: i for i, m in enumerate(MODELS)}))
               .sort_values(["_k", "scenario", "_m"]).drop(columns=["_k", "_m"])
               .reset_index(drop=True))
    first = ["model", "scenario", "label", "kind", "base_capital_usd", "capital_usd",
             "change_usd", "change_pct", "diff_ci_lo_usd", "diff_ci_hi_usd", "noise",
             "base_es_usd", "es_usd", "es_change_usd", "es_change_pct",
             "es_diff_ci_lo_usd", "es_diff_ci_hi_usd", "es_noise"]
    changes = changes[first + [c for c in changes.columns if c not in first]]
    changes.to_csv(out / "change_in_capital.csv", index=False)
    sweep = nu_sweep(table)
    sweep.to_csv(out / "nu_sweep.csv", index=False)
    issuers = issuer_comparison(out, universe, positions)
    by_rating = rating_comparison(issuers)
    by_rating.to_csv(out / "comparison_by_rating.csv", index=False)
    blocks = block_comparison(out)
    blocks.to_csv(out / "comparison_by_block.csv", index=False)
    blocks_lgd75 = block_comparison(out, "lgd75")
    if blocks_lgd75 is not None:
        blocks_lgd75.to_csv(out / "comparison_by_block_lgd75.csv", index=False)
    both = {"gauss_contribution_usd", "t_contribution_usd"} <= set(issuers.columns)
    if both:
        issuers.nlargest(10, "t_contribution_usd").to_csv(
            out / "top_issuers_GAUSS_vs_T.csv", index=False)
    hedges = ranking = None
    if (changes.kind == "hedge").any():
        costs_path = args.costs if args.costs.is_absolute() else ROOT / args.costs
        costs = pd.read_csv(costs_path) if costs_path.exists() else None
        if costs is None:
            print(f"No {costs_path}; the hedge table has no cost columns")
        hedges = hedge_comparison(changes, costs, experiments)
        hedges.to_csv(out / "hedge_comparison.csv", index=False)
        ranking = hedge_ranking(hedges)
        ranking.to_csv(out / "hedge_ranking.csv", index=False)

    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print("\nCapital by scenario (USD millions)")
        shown = comparison.copy()
        for column in shown.columns:
            if column.endswith("_usd"):
                shown[column] = shown[column] / 1e6
        print(shown.to_string(index=False))
        print("\nnu sweep on the base book (USD millions)")
        shown = sweep.drop(columns=["model"]).copy()
        for column in shown.columns:
            if column.endswith("_usd"):
                shown[column] = shown[column] / 1e6
        print(shown.to_string(index=False))
        print("\nContribution by rating notch, base book (USD millions; ratios to SA on"
              " the capital scale)")
        shown = by_rating.copy()
        shown["pd_1y"] = shown.pd_1y.map("{:.2%}".format)
        shown["rw_sa"] = shown.rw_sa.map("{:.1%}".format)
        for column in shown.columns:
            if column.endswith("_usd"):
                shown[column] = shown[column] / 1e6
        print(shown.to_string(index=False))
        print("\nContribution by block, base book (USD millions)")
        shown = blocks.copy()
        for column in shown.columns:
            if column.endswith("_usd"):
                shown[column] = shown[column] / 1e6
        print(shown.to_string(index=False))
        if hedges is not None:
            print("\nHedges (USD millions; effectiveness in % of each method's own base)")
            shown = hedges[["label", "model", "hedged_capital_usd", "capital_saved_usd",
                            "saved_ci_lo_usd", "saved_ci_hi_usd", "effectiveness_pct",
                            "efficiency", "rank_equal_notional", "rank_equal_cost",
                            "noise"]].copy()
            for column in shown.columns:
                if column.endswith("_usd"):
                    shown[column] = shown[column] / 1e6
            print(shown.to_string(index=False))
            print("\nHedge ranking by method")
            print(ranking.to_string(index=False))

    if args.no_figures:
        return
    plot_nu_sweep(sweep, out / "nu_sweep_T.png")
    plot_tornado(changes, out / "tornado.png", experiments)
    if {"GAUSS", "T"} & set(changes.model):
        plot_tornado(changes, out / "tornado_es.png", experiments, measure="es")
    if "sa_capital_usd" in blocks:
        plot_baseline_blocks(blocks, out / "baseline_by_block.png")
    if blocks_lgd75 is not None and "sa_capital_usd" in blocks_lgd75:
        plot_baseline_blocks(blocks_lgd75, out / "baseline_by_block_lgd75.png", "lgd75")
    if {"gauss_over_sa", "t_over_sa"} <= set(by_rating.columns):
        plot_ratio_by_rating(by_rating, out / "ratio_by_rating.png")
    if hedges is not None:
        plot_hedges(hedges, out / "hedge_effectiveness.png")
    if both:
        plot_top_issuers(issuers, out / "top_issuers_T_base.png")
    counts_path, profile_path = out / "default_counts_base.csv", out / "tail_profile_base.csv"
    if counts_path.exists() and profile_path.exists():
        plot_tail_dependence(pd.read_csv(counts_path), pd.read_csv(profile_path),
                             out / "tail_dependence_T_base.png")
    else:
        print("Run part_c_t/validate_t.py first for the tail-dependence figure")
    convergence_path = out / "convergence_T_base.csv"
    if convergence_path.exists():
        plot_convergence(pd.read_csv(convergence_path), out / "convergence_T_base.png")


if __name__ == "__main__":
    main()
