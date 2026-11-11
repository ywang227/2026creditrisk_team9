"""Collect every model's results into comparison tables and the shared figures.

Run after the runners have written results/:
    python part_c_t/compare_models.py

Nothing is simulated here. The script reads results_<MODEL>_<scenario>.csv for
whichever of SA, GAUSS and T exist, so the standardised charge joins every table
and figure the moment Pair A writes results_SA_<scenario>.csv.

Tables: results.csv (long), comparison_models.csv, change_in_capital.csv,
nu_sweep.csv, comparison_by_rating.csv, comparison_by_block.csv,
top_issuers_GAUSS_vs_T.csv.
Figures: nu_sweep_T.png, tail_dependence_T_base.png, tornado_draft.png,
top_issuers_T_base.png, convergence_T_base.png.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
}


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


def capital_changes(table):
    """Change of each model's capital against that model's own base scenario."""
    rows = []
    for model, group in table.groupby("model", observed=True):
        capital = group.set_index("scenario").capital_usd
        if "base" not in capital:
            continue
        for scenario, value in capital.items():
            if scenario != "base":
                rows.append({"model": model, "scenario": scenario,
                             "base_capital_usd": capital["base"], "capital_usd": value})
        # The nu sweep ends at the Gaussian model itself.
        if model == "T" and "base" in table[table.model == "GAUSS"].scenario.values:
            gauss = table[(table.model == "GAUSS") & (table.scenario == "base")].capital_usd.iloc[0]
            rows.append({"model": model, "scenario": "gaussian_limit",
                         "base_capital_usd": capital["base"], "capital_usd": gauss})
    changes = pd.DataFrame(rows)
    changes["change_usd"] = changes.capital_usd - changes.base_capital_usd
    changes["change_pct"] = changes.change_usd / changes.base_capital_usd
    changes["label"] = changes.scenario.map(STRESS_LABELS).fillna(changes.scenario)
    return changes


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


def issuer_comparison(results_dir, universe, positions):
    """Per issuer: what each model attributes to it. Copulas: ES contribution."""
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
    return merged


def rating_comparison(issuers):
    """ES contribution by rating notch, and the copula-to-standardised ratio."""
    value_columns = [c for c in issuers.columns if c.endswith("_contribution_usd")]
    by = issuers.groupby("rating_final").agg(
        names=("issuer_id", "size"), pd_1y=("pd_1y", "first"), rw_sa=("rw_sa", "first"),
        net_notional_usd=("net_notional_usd", "sum"),
        **{c: (c, "sum") for c in value_columns})
    by = by.reindex([r for r in RATING_ORDER if r in by.index]).reset_index()
    if {"gauss_contribution_usd", "t_contribution_usd"} <= set(by.columns):
        by["t_over_gauss"] = by.t_contribution_usd / by.gauss_contribution_usd
    if "sa_contribution_usd" in by:
        # A notch with no standardised charge (a net short, say) has no ratio.
        charged = by.sa_contribution_usd.where(by.sa_contribution_usd > 0)
        for model in ["gauss", "t"]:
            if f"{model}_contribution_usd" in by:
                by[f"{model}_over_sa"] = by[f"{model}_contribution_usd"] / charged
    return by


def block_comparison(results_dir):
    frames = []
    for model in MODELS:
        path = results_dir / f"results_{model}_base_blocks.csv"
        if path.exists():
            frames.append(pd.read_csv(path).set_index("block").contribution_usd.rename(
                f"{model.lower()}_contribution_usd"))
    blocks = pd.concat(frames, axis=1).reset_index()
    if {"gauss_contribution_usd", "t_contribution_usd"} <= set(blocks.columns):
        blocks["t_over_gauss"] = blocks.t_contribution_usd / blocks.gauss_contribution_usd
    return blocks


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


def titled(ax, title, subtitle=None):
    ax.set_title(title, loc="left", color=INK, fontsize=10.5, fontweight="bold",
                 pad=22 if subtitle else 10)
    if subtitle:
        ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, 7),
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


def plot_tornado(changes, path):
    """Change in each model's capital, one input changed at a time."""
    shown = changes
    order = (shown.assign(size=shown.change_usd.abs()).groupby("label")["size"].max()
             .sort_values().index.tolist())
    models = [m for m in MODELS if m in set(shown.model)]
    fig, (ax,) = new_figure(7.4, 0.52 * len(order) + 1.6)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    thickness = 0.8 / max(len(models), 2)
    lo, hi = min(shown.change_usd.min(), 0), max(shown.change_usd.max(), 0)
    pad = 0.13 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-0.6, len(order) - 0.4)
    fig.subplots_adjust(left=0.29, right=0.975, top=1 - 0.62 / fig.get_figheight(),
                        bottom=0.45 / fig.get_figheight())
    for index, model in enumerate(models):
        rows = shown[shown.model == model].set_index("label").reindex(order)
        offset = (index - (len(models) - 1) / 2) * thickness
        y = np.arange(len(order)) - offset
        present = rows.change_usd.notna().to_numpy()
        rounded_barh(ax, y[present], rows.change_usd[present], thickness * 0.82,
                     MODEL_COLOURS[model])
        for position, value in zip(y[present], rows.change_usd[present]):
            ax.annotate(f"{value / 1e6:+,.0f}" if abs(value) >= 5e5 else "0", (value, position),
                        xytext=(4 if value >= 0 else -4, 0), textcoords="offset points",
                        ha="left" if value >= 0 else "right", va="center",
                        color=INK_SECONDARY, fontsize=8)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(np.arange(len(order)), order)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=9)
    ax.spines["bottom"].set_visible(False)
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v / 1e6:+,.0f}" if abs(v) > 1e-9 else "0"))
    titled(ax, "What moves capital" if "SA" in models else "What moves copula capital",
           "Change in capital against each model's own base book, USD millions")
    ax.legend(handles=[Patch(facecolor=MODEL_COLOURS[m], label=MODEL_NAMES[m]) for m in models],
              frameon=False, fontsize=8.5, labelcolor=INK_SECONDARY, handlelength=1.4,
              loc="lower right")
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

    comparison = model_comparison(table)
    comparison.to_csv(out / "comparison_models.csv", index=False)
    changes = capital_changes(table)
    changes.to_csv(out / "change_in_capital.csv", index=False)
    sweep = nu_sweep(table)
    sweep.to_csv(out / "nu_sweep.csv", index=False)
    issuers = issuer_comparison(out, universe, positions)
    by_rating = rating_comparison(issuers)
    by_rating.to_csv(out / "comparison_by_rating.csv", index=False)
    blocks = block_comparison(out)
    blocks.to_csv(out / "comparison_by_block.csv", index=False)
    both = {"gauss_contribution_usd", "t_contribution_usd"} <= set(issuers.columns)
    if both:
        issuers.nlargest(10, "t_contribution_usd").to_csv(
            out / "top_issuers_GAUSS_vs_T.csv", index=False)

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
        print("\nES contribution by rating notch, base book (USD millions)")
        shown = by_rating.copy()
        shown["pd_1y"] = shown.pd_1y.map("{:.2%}".format)
        shown["rw_sa"] = shown.rw_sa.map("{:.1%}".format)
        for column in shown.columns:
            if column.endswith("_usd"):
                shown[column] = shown[column] / 1e6
        print(shown.to_string(index=False))

    if args.no_figures:
        return
    plot_nu_sweep(sweep, out / "nu_sweep_T.png")
    plot_tornado(changes, out / "tornado_draft.png")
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
