"""Selection-bias check: the base capital of 20 random books against the published book.

Run from the repository root:
    python part_c_t/random_books.py                  # Student-t (Pair C), the default
    python part_c_t/random_books.py --models GAUSS   # Pair B
    python part_c_t/random_books.py --models SA      # Pair A
    python part_c_t/random_books.py --summary-only   # tables and figure from what exists

Why: the 100 bonds of the published book were chosen by a rule (data_v1/README.md):
slots in proportion to the CDX sector x rating mix, then the most liquid eligible
names in each cell. data_v1/scripts/select_book.py also drew 20 control books
(data_v1/book_random.csv): the same slots per sector x rating cell, filled at
random from the same eligible names. If the published book's capital sits inside
the range of the random books, under every method, then picking the liquid
names did not tilt the result.

Each random book is built with the published construction rules
(data_v1/scripts/build_portfolio.py): USD 10mm long in each bond at its clean
price; the same 10-name financials CDS block (sold protection); five CDS-bond
basis packages re-picked from that book by the same fixed rule (TWO_WAY CDS
quote, not in the financials block, 3 IG + 2 HY, largest bond outstanding
first). build_book() is checked against data_v1/portfolio.csv at every run: fed
the published bond list it must give the same 115 rows (every column but isin,
which build_portfolio.py writes wrongly; see run_log.md).

The copulas draw one default matrix for the full 225-name universe (seed 772,
1,000,000 scenarios, the base settings) and price every book on it, so books
differ by their positions only, never by simulation noise: the same common
random numbers the engine uses. The published book must reproduce
results_<MODEL>_base.csv exactly, or the script stops.

Writes, in the results folder:
    random_books_<MODEL>.csv     one row per book (published + 20): capital, ES, book mix
    random_books_summary.csv     per measure: published value, random min / median / max,
                                 and the published book's rank among the 21
    random_books.png             each random book's % difference from the published book
Each pair writes only its own random_books_<MODEL>.csv; the summary and the figure
use whichever files exist, so they grow as the pairs run.
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import (CONFIDENCE, DEFAULT_SEED, load_inputs, portfolio_losses, prepare_issuers,
                  simulate_defaults, standardised_charge, var_es)
from part_c_t.run_t import read_nu

MODELS = ["SA", "GAUSS", "T"]
DEFAULT_MODELS = ["T"]
RECOVERY = 0.40

# Construction rules, as in data_v1/scripts/build_portfolio.py (importing it reruns the build).
VAL_DATE = pd.Timestamp("2026-10-14")
NOTIONAL = 10_000_000
CDS_MATURITY = pd.Timestamp("2031-12-20")
RISK_FREE, CDS_RECOVERY = 0.05, 0.40
N_BASIS = 5
LGD_SA = {"SENIOR": 0.75}
BOND_BLOCKS = {"IG": "IG bond book", "HY": "HY bond book"}
COLUMNS = ["position_id", "block", "issuer_id", "issuer_name", "index", "sector", "rating_final",
           "rating_class", "rw_sa", "pd_1y", "instrument", "side", "direction", "seniority",
           "lgd_sa", "notional_usd", "notional_signed_usd", "mv_usd", "pnl_usd", "maturity",
           "isin", "coupon_pct", "price_clean", "accrued", "cds_spread_bp", "cds_coupon_bp",
           "cds_quote_type", "cds_rpv01", "basis_package"]


def rpv01(spread_bp, maturity=CDS_MATURITY):
    """Copied from data_v1/scripts/build_portfolio.py."""
    lam = spread_bp / 1e4 / (1 - CDS_RECOVERY)
    dates = [maturity - pd.DateOffset(months=3 * k) for k in range(40)]
    dates = sorted(d for d in dates if d > VAL_DATE)
    t = np.array([(d - VAL_DATE).days for d in dates]) / 365.0
    dt = np.diff(np.concatenate([[0.0], t]))
    return float((dt * np.exp(-(RISK_FREE + lam) * t)).sum())


def read_market(data_dir):
    bonds = pd.read_csv(data_dir / "inputs" / "bonds.csv").set_index("issuer_id")
    cds = pd.read_csv(data_dir / "inputs" / "cds.csv")
    return bonds, cds[cds.type == "SINGLE"].set_index("id")


def build_book(bond_ids, universe, bonds, cds, fin_block):
    """115 positions: the given 100 bonds, the financials CDS block and five basis packages."""
    u = universe.set_index("issuer_id")
    rows = []

    def add(block, iid, instrument, side):
        r = {"block": block, "issuer_id": iid, "issuer_name": u.loc[iid, "issuer_name"],
             "index": u.loc[iid, "index"], "sector": u.loc[iid, "sector"],
             "rating_final": u.loc[iid, "rating_final"],
             "rating_class": u.loc[iid, "rating_class"], "rw_sa": u.loc[iid, "rw_sa"],
             "pd_1y": u.loc[iid, "pd_1y"], "instrument": instrument, "side": side,
             "notional_usd": NOTIONAL}
        if instrument == "BOND":
            b = bonds.loc[iid]
            r.update(direction="LONG", seniority=b["seniority"], isin=b["isin"],
                     coupon_pct=b["coupon"], maturity=b["maturity"],
                     price_clean=b["price_clean"], accrued=b["accrued"],
                     mv_usd=b["price_clean"] / 100 * NOTIONAL)
            r["pnl_usd"] = r["mv_usd"] - NOTIONAL
        else:
            c = cds.loc[iid]
            s, cpn = float(c.quote_5y_mid), float(c.coupon_bp)
            a = rpv01(s)
            buyer_value = (s - cpn) / 1e4 * a * NOTIONAL
            mv = buyer_value if side == "BUY_PROTECTION" else -buyer_value
            r.update(direction="SHORT" if side == "BUY_PROTECTION" else "LONG",
                     seniority="SENIOR", maturity=str(CDS_MATURITY.date()), cds_spread_bp=s,
                     cds_coupon_bp=cpn, cds_quote_type=c.quote_type, cds_rpv01=a,
                     mv_usd=mv, pnl_usd=mv)
        r["lgd_sa"] = LGD_SA[r["seniority"]]
        r["notional_signed_usd"] = NOTIONAL if r["direction"] == "LONG" else -NOTIONAL
        rows.append(r)

    classes = u.loc[list(bond_ids), "rating_class"]
    ordered = [i for i in bond_ids if classes[i] == "IG"] + [i for i in bond_ids
                                                            if classes[i] == "HY"]
    for iid in ordered:
        add(BOND_BLOCKS[classes[iid]], iid, "BOND", "LONG_BOND")
    for iid in fin_block:
        add("Financials CDS block", iid, "CDS", "SELL_PROTECTION")

    # Basis packages: the fixed rule of build_portfolio.py, applied to this book.
    held = pd.DataFrame({"issuer_id": ordered, "rating_class": [classes[i] for i in ordered]})
    held["quote_type"] = held.issuer_id.map(cds.quote_type)
    held["amt"] = held.issuer_id.map(bonds.amt_outstanding)
    cand = held[(held.quote_type == "TWO_WAY") & ~held.issuer_id.isin(fin_block)]
    n_ig = round(N_BASIS * 0.6)
    basis = pd.concat([
        cand[cand.rating_class == "IG"].sort_values(["amt", "issuer_id"],
                                                    ascending=[False, True]).head(n_ig),
        cand[cand.rating_class == "HY"].sort_values(["amt", "issuer_id"],
                                                    ascending=[False, True]).head(N_BASIS - n_ig)])
    for iid in basis.issuer_id:
        add("CDS-bond basis", iid, "CDS", "BUY_PROTECTION")

    book = pd.DataFrame(rows)
    book.insert(0, "position_id", [f"P{i:03d}" for i in range(1, len(book) + 1)])
    book["basis_package"] = book.issuer_id.isin(basis.issuer_id)
    return book.reindex(columns=COLUMNS)


def published_parts(data_dir):
    """The published bond list (in book order) and the financials CDS block."""
    book = pd.read_csv(data_dir / "book.csv")
    bond_ids = book[book.block.isin(BOND_BLOCKS.values())].issuer_id.tolist()
    return bond_ids, book[book.in_fin_cds_block].issuer_id.tolist()


def check_rebuild(data_dir, universe, positions, bonds, cds):
    """build_book() on the published bond list must give data_v1/portfolio.csv."""
    bond_ids, fin_block = published_parts(data_dir)
    rebuilt = build_book(bond_ids, universe, bonds, cds, fin_block)
    columns = [c for c in COLUMNS if c != "isin"]
    pd.testing.assert_frame_equal(rebuilt[columns].reset_index(drop=True),
                                  positions[columns].reset_index(drop=True),
                                  check_dtype=False, rtol=1e-12)
    return fin_block


def book_mix(book, universe):
    """What a reader needs to see why one book costs more than another."""
    bonds = book[book.instrument == "BOND"]
    weights = bonds.notional_usd / bonds.notional_usd.sum()
    band = bonds.issuer_id.map(universe.set_index("issuer_id").rating_band)
    hy = bonds.rating_class == "HY"
    return {"n_ig": int((~hy).sum()), "n_hy": int(hy.sum()),
            "avg_bond_rw": float((weights * bonds.rw_sa).sum()),
            "avg_bond_pd": float((weights * bonds.pd_1y).sum()),
            "hy_b_or_lower_share": float(band[hy].isin(["B", "CCC", "CC", "C"]).mean()),
            "basis_names": " ".join(book.loc[book.basis_package & (book.instrument == "CDS"),
                                             "issuer_id"])}


def all_books(data_dir, universe, bonds, cds, fin_block):
    bond_ids, _ = published_parts(data_dir)
    books = {"published": (np.nan, build_book(bond_ids, universe, bonds, cds, fin_block))}
    draws = pd.read_csv(data_dir / "book_random.csv")
    for seed, group in draws.groupby("seed"):
        books[f"random_{int(seed):02d}"] = (int(seed), build_book(
            group.issuer_id.tolist(), universe, bonds, cds, fin_block))
    return books


def run_copula(model, books, universe, base_positions, results_dir, nu, n_sims, seed,
               batch_size):
    """Price every book on one default matrix; the published book must match the base run."""
    base = results_dir / f"results_{model}_base.csv"
    if not base.exists():
        raise SystemExit(f"No {base.name}: run the {model} base case first")
    published = pd.read_csv(base).iloc[0]
    if int(published.n_sims) != n_sims or int(published.seed) != seed:
        raise SystemExit(f"{base.name} used n_sims {int(published.n_sims):,}, seed "
                         f"{int(published.seed)}; use the same settings")
    issuers = prepare_issuers(universe, base_positions, RECOVERY)
    defaults = simulate_defaults(issuers, n_sims, seed, batch_size, model,
                                 nu if model == "T" else None)
    out = {}
    for name, (_, book) in books.items():
        loss = prepare_issuers(universe, book, RECOVERY).loss_if_default_usd.to_numpy()
        out[name] = var_es(portfolio_losses(defaults, loss, batch_size), CONFIDENCE)
    var, es = out["published"]
    if not (np.isclose(var, published.var_usd, rtol=1e-12, atol=1e-3)
            and np.isclose(es, published.es_usd, rtol=1e-12, atol=1e-3)):
        raise SystemExit(f"The published book does not reproduce {base.name} "
                         f"(VaR {var:,.0f} against {published.var_usd:,.0f})")
    return out


def run(models, data_dir, results_dir, n_sims, seed, batch_size):
    universe, positions = load_inputs(data_dir)
    bonds, cds = read_market(data_dir)
    fin_block = check_rebuild(data_dir, universe, positions, bonds, cds)
    books = all_books(data_dir, universe, bonds, cds, fin_block)
    nu = read_nu(data_dir)
    stamp = datetime.now(timezone.utc).isoformat()
    for model in models:
        print(f"{model}: {len(books)} books", flush=True)
        if model == "SA":
            measures = {name: (standardised_charge(universe, book)["summary"]["capital_usd"],
                               np.nan) for name, (_, book) in books.items()}
        else:
            measures = run_copula(model, books, universe, positions, results_dir, nu, n_sims,
                                  seed, batch_size)
        rows = []
        for name, (sample, book) in books.items():
            capital, es = measures[name]
            row = {"book": name, "sample_seed": sample, "model": model, "capital_usd": capital,
                   "es_usd": es, **book_mix(book, universe)}
            if model != "SA":
                row.update(n_sims=n_sims, seed=seed, nu=nu if model == "T" else np.nan)
            row["run_utc"] = stamp
            rows.append(row)
        table = pd.DataFrame(rows)
        table.to_csv(results_dir / f"random_books_{model}.csv", index=False)
        spread = table[table.book != "published"].capital_usd
        print(f"  published {table.capital_usd.iloc[0] / 1e6:,.3f}; random "
              f"{spread.min() / 1e6:,.3f} to {spread.max() / 1e6:,.3f} "
              f"(median {spread.median() / 1e6:,.3f})", flush=True)


# ----------------------------------------------------------------- summary

MEASURES = [("SA", "capital_usd", "SA charge"), ("GAUSS", "capital_usd", "Gaussian VaR"),
            ("T", "capital_usd", "Student-t VaR"), ("GAUSS", "es_usd", "Gaussian ES"),
            ("T", "es_usd", "Student-t ES")]
RATIOS = [("GAUSS", "SA", "Gaussian VaR / SA"), ("T", "SA", "Student-t VaR / SA"),
          ("T", "GAUSS", "Student-t VaR / Gaussian VaR")]


def read_runs(results_dir):
    runs = {}
    for model in MODELS:
        path = results_dir / f"random_books_{model}.csv"
        if path.exists():
            runs[model] = pd.read_csv(path).set_index("book")
    return runs


def summary_row(measure, model, values):
    published, random = values["published"], values.drop("published")
    return {"measure": measure, "model": model, "published": published,
            "random_min": random.min(), "random_median": random.median(),
            "random_max": random.max(), "random_mean": random.mean(), "random_std": random.std(),
            "n_random": len(random),
            # 1 = the cheapest of the 21 books; 21 = the dearest.
            "published_rank_of_21": int((values < published).sum() + 1),
            "published_inside_range": bool(random.min() <= published <= random.max())}


def summarise(results_dir):
    runs = read_runs(results_dir)
    if not runs:
        return None
    rows = []
    for model, column, measure in MEASURES:
        if model in runs and runs[model][column].notna().all():
            rows.append(summary_row(measure, model, runs[model][column]))
    for top, bottom, measure in RATIOS:
        if top in runs and bottom in runs:
            rows.append(summary_row(measure, top,
                                    runs[top].capital_usd / runs[bottom].capital_usd))
    table = pd.DataFrame(rows)
    table.to_csv(results_dir / "random_books_summary.csv", index=False)
    return table


def plot(summary, results_dir):
    """Each random book's capital as a % difference from the published book.

    One row per measure (levels, then the method ratios), so every row shares
    one axis and the question, does the published book sit inside the random
    spread, reads straight off it.
    """
    from part_c_t.compare_models import (AXIS, GRID, INK, INK_SECONDARY, MODEL_COLOURS, SURFACE,
                                         new_figure, save, titled)
    runs = read_runs(results_dir)
    rows = []
    for model, column, name in MEASURES:
        if name in set(summary.measure):
            values = runs[model][column]
            rows.append((name, model, values, f"{values['published'] / 1e6:,.1f}"))
    ratio_start = len(rows)
    for top, bottom, name in RATIOS:
        if name in set(summary.measure):
            values = runs[top].capital_usd / runs[bottom].capital_usd
            rows.append((name, top, values, f"{values['published']:.2f}"))
    gap = 0.6 if 0 < ratio_start < len(rows) else 0.0
    ys = [i + (gap if i >= ratio_start else 0.0) for i in range(len(rows))]
    fig, (ax,) = new_figure(7.4, 1.9 + 0.42 * (len(rows) + gap))
    rng = np.random.default_rng(0)                     # vertical jitter only
    largest = 0.0
    for y, (name, model, values, _) in zip(ys, rows):
        change = (values / values["published"] - 1).drop("published") * 100
        largest = max(largest, change.abs().max())
        ax.scatter(change, y + rng.uniform(-0.14, 0.14, len(change)), s=24,
                   color=MODEL_COLOURS[model], alpha=0.5, linewidths=0, zorder=3)
        ax.scatter([0], [y], s=70, marker="D", color=SURFACE,
                   edgecolors=MODEL_COLOURS[model], linewidths=2, zorder=4)
    ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
    limit = max(1.0, np.ceil(largest * 1.15))
    ax.set_xlim(-limit, limit)
    ax.set_ylim(ys[-1] + 0.6, -0.6)
    ax.set_yticks(ys, [f"{name}  ({level})" for name, _, _, level in rows])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0")
    ax.set_xlabel("Random book against the published book", color=INK_SECONDARY, fontsize=9)
    if gap:
        ax.axhline(ratio_start - 0.5 + gap / 2, color=GRID, linewidth=0.8)
    titled(ax, "Published book against 20 random books",
           "Base case; dots = random books, diamond = published (its value in brackets)",
           "Same sector x rating slots, names drawn at random; every book on the same scenarios.")
    fig.subplots_adjust(left=0.34, right=0.97, top=1 - 0.95 / fig.get_figheight(),
                        bottom=0.62 / fig.get_figheight())
    save(fig, results_dir / "random_books.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=DEFAULT_MODELS,
                        help="Default T (Pair C). GAUSS is Pair B's, SA is Pair A's")
    parser.add_argument("--summary-only", action="store_true",
                        help="Only rebuild the summary table and figure from existing files")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_v1")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--n-sims", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        run(args.models, args.data_dir, args.results_dir, args.n_sims, args.seed,
            args.batch_size)
    summary = summarise(args.results_dir)
    if summary is None:
        raise SystemExit("No random_books_<MODEL>.csv yet")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        shown = summary.copy()
        money = ~shown.measure.str.contains("/")
        for column in ["published", "random_min", "random_median", "random_max",
                       "random_mean", "random_std"]:
            shown[column] = shown[column].astype(float)
            shown.loc[money, column] = shown.loc[money, column] / 1e6
        print("\nRandom-book check (USD millions; ratios as is)")
        print(shown.drop(columns=["model"]).to_string(index=False))
    if not args.no_figure:
        plot(summary, args.results_dir)


if __name__ == "__main__":
    main()
