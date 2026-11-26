"""Send every stress book and every hedge through all three engines.

Examples:
    python part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv
    python part_c_t/run_experiments.py --label fallen_angel --kind stress \\
        --universe books/fallen_angel_universe.csv
    python part_c_t/run_experiments.py --label hedge_a --kind hedge \\
        --add-positions books/hedge_a_rows.csv --hedge-cost 806892.27
    python part_c_t/run_experiments.py --manifest part_c_t/experiments_manifest.csv \\
        --n-sims 20000 --n-bootstrap 30 --output-dir results/smoke

A stress book replaces the base positions (--positions) and/or the base
universe (--universe), for example names downgraded or a concentrated book. A
hedge adds rows to the base book (--add-positions); index hedges must already
be split into constituents with core.decompose_index. Each experiment runs
through the standardised charge, the Gaussian copula and the Student-t copula
at the estimated nu, with the same seed and scenario count as the base runs, so
a change in capital is the change in the book, not simulation noise.

Writes results_<MODEL>_<label>*.csv for each engine, as the single-model
runners do, and one row per experiment and model in experiments.csv: capital,
the change against that model's base book and, for hedges, the capital saved,
the share of capital it removes (effectiveness) and the capital saved per USD
of hedge cost (efficiency). Then run part_c_t/paired_intervals.py for the
noise rule and part_c_t/compare_models.py for the tables and figures; the
hedge ranks of the standard (equal notional, equal cost, a-SA unranked) are set
there, in hedge_comparison.csv.

The assumption scenarios (lgd75, the loading scenarios, the nu sweep) stay with
run_gauss.py, run_t.py and run_sa.py; their names are reserved here.
"""
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import (CONFIDENCE, DEFAULT_SEED, load_inputs, risk_weight, run_model,
                  save_results, standardised_charge, validate_inputs)
from part_a_sa.run_sa import ASSUMPTION_ONLY
from part_a_sa.run_sa import save as save_sa
from part_c_t.run_t import NU_SWEEP, read_nu

MODELS = ["SA", "GAUSS", "T"]
KINDS = ["stress", "hedge"]
RESERVED = {"base", *ASSUMPTION_ONLY, *NU_SWEEP}
RECOVERY = 0.40
LGD_BY_SENIORITY = {"SENIOR": 0.75, "SUBORDINATED": 1.00}


@dataclass
class Experiment:
    label: str
    kind: str
    positions: Path = None
    universe: Path = None
    add_positions: Path = None
    hedge_cost_usd: float = np.nan
    description: str = ""


def resolve(value):
    """A manifest path is relative to the repository root."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return None
    path = Path(str(value).strip())
    return path if path.is_absolute() else ROOT / path


def read_manifest(path):
    """One experiment per row; lines starting with # are ignored."""
    table = pd.read_csv(path, comment="#", skipinitialspace=True)
    table.columns = table.columns.str.strip()
    missing = {"label", "kind"} - set(table.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if table.label.duplicated().any():
        duplicated = sorted(table.label[table.label.duplicated()])
        raise ValueError(f"{path}: duplicate labels {duplicated}")
    experiments = []
    for row in table.itertuples(index=False):
        cost = getattr(row, "hedge_cost_usd", np.nan)
        experiments.append(Experiment(
            label=str(row.label).strip(), kind=str(row.kind).strip().lower(),
            positions=resolve(getattr(row, "positions", None)),
            universe=resolve(getattr(row, "universe", None)),
            add_positions=resolve(getattr(row, "add_positions", None)),
            hedge_cost_usd=float(cost) if pd.notna(cost) else np.nan,
            description=str(getattr(row, "description", "") or "").strip()))
    return experiments


def check_experiment(spec):
    if spec.kind not in KINDS:
        raise ValueError(f"{spec.label}: kind must be one of {KINDS}")
    if not spec.label.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"{spec.label}: use letters, digits, _ and - only (it names files)")
    if spec.label in RESERVED or spec.label.startswith("nu_"):
        raise ValueError(f"{spec.label}: reserved for an assumption scenario; pick another label")
    if spec.kind == "hedge" and (spec.add_positions is None or spec.positions is not None):
        raise ValueError(f"{spec.label}: a hedge adds rows with add_positions to the base book")
    if spec.kind == "stress" and spec.positions is None and spec.universe is None:
        raise ValueError(f"{spec.label}: a stress book needs positions and/or universe")
    for path in [spec.positions, spec.universe, spec.add_positions]:
        if path is not None and not path.exists():
            raise FileNotFoundError(f"{spec.label}: {path} does not exist")


def build_book(spec, universe, positions):
    """The universe and positions this experiment runs on, checked for both engines."""
    if spec.universe is not None:
        universe = pd.read_csv(spec.universe)
    if spec.positions is not None:
        positions = pd.read_csv(spec.positions)
    if spec.add_positions is not None:
        added = pd.read_csv(spec.add_positions)
        if "maturity" not in added or added.maturity.isna().any():
            # Without it the standardised charge would scale no position by maturity.
            raise ValueError(f"{spec.label}: every added position needs a maturity date")
        clash = set(added.position_id) & set(positions.position_id)
        if clash:
            raise ValueError(f"{spec.label}: position_id already in the base book: "
                             f"{sorted(clash)[:5]}")
        positions = pd.concat([positions, added], ignore_index=True)
    if "lgd_sa" not in positions or positions.lgd_sa.isna().any():
        mapped = positions.seniority.str.upper().map(LGD_BY_SENIORITY)
        positions["lgd_sa"] = positions.get("lgd_sa", mapped).fillna(mapped)
    validate_inputs(universe, positions)
    # A downgrade must move the risk weight with the rating, or SA would not see it.
    expected = universe.rating_final.map(risk_weight)
    stale = universe.loc[~np.isclose(expected, universe.rw_sa), "issuer_id"]
    if len(stale):
        raise ValueError(f"{spec.label}: rw_sa does not match rating_final for "
                         f"{sorted(stale)[:5]}; "
                         "update rw_sa (and pd_1y) together with the rating")
    return universe, positions


def base_summary(output_dir, model, settings):
    """The base run this experiment is compared with, if it matches the settings."""
    path = output_dir / f"results_{model}_base.csv"
    if not path.exists():
        return None
    summary = pd.read_csv(path).iloc[0]
    if model == "SA":
        return summary
    same = (int(summary.n_sims) == settings["n_sims"] and int(summary.seed) == settings["seed"]
            and np.isclose(summary.recovery, RECOVERY)
            and np.isclose(summary.confidence, settings["confidence"])
            and (model == "GAUSS" or np.isclose(summary.nu, settings["nu"])))
    if not same:
        raise ValueError(
            f"{path.name} was run with other settings (n_sims {int(summary.n_sims):,}, seed "
            f"{int(summary.seed)}). Comparing against it would mix simulation noise into the "
            "change; use the same settings or another --output-dir.")
    return summary


def run_engine(model, label, universe, positions, settings):
    if model == "SA":
        return standardised_charge(universe, positions, label)
    return run_model(universe, positions, scenario=label, model=model,
                     nu=settings["nu"] if model == "T" else None, recovery=RECOVERY,
                     n_sims=settings["n_sims"], seed=settings["seed"],
                     confidence=settings["confidence"], n_bootstrap=settings["n_bootstrap"],
                     batch_size=settings["batch_size"])


def save_engine(model, result, output_dir, source):
    result["summary"]["positions_source"] = source
    if model == "SA":
        result["summary"]["sa_unchanged_by_construction"] = False
        save_sa(result, output_dir)
    else:
        result = {key: value for key, value in result.items() if key != "losses"}
        save_results(result, output_dir)


def ensure_base(models, output_dir, settings, universe, positions):
    """Read each model's base run, running it first when the folder has none."""
    bases = {}
    for model in models:
        summary = base_summary(output_dir, model, settings)
        if summary is None:
            print(f"No {model} base run in {output_dir}; running it first", flush=True)
            result = run_engine(model, "base", universe, positions, settings)
            save_engine(model, result, output_dir, "data_v1/portfolio.csv")
            summary = pd.Series(result["summary"])
        bases[model] = summary
    return bases


def describe(spec):
    """Inputs relative to the repository, with / on every platform, so files read the same."""
    parts = [f"{name}={path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path}"
             for name, path in [("positions", spec.positions), ("universe", spec.universe),
                                ("add_positions", spec.add_positions)] if path is not None]
    return "; ".join(parts)


def experiment_rows(spec, model, summary, base, hedge_notional):
    capital, base_capital = float(summary["capital_usd"]), float(base["capital_usd"])
    row = {"label": spec.label, "kind": spec.kind, "model": model,
           "description": spec.description, "inputs": describe(spec),
           "capital_usd": capital, "base_capital_usd": base_capital,
           "change_usd": capital - base_capital,
           "change_pct": (capital - base_capital) / base_capital if base_capital else np.nan,
           "es_usd": summary.get("es_usd", np.nan), "base_es_usd": base.get("es_usd", np.nan),
           "n_sims": summary.get("n_sims", np.nan), "seed": summary.get("seed", np.nan),
           "nu": summary.get("nu", np.nan), "run_utc": summary.get("run_utc", "")}
    if spec.kind == "hedge":
        saved = base_capital - capital
        row.update({
            "hedge_notional_usd": hedge_notional, "hedge_cost_usd": spec.hedge_cost_usd,
            "capital_saved_usd": saved,
            "effectiveness": saved / base_capital if base_capital else np.nan,
            "saved_per_mm_notional_usd":
                saved / (hedge_notional / 1e6) if hedge_notional else np.nan,
            "efficiency": saved / spec.hedge_cost_usd
            if pd.notna(spec.hedge_cost_usd) and spec.hedge_cost_usd > 0 else np.nan})
    return row


def write_table(rows, output_dir):
    path = output_dir / "experiments.csv"
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        rerun = new.set_index(["label", "model"]).index
        keep = ~old.set_index(["label", "model"]).index.isin(rerun)
        # rank_in_model came from an older version; hedge_comparison.csv now ranks.
        new = pd.concat([old[keep].drop(columns="rank_in_model", errors="ignore"), new],
                        ignore_index=True)
    order = {m: i for i, m in enumerate(MODELS)}
    new = (new.assign(_m=new.model.map(order)).sort_values(["kind", "label", "_m"])
           .drop(columns="_m").reset_index(drop=True))
    new.to_csv(path, index=False)
    return new


def print_table(table):
    shown = table.copy()
    for column in ["capital_usd", "base_capital_usd", "change_usd", "capital_saved_usd"]:
        if column in shown:
            shown[column] = shown[column] / 1e6
    columns = [c for c in ["kind", "label", "model", "base_capital_usd", "capital_usd",
                           "change_usd", "change_pct", "effectiveness", "efficiency"]
               if c in shown]
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print("\nExperiments (USD millions)")
        print(shown[columns].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path,
                        help="CSV: label, kind, positions, universe, add_positions, "
                             "hedge_cost_usd, description")
    parser.add_argument("--label")
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--positions", type=Path, help="Stress book: replaces the base positions")
    parser.add_argument("--universe", type=Path, help="Stress book: replaces the base universe")
    parser.add_argument("--add-positions", type=Path, help="Hedge: rows added to the base book")
    parser.add_argument("--hedge-cost", type=float, default=np.nan,
                        help="Hedge cost in USD, the denominator of efficiency")
    parser.add_argument("--description", default="")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_v1")
    parser.add_argument("--output-dir", type=Path,
                        help="Override the published results directories for all models")
    parser.add_argument("--n-sims", type=int, default=1_000_000)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=10_000)
    args = parser.parse_args()
    gaussian_stress_dir = args.output_dir or ROOT / "results" / "gaussian_stress"
    args.output_dir = args.output_dir or ROOT / "results"

    if args.manifest and args.label:
        parser.error("use either --manifest or --label, not both")
    if args.manifest:
        experiments = read_manifest(args.manifest)
    elif args.label and args.kind:
        experiments = [Experiment(args.label, args.kind, args.positions, args.universe,
                                  args.add_positions, args.hedge_cost, args.description)]
    else:
        parser.error("give --manifest, or --label with --kind")
    if not experiments:
        parser.error("the manifest lists no experiments")
    for spec in experiments:
        check_experiment(spec)

    universe, positions = load_inputs(args.data_dir)
    settings = {"n_sims": args.n_sims, "seed": args.seed, "confidence": CONFIDENCE,
                "n_bootstrap": args.n_bootstrap, "batch_size": args.batch_size,
                "nu": read_nu(args.data_dir)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    books = {spec.label: build_book(spec, universe, positions) for spec in experiments}
    bases = ensure_base(args.models, args.output_dir, settings, universe, positions)

    rows = []
    for spec in experiments:
        book_universe, book_positions = books[spec.label]
        added = book_positions.iloc[len(positions):] if spec.add_positions is not None else None
        hedge_notional = float(added.notional_usd.sum()) if added is not None else np.nan
        source = describe(spec)
        for model in args.models:
            print(f"Running {spec.kind} {spec.label} through {model}", flush=True)
            result = run_engine(model, spec.label, book_universe, book_positions, settings)
            destination = args.output_dir
            if model == "GAUSS" and spec.kind == "stress":
                destination = gaussian_stress_dir
            save_engine(model, result, destination, source)
            rows.append(experiment_rows(spec, model, result["summary"], bases[model],
                                        hedge_notional))
    table = write_table(rows, args.output_dir)
    print_table(table[table.label.isin([spec.label for spec in experiments])])
    print(f"\nWrote {args.output_dir / 'experiments.csv'}; now run "
          "part_c_t/paired_intervals.py, then part_c_t/compare_models.py.")


if __name__ == "__main__":
    main()
