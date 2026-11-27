"""Run the Basel MAR22 standardised default risk charge (Part A).

Examples:
    python part_a_sa/run_sa.py                       # base book -> results_SA_base*.csv
    python part_a_sa/run_sa.py --scenario all        # base + the shared copula scenarios
    python part_a_sa/run_sa.py --positions books/conc_len_20pct.csv --label conc_len_20pct

The charge is deterministic: no seed, no simulation, no intervals.

The copula scenarios lgd75, load_up25, load_down25 and load_2020 change only
model assumptions (recovery, loadings). The standardised charge uses the
regulatory LGD and no correlation, so it is unchanged by construction; writing
those rows lets the change-in-capital table and tornado chart show SA at zero.
Book changes (fallen angels, concentration, hedges) are run with --positions
and/or --universe and a --label.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import load_inputs, standardised_charge, validate_inputs

ASSUMPTION_ONLY = ["lgd75", "load_up25", "load_down25", "load_2020"]


def save(result, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"results_SA_{result['summary']['scenario']}"
    pd.DataFrame([result["summary"]]).to_csv(output_dir / f"{stem}.csv", index=False)
    result["issuers"].to_csv(output_dir / f"{stem}_issuers.csv", index=False)
    result["blocks"].to_csv(output_dir / f"{stem}_blocks.csv", index=False)


def report(result):
    s = result["summary"]
    print(f"\nSA  {s['scenario']}")
    print(f"  K_SA                 {s['capital_usd'] / 1e6:10.3f}  USD mm")
    print(f"  HBR                  {s['hbr']:10.4f}")
    print(f"  net long JTD         {s['net_long_jtd_usd'] / 1e6:10.3f}")
    print(f"  net short JTD        {s['net_short_jtd_usd'] / 1e6:10.3f}")
    print(f"  RW x net long        {s['rw_net_long_usd'] / 1e6:10.3f}")
    print(f"  RW x |net short|     {s['rw_net_short_usd'] / 1e6:10.3f}")
    blocks = result["blocks"].set_index("block").contribution_usd / 1e6
    for block, value in blocks.items():
        print(f"    {block:<24}{value:10.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", default="base",
                        help="base, all, or one of " + ", ".join(ASSUMPTION_ONLY))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_v1")
    parser.add_argument("--positions", type=Path, help="scenario position file (needs --label)")
    parser.add_argument("--universe", type=Path, help="scenario universe file (needs --label)")
    parser.add_argument("--label", help="scenario name for a custom book")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    universe, positions = load_inputs(args.data_dir)
    source = str((args.data_dir / "portfolio.csv").relative_to(ROOT)) \
        if args.data_dir.is_relative_to(ROOT) else str(args.data_dir / "portfolio.csv")

    if args.positions or args.universe:
        if not args.label:
            parser.error("--positions/--universe need --label so the base files are not overwritten")
        if args.positions:
            positions, source = pd.read_csv(args.positions), str(args.positions)
        if args.universe:
            universe = pd.read_csv(args.universe)
        validate_inputs(universe, positions)
        scenarios = [args.label]
    elif args.scenario == "all":
        scenarios = ["base"] + ASSUMPTION_ONLY
    elif args.scenario in ["base"] + ASSUMPTION_ONLY:
        scenarios = [args.scenario]
    else:
        parser.error(f"unknown scenario {args.scenario}")

    for scenario in scenarios:
        result = standardised_charge(universe, positions, scenario)
        result["summary"]["positions_source"] = source
        result["summary"]["sa_unchanged_by_construction"] = scenario in ASSUMPTION_ONLY
        save(result, args.output_dir)
        report(result)


if __name__ == "__main__":
    main()
