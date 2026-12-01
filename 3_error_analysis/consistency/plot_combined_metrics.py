# -*- coding: utf-8 -*-
"""Draw the combined three-metric figure from the cached within/between results.

The cached tables are produced by ``probe_within_between_validation.py``; by
default they are expected in ``./probe_within_between_validation_30_repeats``
(override with ``--run-dir``).
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_within_between_repeats as mod


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        default=HERE / "probe_within_between_validation_30_repeats")
    parser.add_argument("--n-seeds", type=int, default=None)
    args = parser.parse_args()

    paired = pd.read_csv(args.run_dir / "paired_run_differences.csv")
    summary = pd.read_csv(args.run_dir / "within_between_summary.csv")
    n_seeds = args.n_seeds or int(paired["seed"].nunique())
    mod.plot_combined_metrics(paired, summary,
                              SimpleNamespace(output=args.run_dir, n_seeds=n_seeds))
    print("saved:", args.run_dir / "within_between_probe_validation_combined.png")


if __name__ == "__main__":
    main()
