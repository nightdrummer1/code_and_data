# -*- coding: utf-8 -*-
"""Compare the neighbour statistics of ``with_test`` against the two no-test pools.

Inputs are written by ``neighbour_stats.py``.  For every held-out error sample of
``within_system_runs`` the ten nearest training samples were recorded in three
modes:

    with_test        model trained on 80 %, error sample held out,
                     pool = the 80 % training rows
    no_test_all      model trained on 100 %, pool = all 1,326 rows
    no_test_train80  model trained on 100 %, pool = the same 80 % rows

This script compares ``with_test`` with each no-test pool, sample by sample:

  1. intersection size of the two 10-neighbour sets (and Jaccard index);
  2. for the shared neighbours: cosine similarities and distances
     (difference, absolute difference, Pearson correlation).

Outputs (``results/neighbour_comparison/``):
    compare_by_error_<pool>.csv    one row per error sample
    compare_by_system_<pool>.csv   aggregated per system
    compare_summary.json           pooled numbers for both pools
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
IN = HERE / "results" / "neighbour_analysis"
OUT = HERE / "results" / "neighbour_comparison"

BASE = "with_test"
TARGETS = ["no_test_all", "no_test_train80"]


def neighbour_blocks(long: pd.DataFrame, mode: str, system: str, seed: int):
    block = long[(long["mode"] == mode) & (long["system"] == system)
                 & (long["seed"] == seed)]
    return {key: g.set_index("neighbour")[["cos", "distance", "neighbour_class"]]
            for key, g in block.groupby("error")}


def compare_pool(long: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows = []
    for (system, seed), _ in long[long["mode"] == BASE].groupby(["system", "seed"]):
        a_blocks = neighbour_blocks(long, BASE, system, seed)
        b_blocks = neighbour_blocks(long, target, system, seed)
        for key in sorted(set(a_blocks) & set(b_blocks)):
            a, b = a_blocks[key], b_blocks[key]
            inter = set(a.index) & set(b.index)
            shared = sorted(inter)
            rows.append({
                "system": system, "seed": seed, "error": key,
                "n_common_neighbours": len(inter),
                "jaccard": len(inter) / len(set(a.index) | set(b.index)),
                "cos_with_test_shared": float(a.loc[shared, "cos"].mean()) if shared else np.nan,
                "cos_target_shared": float(b.loc[shared, "cos"].mean()) if shared else np.nan,
                "dist_with_test_shared": float(a.loc[shared, "distance"].mean()) if shared else np.nan,
                "dist_target_shared": float(b.loc[shared, "distance"].mean()) if shared else np.nan,
            })

    by_error = pd.DataFrame(rows)
    if by_error.empty:
        raise SystemExit(f"{target}: no matched error samples")
    by_error["d_cos"] = by_error["cos_target_shared"] - by_error["cos_with_test_shared"]
    by_error["d_dist"] = by_error["dist_target_shared"] - by_error["dist_with_test_shared"]

    by_system = (by_error.groupby("system")
                 .agg(n_matched=("error", "count"),
                      mean_intersection=("n_common_neighbours", "mean"),
                      mean_jaccard=("jaccard", "mean"),
                      share_ge5=("n_common_neighbours", lambda s: float((s >= 5).mean())),
                      mean_d_cos=("d_cos", "mean"),
                      mean_d_dist=("d_dist", "mean"))
                 .reset_index()
                 .sort_values("mean_intersection", ascending=False))

    summary = {
        "pool": target,
        "n_matched_errors": int(len(by_error)),
        "mean_intersection_out_of_10": float(by_error["n_common_neighbours"].mean()),
        "median_intersection": float(by_error["n_common_neighbours"].median()),
        "mean_jaccard": float(by_error["jaccard"].mean()),
        "share_with_ge5_shared": float((by_error["n_common_neighbours"] >= 5).mean()),
        "share_with_zero_shared": float((by_error["n_common_neighbours"] == 0).mean()),
        "mean_d_cos": float(by_error["d_cos"].mean()),
        "mean_abs_d_cos": float(by_error["d_cos"].abs().mean()),
        "mean_d_dist": float(by_error["d_dist"].mean()),
        "mean_abs_d_dist": float(by_error["d_dist"].abs().mean()),
        "pearson_cos_shared": float(by_error["cos_with_test_shared"].corr(
            by_error["cos_target_shared"])),
        "pearson_dist_shared": float(by_error["dist_with_test_shared"].corr(
            by_error["dist_target_shared"])),
    }
    return by_error, by_system, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=IN)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    long = pd.read_csv(args.input / "neighbour_long.csv", encoding="utf-8-sig")
    args.out.mkdir(parents=True, exist_ok=True)

    all_summaries = {}
    for target in TARGETS:
        by_error, by_system, summary = compare_pool(long, target)
        by_error.to_csv(args.out / f"compare_by_error_{target}.csv", index=False,
                        encoding="utf-8-sig")
        by_system.to_csv(args.out / f"compare_by_system_{target}.csv", index=False,
                         encoding="utf-8-sig")
        all_summaries[target] = summary
        print(f"\n=== {BASE} vs {target} ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(by_system.round(3).to_string(index=False))

    (args.out / "compare_summary.json").write_text(
        json.dumps({"base": BASE, "targets": all_summaries}, indent=2,
                   ensure_ascii=False), encoding="utf-8")
    print("\nsaved to", args.out)


if __name__ == "__main__":
    main()
