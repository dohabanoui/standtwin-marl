"""Compares a reproduction with the published results (Tables 1-3).

  python -m experiments.compare_results --out replication

Prints the mean daily cost of every method in both runs and writes DIR/comparison.csv. The command fails if a table
or a method is missing. Differences are reported, not judged: heuristics are deterministic, whereas CP-SAT (wall-clock
time limit) and newly trained policies (parallel sampling) vary slightly between runs.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from standtwin.config import path

TABLES = {"T_main": (["Method"], "cost"), "T_realism": (["source"], "real_cost"),
          "T_stress": (["setting", "method"], "cost")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory of the reproduction")
    ap.add_argument("--reference", default="results", help="published results")
    a = ap.parse_args()
    rows = []
    for name, (keys, col) in TABLES.items():
        ref = pd.read_csv(path(a.reference, "tables", name + ".csv"))
        new = pd.read_csv(path(a.out, "tables", name + ".csv"))
        m = ref[keys + [col]].merge(new[keys + [col]], on=keys, how="left", suffixes=("_published", "_reproduced"))
        if m[col + "_reproduced"].isna().any():
            raise SystemExit(f"{name}: rows missing in {a.out}: "
                             f"{m[m[col + '_reproduced'].isna()][keys].to_dict('records')}")
        for _, r in m.iterrows():
            p, q = r[col + "_published"], r[col + "_reproduced"]
            rows.append({"table": name, "row": " / ".join(str(r[k]) for k in keys), "published_cost": round(p, 1),
                         "reproduced_cost": round(q, 1), "difference_pct": round(100 * (q - p) / p, 2)})
    t = pd.DataFrame(rows)
    t.to_csv(path(a.out, "comparison.csv"), index=False)
    print(t.to_string(index=False))
    print(f"largest absolute difference: {t.difference_pct.abs().max():.2f}%")


if __name__ == "__main__":
    main()
