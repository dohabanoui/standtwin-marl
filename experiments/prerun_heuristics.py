"""Évalue les méthodes de référence (heuristiques, CP-SAT glissant) sur les jeux de test, dans des fichiers
cache results/eval_*_heur.csv repris ensuite par `run_all --stage eval` (utile pour paralléliser avec
l'entraînement : python -m experiments.prerun_heuristics --workers 2)."""
from __future__ import annotations

import argparse
import os

from standtwin.config import add_output_args, load_config, set_output
from standtwin.eval.run_eval import run, test_jobs

H5 = ("B0-static", "B1r-reactive", "B1-greedy", "B1t-threshold", "B2-rolling-cpsat")
H4 = ("B1r-reactive", "B1-greedy", "B1t-threshold", "B2-rolling-cpsat")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    add_output_args(ap)
    a = ap.parse_args()
    set_output(a)
    cfg = load_config()
    res = cfg["paths"]["results"]
    sets = [("eval_main", test_jobs(cfg), H5)]
    for frac in (0.1, 0.2):
        sets.append((f"eval_closure{int(frac * 100)}", test_jobs(cfg, closed_frac=frac), H4))
    for s0 in (5.0, 20.0):
        sets.append((f"eval_sigma{int(s0)}", test_jobs(cfg, eta_sigma0=s0), H4))
    gap = test_jobs(cfg, source="proposed")
    for n, x in enumerate(gap):
        x["scen_seed"] = 500 + n
    sets.append(("eval_simgap", gap, ("B1-greedy", "B1t-threshold")))
    for name, jobs, methods in sets:
        print(name, flush=True)
        run({m: None for m in methods}, jobs, a.workers, os.path.join(res, name + "_heur.csv"),
            log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
