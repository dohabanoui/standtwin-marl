"""Orchestration des expériences de l'article.

  --stage train : entraîne toutes les politiques (E1/E2/E3)
  --stage eval  : évalue sur les journées réelles 2024 (E1–E5) et écrit results/eval_*.csv

E1 : performance (heuristiques, CP-SAT glissant, MAPPO) sur 122 journées 2024 rejouées
E2 : réalisme du générateur d'entraînement (MAPPO entraîné sur complet / sans propagation / indépendant /
     journées historiques 2023), test sur les mêmes journées 2024
E3 : architecture (MAPPO par jetées, IPPO, PPO agent unique centralisé)
E4 : stress (fermeture de 10 % et 20 % des stands de contact)
E5 : qualité de l'information (σ0 de l'erreur d'ETA = 5, 10, 20 min)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

from standtwin.config import load_config

TRAIN_RUNS = (
    [("mappo", "proposed", s) for s in (0, 1, 2)]
    + [("mappo", src, s) for src in ("noprop", "independent", "real") for s in (0, 1)]
    + [("ippo", "proposed", s) for s in (0, 1)]
    + [("ppo_central", "proposed", s) for s in (0, 1)]
    + [("mappotm", "proposed", 0)]
    + [("mappodr", "proposed", s) for s in (0, 1, 2)]
)


def model_dir(cfg, variant, source, seed):
    return os.path.join(cfg["paths"]["models"], f"{variant}_{source}_s{seed}")


def stage_train(cfg, updates):
    for variant, source, seed in TRAIN_RUNS:
        d = model_dir(cfg, variant, source, seed)
        if os.path.exists(os.path.join(d, "meta.json")):
            print("skip", d, flush=True)
            continue
        cmd = [sys.executable, "-u", "-m", "experiments.train", "--variant", variant, "--source", source,
               "--seed", str(seed), "--updates", str(updates)]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


def stage_eval(cfg, which):
    from standtwin.eval.run_eval import run, test_jobs
    res = cfg["paths"]["results"]
    jobs = test_jobs(cfg)
    models = {}
    for variant, source, seed in TRAIN_RUNS:
        d = model_dir(cfg, variant, source, seed)
        if os.path.exists(os.path.join(d, "best.pt")):
            models[f"{variant}-{source}-s{seed}"] = {"dir": d, "variant": variant}
    if "e1" in which:
        m = {k: None for k in ("B0-static", "B1r-reactive", "B1-greedy", "B1t-threshold", "B2-rolling-cpsat")}
        m.update(models)
        run(m, jobs, cfg["ppo"]["workers"], os.path.join(res, "eval_main.csv"))
    best = {k: v for k, v in models.items() if k.startswith(("mappo-proposed", "mappodr-proposed"))}
    if "e4" in which:
        for frac in (0.1, 0.2):
            j = test_jobs(cfg, closed_frac=frac)
            m = {k: None for k in ("B1r-reactive", "B1-greedy", "B1t-threshold", "B2-rolling-cpsat")}
            m.update(best)
            run(m, j, cfg["ppo"]["workers"], os.path.join(res, f"eval_closure{int(frac * 100)}.csv"))
    if "e5" in which:
        for s0 in (5.0, 20.0):
            j = test_jobs(cfg, eta_sigma0=s0)
            m = {k: None for k in ("B1r-reactive", "B1-greedy", "B1t-threshold", "B2-rolling-cpsat")}
            m.update(best)
            run(m, j, cfg["ppo"]["workers"], os.path.join(res, f"eval_sigma{int(s0)}.csv"))
    if "gap" in which:
        # écart simulation -> réel : mêmes journées 2024, horaires générés (calibrage 2023) au lieu du réel
        j = test_jobs(cfg, source="proposed")
        for n, x in enumerate(j):
            x["scen_seed"] = 500 + n
        m = {k: None for k in ("B1-greedy", "B1t-threshold")}
        m.update(models)
        run(m, j, cfg["ppo"]["workers"], os.path.join(res, "eval_simgap.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "eval"], required=True)
    ap.add_argument("--updates", type=int, default=None)
    ap.add_argument("--which", default="e1,e4,e5,gap")
    a = ap.parse_args()
    cfg = load_config()
    if a.stage == "train":
        stage_train(cfg, a.updates or cfg["ppo"]["updates"])
    else:
        stage_eval(cfg, a.which.split(","))


if __name__ == "__main__":
    main()
