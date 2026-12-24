"""Orchestration des expériences de l'article.

  --stage train : entraîne toutes les politiques (E1/E2/E3)
  --stage eval  : évalue sur les journées réelles 2024 (E1–E5) et écrit results/eval_*.csv

E1 : performance (heuristiques, CP-SAT glissant, MAPPO) sur 122 journées 2024 rejouées
E2 : réalisme du générateur d'entraînement (MAPPO entraîné sur complet / sans propagation / indépendant /
     journées historiques 2023), test sur les mêmes journées 2024
E3 : architecture (MAPPO par jetées, IPPO, PPO agent unique centralisé) et attribution du crédit (mappotm)
E4 : stress (fermeture de 10 % et 20 % des stands de contact)
E5 : qualité de l'information (σ0 de l'erreur d'ETA = 5, 10, 20 min)

Existing outputs are skipped by default, so that an interrupted run can resume. For a clean reproduction:
  --out DIR   writes models and results to a new directory and leaves the published results/ untouched
  --force     recomputes and overwrites everything that already exists in the output directory
The command fails (non-zero exit code) if a training run fails, if a trained policy is missing, or if an
evaluation is incomplete.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

from standtwin.config import add_output_args, load_config, set_output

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


def stage_train(cfg, updates, force=False):
    skipped = 0
    for n, (variant, source, seed) in enumerate(TRAIN_RUNS, 1):
        d = model_dir(cfg, variant, source, seed)
        if os.path.exists(os.path.join(d, "meta.json")) and not force:
            print(f"[{n}/{len(TRAIN_RUNS)}] skip {d} (already trained; use --force or a new --out)", flush=True)
            skipped += 1
            continue
        if os.path.isdir(d):        # unfinished or forced run: start from an empty directory
            shutil.rmtree(d)
        print(f"[{n}/{len(TRAIN_RUNS)}]", end=" ")
        cmd = [sys.executable, "-u", "-m", "experiments.train", "--variant", variant, "--source", source,
               "--seed", str(seed), "--updates", str(updates)]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    print(f"training: {len(TRAIN_RUNS) - skipped} run(s) trained, {skipped} skipped", flush=True)


def stage_eval(cfg, which, force=False, every=None):
    from standtwin.eval.run_eval import run as run_eval, test_jobs as all_jobs

    def test_jobs(cfg, **kw):
        return all_jobs(cfg, every=every, **kw)

    def run(methods, jobs, workers, out_csv):
        print(f"evaluation {os.path.basename(out_csv)}: {len(methods)} methods x {len(jobs)} days", flush=True)
        df = run_eval(methods, jobs, workers, out_csv, resume=not force)
        got = set(zip(df["method"], df["date"].astype(str)))
        missing = [(m, j["date"]) for m in methods for j in jobs if (m, j["date"]) not in got]
        if missing:
            raise RuntimeError(f"{out_csv}: {len(missing)} evaluation(s) missing, e.g. {missing[0]}")

    res = cfg["paths"]["results"]
    os.makedirs(res, exist_ok=True)
    jobs = test_jobs(cfg)
    models, absent = {}, []
    for variant, source, seed in TRAIN_RUNS:
        d = model_dir(cfg, variant, source, seed)
        if os.path.exists(os.path.join(d, "best.pt")):
            models[f"{variant}-{source}-s{seed}"] = {"dir": d, "variant": variant}
        else:
            absent.append(d)
    if absent:
        raise FileNotFoundError(f"{len(absent)} of {len(TRAIN_RUNS)} trained policies are missing, e.g. {absent[0]}. "
                                "Run --stage train first, or pass --models results/models.")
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
    ap.add_argument("--which", default="e1,gap,e4,e5", help="e1 (E1-E3), gap (sim-to-real gap of E2), e4, e5")
    ap.add_argument("--force", action="store_true", help="recompute and overwrite existing outputs")
    ap.add_argument("--every", type=int, default=None,
                    help="evaluate one day out of N (default 3 = the 122 days of the article; larger = quick check)")
    add_output_args(ap)
    a = ap.parse_args()
    set_output(a)
    cfg = load_config()
    print(f"results: {cfg['paths']['results']}\nmodels : {cfg['paths']['models']}", flush=True)
    if a.stage == "train":
        stage_train(cfg, a.updates or cfg["ppo"]["updates"], a.force)
    else:
        stage_eval(cfg, a.which.split(","), a.force, a.every)


if __name__ == "__main__":
    main()
