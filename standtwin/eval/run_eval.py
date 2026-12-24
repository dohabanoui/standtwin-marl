"""Évaluation appariée : chaque méthode est rejouée sur les mêmes journées, avec les mêmes horaires réalisés et
les mêmes graines d'erreur d'ETA (nombres aléatoires communs)."""
from __future__ import annotations

import os
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HEURISTICS = ("B0-static", "B1r-reactive", "B1-greedy", "B1t-threshold", "B2-rolling-cpsat")


def _make_policy(method, model_dir=None, variant=None, cfg=None):
    from standtwin.policies import baselines as B
    if method == "B0-static":
        return B.Static()
    if method == "B1r-reactive":
        return B.GreedyReactive()
    if method == "B1-greedy":
        return B.Greedy()
    if method == "B1t-threshold":
        return B.GreedyThreshold()
    if method == "B2-rolling-cpsat":
        tw = cfg["twin"]
        return B.RollingCPSAT(tw["rolling_period"], tw["rolling_window"], tw["rolling_time_limit_s"])
    raise ValueError(method)


def _job(args):
    method, job, model = args
    import torch
    torch.set_num_threads(1)
    from standtwin.eval.episode import context, make_sim
    from standtwin.policies.baselines import run_policy
    cfg = context()[0]
    t0 = time.time()
    if model is None:
        pol = _make_policy(method, cfg=cfg)
        sim = make_sim(job["date"], job["source"], job.get("scen_seed", 0), job["eta_seed"], triggers=pol.triggers,
                       eta_sigma0=job.get("eta_sigma0"), closed_frac=job.get("closed_frac", 0.0),
                       closure_seed=job.get("closure_seed", 0))
        k = run_policy(sim, pol)
    else:
        from standtwin.marl.mappo import VARIANTS, _episode, load_policy
        pol = load_policy(model["dir"], model["variant"])
        _, k = _episode(pol, {**job, "central": VARIANTS[model["variant"]]["central"]}, greedy=True)
    k.update({"method": method, "date": job["date"], "source": job["source"], "eta_seed": job["eta_seed"],
              "eta_sigma0": job.get("eta_sigma0"), "closed_frac": job.get("closed_frac", 0.0),
              "runtime_s": time.time() - t0})
    return k


def run(methods: dict, jobs: list, workers: int = 8, out_csv: str | None = None, log=print,
        resume: bool = True) -> pd.DataFrame:
    """methods : {nom: None (heuristique) | {"dir":..., "variant":...}}."""
    tasks = [(m, j, mdl) for m, mdl in methods.items() for j in jobs]
    # reprise : on saute les (méthode, jour) déjà calculés dans out_csv ou dans le cache *_heur.csv
    rows, done = [], set()
    if out_csv and resume:
        for p in (out_csv, out_csv.replace(".csv", "_heur.csv")):
            if os.path.exists(p):
                old = pd.read_csv(p)
                rows += old.to_dict("records")
                done |= set(zip(old["method"], old["date"].astype(str)))
        tasks = [t for t in tasks if (t[0], t[1]["date"]) not in done]
        if done:
            log(f"  reprise : {len(done)} résultats existants, {len(tasks)} tâches restantes")
    # les tâches CP-SAT (longues) d'abord, pour équilibrer la charge
    tasks.sort(key=lambda t: 0 if t[0] == "B2-rolling-cpsat" else 1)
    ctx = get_context("spawn")
    with ctx.Pool(workers) as pool:
        for n, r in enumerate(pool.imap_unordered(_job, tasks, chunksize=1)):
            rows.append(r)
            if (n + 1) % 50 == 0:
                log(f"  {n + 1}/{len(tasks)} done")
                if out_csv:
                    pd.DataFrame(rows).to_csv(out_csv, index=False)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(subset=["method", "date"], keep="last")
    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def test_jobs(cfg, every=None, source="real", eta_sigma0=None, closed_frac=0.0):
    from standtwin.data import days as D
    from standtwin.eval.episode import context
    _, rot, _, _ = context()
    days = D.days_in(rot, cfg["split"]["test"], every=every or cfg["split"]["test_every"])
    return [{"date": str(d)[:10], "source": source, "scen_seed": 0, "eta_seed": 20240000 + i,
             "eta_sigma0": eta_sigma0, "closed_frac": closed_frac, "closure_seed": 77 + i}
            for i, d in enumerate(days)]
