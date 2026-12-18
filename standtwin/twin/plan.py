"""Compatibilité rotation–stand et plan de la veille (CP-SAT avec indice glouton).

Plan : chaque rotation reçoit un stand compatible ; deux rotations d'un même stand sont séparées d'au moins
`b_plan` minutes sur les horaires programmés. Objectif : passagers × distance à l'atrium, avec une forte
pénalité pour les stands éloignés et une pénalité encore plus forte pour une rotation non affectée.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

CAT_RANK = {"RJ": 0, "NB": 1, "WB": 2}
REMOTE_PENALTY = 200_000      # >> pax × distance d'un stand de contact (≤ 250 × 800)
UNASSIGNED_PENALTY = 2_000_000


def compat_matrix(day: pd.DataFrame, stands: pd.DataFrame, aa_group: list) -> np.ndarray:
    cat = day["category"].map(CAT_RANK).fillna(1).to_numpy()
    aa = day["carrier"].isin(aa_group).to_numpy()
    ok_cat = cat[:, None] <= stands["cat_rank"].to_numpy()[None, :]
    st_aa_only = (stands["carriers"] == "aa").to_numpy()[None, :]
    ok_car = ~st_aa_only | aa[:, None]
    return ok_cat & ok_car


def _cost_vector(day: pd.DataFrame, stands: pd.DataFrame) -> np.ndarray:
    pax = day["pax"].fillna(140).to_numpy(dtype=float)
    dist = stands["dist"].to_numpy(dtype=float)
    c = pax[:, None] * dist[None, :]
    c = c + REMOTE_PENALTY * stands["remote"].to_numpy()[None, :]
    return c


def greedy_plan(day: pd.DataFrame, stands: pd.DataFrame, comp: np.ndarray, b: float) -> np.ndarray:
    """Premier ajustement par coût : les catégories les plus contraintes d'abord (WB, puis NB, puis RJ), chaque
    catégorie par arrivée programmée ; stand compatible libre (marge b) de coût minimal."""
    a = day["a_sched"].to_numpy(dtype=float); d = day["d_sched"].to_numpy(dtype=float)
    cost = _cost_vector(day, stands)
    assign = np.full(len(day), -1)
    cat = day["category"].map(CAT_RANK).fillna(1).to_numpy()
    busy = [[] for _ in range(len(stands))]
    for i in np.lexsort((a, -cat)):
        ok = comp[i] & np.array([all(d[i] + b <= s or a[i] >= e + b for s, e in busy[k]) for k in range(len(stands))])
        if ok.any():
            k = np.where(ok)[0][np.argmin(cost[i, ok])]
            assign[i] = k; busy[k].append((a[i], d[i]))
    return assign


def cpsat_plan(day: pd.DataFrame, stands: pd.DataFrame, comp: np.ndarray, b: float, time_limit: float,
               hint: np.ndarray | None = None, seed: int = 0) -> tuple[np.ndarray, str]:
    a = day["a_sched"].to_numpy(dtype=float); d = day["d_sched"].to_numpy(dtype=float) + b
    n, K = comp.shape
    cost = _cost_vector(day, stands)
    m = cp_model.CpModel()
    x = {(i, k): m.NewBoolVar(f"x{i}_{k}") for i in range(n) for k in range(K) if comp[i, k]}
    y = [m.NewBoolVar(f"y{i}") for i in range(n)]
    for i in range(n):
        m.AddExactlyOne([x[i, k] for k in range(K) if (i, k) in x] + [y[i]])
    # cliques d'intervalles (rotations actives à chaque arrivée)
    order = np.argsort(a, kind="stable")
    seen = set()
    for t in a[order]:
        act = tuple(np.where((a <= t) & (d > t))[0])
        if len(act) < 2 or act in seen:
            continue
        seen.add(act)
        for k in range(K):
            v = [x[i, k] for i in act if (i, k) in x]
            if len(v) > 1:
                m.AddAtMostOne(v)
    m.Minimize(sum(int(cost[i, k]) * v for (i, k), v in x.items()) + UNASSIGNED_PENALTY * sum(y))
    if hint is not None:
        for (i, k), v in x.items():
            m.AddHint(v, int(hint[i] == k))
        for i in range(n):
            m.AddHint(y[i], int(hint[i] < 0))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = 1
    s.parameters.random_seed = seed
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return hint if hint is not None else np.full(n, -1), "FALLBACK"
    out = np.full(n, -1)
    for (i, k), v in x.items():
        if s.Value(v):
            out[i] = k
    return out, s.StatusName(st)


def plan_cost(day, stands, assign) -> float:
    cost = _cost_vector(day, stands)
    return float(sum(cost[i, k] if k >= 0 else UNASSIGNED_PENALTY for i, k in enumerate(assign)))


def make_plan(day: pd.DataFrame, stands: pd.DataFrame, cfg: dict, time_limit: float | None = None) -> dict:
    t0 = time.time()
    comp = compat_matrix(day, stands, cfg["layout"]["aa_group"])
    b = cfg["twin"]["b_plan"]
    g = greedy_plan(day, stands, comp, b)
    tl = cfg["twin"]["plan_time_limit_s"] if time_limit is None else time_limit
    if tl > 0:
        p, status = cpsat_plan(day, stands, comp, b, tl, hint=g)
        if plan_cost(day, stands, p) > plan_cost(day, stands, g):
            p, status = g, "GREEDY"
    else:
        p, status = g, "GREEDY"
    return {"assign": p.tolist(), "rot_id": day["rot_id"].astype(int).tolist(), "status": status,
            "runtime": time.time() - t0, "n_unassigned": int((p < 0).sum()),
            "n_remote": int(sum(stands["remote"].iloc[k] for k in p if k >= 0))}


def plan_path(cfg: dict, date) -> str:
    return os.path.join(cfg["paths"]["plans"], f"{pd.Timestamp(date).date()}.json")


def load_plan(cfg: dict, date, day: pd.DataFrame) -> np.ndarray:
    with open(plan_path(cfg, date), encoding="utf-8") as fh:
        p = json.load(fh)
    pos = dict(zip(p["rot_id"], p["assign"]))
    return np.array([pos[int(r)] for r in day["rot_id"]], dtype=int)
