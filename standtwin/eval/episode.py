"""Construction d'une journée simulée (programme, horaires réalisés, plan, compatibilités)."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from standtwin.config import load_config
from standtwin.data import days as D
from standtwin.twin import plan as P
from standtwin.twin.simulator import DaySim


@functools.lru_cache(maxsize=1)
def context(cfg_path: str | None = None):
    cfg = load_config(cfg_path)
    p = cfg["paths"]
    rot = D.load_rotations(p["rotations"])
    params = D.load_params(p["params"], p["rotations"], cfg["split"]["train"]["start"], cfg["split"]["train"]["end"])
    stands = pd.read_csv(p["layout"])
    return cfg, rot, params, stands


_PLAN_CACHE: dict = {}


def day_inputs(date):
    cfg, rot, params, stands = context()
    key = str(pd.Timestamp(date).date())
    if key not in _PLAN_CACHE:
        day = D.day_schedule(rot, date)
        comp = P.compat_matrix(day, stands, cfg["layout"]["aa_group"])
        plan = P.greedy_plan(day, stands, comp, cfg["twin"]["b_plan"])
        if len(_PLAN_CACHE) > 400:
            _PLAN_CACHE.clear()
        _PLAN_CACHE[key] = (day, comp, plan)
    return _PLAN_CACHE[key]


def make_sim(date, source: str, scen_seed: int, eta_seed: int, triggers="proactive", eta_sigma0=None,
             closed_frac: float = 0.0, closure_seed: int = 0, correlation_scale: float = 1.0,
             forced_regime=None, central: bool = False) -> DaySim:
    cfg, rot, params, stands = context()
    day, comp, plan = day_inputs(date)
    a, d = D.scenario_times(day, params, source, scen_seed, correlation_scale=correlation_scale,
                            forced_regime=forced_regime)
    closed = None
    if closed_frac > 0:
        rng = np.random.default_rng(closure_seed)
        contact = np.where(~stands["remote"].to_numpy())[0]
        closed = rng.choice(contact, int(round(closed_frac * len(contact))), replace=False)
    return DaySim(day, a, d, stands, plan, comp, cfg, seed=eta_seed, eta_sigma0=eta_sigma0, closed=closed,
                  triggers=triggers, central=central)
