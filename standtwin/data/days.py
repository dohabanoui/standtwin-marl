"""Journées programmées, horaires réels BTS et sources de scénarios (générateur DASA'26 et variantes)."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from delaygen import baselines, fit


SOURCES = ("real", "proposed", "noprop", "independent")


@functools.lru_cache(maxsize=2)
def load_rotations(path: str) -> pd.DataFrame:
    rot = pd.read_parquet(path)
    rot["category"] = rot["category"].astype(str)
    rot["carrier"] = rot["carrier"].astype(str)
    return rot


@functools.lru_cache(maxsize=2)
def load_params(params_path: str, rotations_path: str, train_start: str, train_end: str) -> dict:
    """Paramètres du générateur estimés sur 2023 ; ajoute la marginale de D utilisée par la variante
    « indépendante » (comme dans DASA'26)."""
    rot = load_rotations(rotations_path)
    params = fit.load_params(params_path)
    m = (rot.date >= pd.Timestamp(train_start)) & (rot.date <= pd.Timestamp(train_end))
    return baselines.add_marginal_D(params, rot[m], 200)


def days_in(rot: pd.DataFrame, period: dict, every: int = 1) -> list:
    m = (rot.date >= pd.Timestamp(period["start"])) & (rot.date <= pd.Timestamp(period["end"]))
    return sorted(rot.loc[m, "date"].unique())[::every]


def day_schedule(rot: pd.DataFrame, date) -> pd.DataFrame:
    d = rot[rot.date == pd.Timestamp(date)].sort_values("a_sched").reset_index(drop=True)
    return d


def real_times(day: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Horaires réalisés BTS ; rotations ouvertes : départ fictif programmé ; premiers départs : arrivée fictive."""
    a = day["a_real"].to_numpy(dtype=float)
    d = day["d_real"].to_numpy(dtype=float)
    a = np.where(np.isnan(a), day["a_sched"].to_numpy(dtype=float), a)
    d = np.where(np.isnan(d), day["d_sched"].to_numpy(dtype=float), d)
    d = np.maximum(d, a)
    return a, d


def scenario_times(day: pd.DataFrame, params: dict, source: str, seed: int,
                   correlation_scale: float = 1.0, forced_regime: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Horaires réalisés pour une journée : `real` (BTS) ou un tirage du générateur.

    proposed    : générateur complet (régime, marginales, copule, propagation, retard sol)
    noprop      : sans propagation arrivée -> départ (ablation DASA'26)
    independent : retards d'arrivée et de départ tirés indépendamment (baseline Monte-Carlo de DASA'26)
    """
    if source == "real":
        return real_times(day)
    name = {"proposed": "proposed", "noprop": "proposed_noprop", "independent": "independent"}[source]
    kw = {"forced_regime": forced_regime}
    if source != "independent":
        kw["correlation_scale"] = correlation_scale
    out = baselines.run(name, day, params, 1, int(seed), **kw)
    a, d = out["a_real"][0], out["d_real"][0]
    first = day["first_departure"].to_numpy(dtype=bool)
    a = np.where(first, day["a_sched"].to_numpy(dtype=float), a)
    d = np.maximum(d, a)
    return a, d
