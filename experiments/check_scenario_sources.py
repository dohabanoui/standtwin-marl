"""Check that the scenario sources `proposed` and `noprop` are equivalent in the digital twin (about 1 min).

The twin (standtwin/twin/simulator.py) never lets an aircraft leave before its arrival at the stand plus the minimum
turnaround time. The propagation rule of the generator applies the same bound with the same turnaround times, so that
switching it off changes the drawn departure times but not the simulated day.

  python -m experiments.check_scenario_sources
"""
from __future__ import annotations

from multiprocessing import get_context

import numpy as np


def _play(date, source):
    from standtwin.eval.episode import make_sim
    sim = make_sim(date, source, scen_seed=11, eta_seed=12)
    gen = sim.decisions()
    try:
        req = next(gen)
        while True:                       # simple rule: first free stand, otherwise keep
            stands = [a for a in np.where(req.mask)[0] if req.targets[a][0] == "stand"]
            req = gen.send(int(stands[0]) if stands else 0)
    except StopIteration:
        pass
    return sim


def _job(date):
    full, noprop, indep = (_play(date, s) for s in ("proposed", "noprop", "independent"))
    return (int((np.abs(full.d_r - noprop.d_r) > 1e-6).sum()), float(np.nanmax(np.abs(full.dep - noprop.dep))),
            abs(full.kpis()["cost"] - noprop.kpis()["cost"]), abs(full.kpis()["cost"] - indep.kpis()["cost"]))


def main():
    from standtwin.data import days as D
    from standtwin.eval.episode import context
    cfg, rot, params, _ = context()
    print("minimum turnaround times: generator", params["mtt"], "| twin", cfg["twin"]["mtt"])
    dates = [str(d)[:10] for p in ("train", "test") for d in D.days_in(rot, cfg["split"][p])[::25]]
    with get_context("spawn").Pool(min(6, cfg["ppo"]["workers"])) as pool:
        r = np.array(pool.map(_job, dates))
    print(f"{len(dates)} days")
    print(f"departure times drawn differently, full generator / without propagation: {r[:, 0].mean():.0f} per day")
    print(f"largest difference in simulated departure: {r[:, 1].max():.1e} min; in daily cost: {r[:, 2].max():.1e}")
    print(f"for comparison, mean cost difference full generator / independent delays: {r[:, 3].mean():.0f}")


if __name__ == "__main__":
    main()
