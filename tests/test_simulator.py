"""Tests d'invariants du jumeau numérique (python -m pytest tests -q)."""
import numpy as np

from standtwin.eval.episode import make_sim
from standtwin.policies import baselines as B
from standtwin.twin.simulator import DEPARTED, ON_STAND


def _run(policy, date="2024-03-05", source="real"):
    sim = make_sim(date, source, 1, 2, triggers=policy.triggers)
    # trace des occupations : on enregistre (stand, début, fin) à chaque départ
    k = B.run_policy(sim, policy)
    return sim, k


def _intervals(sim):
    out = {}
    for i in range(sim.n):
        if np.isnan(sim.start[i]):
            continue
        end = sim.dep[i] if sim.status[i] == DEPARTED else np.inf
        out.setdefault(sim.stand[i], []).append((sim.start[i], end))
    return out


def test_no_double_occupancy():
    for pol in (B.Static(), B.Greedy(), B.GreedyThreshold()):
        sim, _ = _run(pol)
        for k, iv in _intervals(sim).items():
            iv.sort()
            for (s1, e1), (s2, e2) in zip(iv, iv[1:]):
                assert s2 >= e1 - 1e-6, (pol.name, k, (s1, e1), (s2, e2))


def test_static_never_reassigns_and_waits_nonnegative():
    sim, k = _run(B.Static())
    assert k["n_reassign"] == 0
    assert (sim.wait_minutes() >= 0).all()


def test_scenario_mode_runs():
    sim, k = _run(B.Greedy(), source="proposed")
    assert k["n_rotations"] == sim.n and k["cost"] >= 0


def test_compatibility_respected():
    sim, _ = _run(B.Greedy())
    for i in range(sim.n):
        if sim.stand[i] >= 0:
            assert sim.comp[i, sim.stand[i]]
