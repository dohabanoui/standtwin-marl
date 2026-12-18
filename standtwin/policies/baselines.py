"""Méthodes de référence.

B0 static      : aucune réaffectation (l'avion attend que son stand se libère).
B1 greedy      : à chaque conflit prévu, meilleur stand libre de la jetée, sinon jetée voisine, sinon éloigné.
B1r reactive   : même règle, mais seulement quand l'avion arrive et trouve son stand occupé.
B1t threshold  : glouton proactif qui n'agit que si le conflit prévu dépasse l'incertitude de l'ETA
                 (chevauchement > σ(h)) ou si l'arrivée est dans moins de 30 min.
B2 rolling     : ré-optimisation CP-SAT toutes les 15 min des rotations dont l'ETA est dans les 120 min
                 (+ avions en attente), avec les mêmes coûts que la récompense ; glouton pour les arrivées.
"""
from __future__ import annotations

import time

import numpy as np
from ortools.sat.python import cp_model

from standtwin.twin.simulator import FUTURE, WAITING, ON_STAND, DEPARTED, ZONES


def _first_valid(req, lo, hi):
    for p in range(lo, hi):
        if req.mask[p]:
            return p
    return None


def greedy_action(req, n_own, n_rem):
    p = _first_valid(req, 3, 3 + n_own)
    if p is not None:
        return p
    if not req.transferred:
        p = _first_valid(req, 1, 3)
        if p is not None:
            return p
    p = _first_valid(req, 3 + n_own, 3 + n_own + n_rem)
    return p if p is not None else 0


class Static:
    name = "B0-static"
    triggers = "reactive"

    def act(self, req, sim):
        return 0


class Greedy:
    name = "B1-greedy"
    triggers = "proactive"

    def act(self, req, sim):
        return greedy_action(req, sim.n_own, sim.n_rem)


class GreedyReactive(Greedy):
    name = "B1r-reactive"
    triggers = "reactive"


class GreedyThreshold:
    name = "B1t-threshold"
    triggers = "proactive"

    def act(self, req, sim):
        if req.kind == "eta":
            overlap = req.flight[7] * 60
            sigma = req.flight[5] * 20
            mins = req.flight[4] * 120
            if overlap <= sigma and mins > 30:
                return 0
        return greedy_action(req, sim.n_own, sim.n_rem)


class RollingCPSAT:
    """Ré-optimisation périodique en horizon glissant (référence de recherche opérationnelle)."""
    name = "B2-rolling-cpsat"
    triggers = "proactive"

    def __init__(self, period=15, window=120, time_limit=2.0, workers=1):
        self.period, self.window, self.time_limit, self.workers = period, window, time_limit, workers
        self.solve_times = []
        self.status_counts = {}

    def act(self, req, sim):
        if req.kind == "eta":
            return 0          # les conflits prévus sont traités par la ré-optimisation périodique
        return greedy_action(req, sim.n_own, sim.n_rem)

    def on_tick(self, sim):
        t0 = time.time()
        t = sim.t
        W = [i for i in range(sim.n) if sim.status[i] == FUTURE and sim.eta[i] <= t + self.window and not sim.first[i]]
        if not W:
            return
        cw = sim.cost_w
        Wset = set(W)
        s = {i: sim._sstart(i) for i in W}; e = {i: sim._dhat(i) for i in W}
        m = cp_model.CpModel()
        stay, mv, obj = {}, {}, []
        # Options de chaque rotation de la fenêtre : rester sur son stand (coût = attente prévue), ou aller sur un
        # stand libre (aucun chevauchement prévu avec les occupants actuels) de sa jetée, des deux jetées voisines
        # ou des stands éloignés (même périmètre que les agents).
        for i in W:
            k0 = sim.stand[i]
            z = sim.zone_of[k0] if k0 >= 0 and sim.zone_of[k0] in ZONES else sim.home[i]
            zs = list({z, "R", *sim.neigh[z][:2]})
            cand = np.where(sim.comp[i] & np.isin(sim.zone_of, zs))[0]
            stay[i] = m.NewBoolVar(f"s{i}")
            c_stay = 0.0
            if k0 < 0:
                c_stay = 120.0
            else:
                for j in sim._occupants(k0, i):
                    if j in Wset:
                        continue           # les conflits entre rotations de la fenêtre sont traités par paires
                    ov = min(e[i], sim._dhat(j)) + sim.b_phys - max(s[i], sim._sstart(j))
                    if ov > 0:
                        c_stay += cw["wait_min"] * ov
            if c_stay:
                obj.append(int(round(c_stay * 10)) * stay[i])
            opts = [stay[i]]
            late = sim.eta[i] - t < sim.late_thr
            for k in cand:
                if k == k0 or sim._overlap_on(i, k)[0] > 0:
                    continue
                v = m.NewBoolVar(f"x{i}_{k}")
                mv[i, k] = v; opts.append(v)
                c = cw["reassign"] + (cw["late_reassign"] if late else 0)
                if sim.remote[k] and not (sim.plan[i] >= 0 and sim.remote[sim.plan[i]]) and not sim.moved_remote[i]:
                    c += cw["remote"]
                obj.append(int(round(c * 10)) * v)
            m.AddExactlyOne(opts)
            m.AddHint(stay[i], 1)
        # deux rotations de la fenêtre qui restent sur le même stand et se chevauchent : coût d'attente
        Wl = sorted(W, key=lambda i: s[i])
        for a_, i in enumerate(Wl):
            for j in Wl[a_ + 1:]:
                if s[j] >= e[i] + sim.b_phys:
                    break
                if sim.stand[i] >= 0 and sim.stand[i] == sim.stand[j]:
                    ov = min(e[i], e[j]) + sim.b_phys - max(s[i], s[j])
                    if ov > 0:
                        zij = m.NewBoolVar("")
                        m.AddBoolOr([stay[i].Not(), stay[j].Not(), zij])
                        obj.append(int(round(cw["wait_min"] * ov * 10)) * zij)
        # deux rotations déplacées vers le même stand libre : pas de chevauchement (cliques d'intervalles)
        by_k = {}
        for (i, k), v in mv.items():
            by_k.setdefault(k, []).append(i)
        for k, rows in by_k.items():
            if len(rows) < 2:
                continue
            rows.sort(key=lambda i: s[i])
            for a_, i in enumerate(rows):
                clique = [mv[i, k]] + [mv[j, k] for j in rows[a_ + 1:] if s[j] < e[i] + sim.b_phys]
                if len(clique) > 1:
                    m.AddAtMostOne(clique)
        m.Minimize(sum(obj) if obj else 0)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit
        solver.parameters.num_workers = self.workers
        st = solver.Solve(m)
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            for (i, k), v in mv.items():
                if solver.Value(v):
                    sim._apply(i, ("stand", int(k)))
                    sim.n_decisions += 1
        self.solve_times.append(time.time() - t0)
        self.status_counts[solver.StatusName(st)] = self.status_counts.get(solver.StatusName(st), 0) + 1


def run_policy(sim, policy):
    """Exécute une journée avec une politique « act(req, sim) » ; renvoie les indicateurs."""
    if hasattr(policy, "on_tick"):
        sim.add_ticks(policy.period)
    gen = sim.decisions()
    times = []
    try:
        msg = next(gen)
        while True:
            if isinstance(msg, tuple) and msg[0] == "tick":
                policy.on_tick(sim)
                msg = gen.send(None)
                continue
            t0 = time.perf_counter()
            a = policy.act(msg, sim)
            times.append(time.perf_counter() - t0)
            msg = gen.send(a)
    except StopIteration:
        pass
    k = sim.kpis()
    k["decision_ms_median"] = float(np.median(times) * 1000) if times else 0.0
    k["decision_ms_p95"] = float(np.percentile(times, 95) * 1000) if times else 0.0
    if hasattr(policy, "solve_times") and policy.solve_times:
        k["decision_ms_median"] = float(np.median(policy.solve_times) * 1000)
        k["decision_ms_p95"] = float(np.percentile(policy.solve_times, 95) * 1000)
    return k
