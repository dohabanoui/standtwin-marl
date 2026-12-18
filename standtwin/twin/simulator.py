"""Jumeau numérique de l'aire de stationnement : simulateur à événements discrets d'une journée.

Événements : mises à jour d'ETA (h = 120, 90, 60, 30, 15 min avant l'arrivée réelle), arrivées, départs,
nouvelles vérifications pour les avions en attente. Les horaires réalisés viennent soit des données BTS
(mode « rejeu »), soit du générateur de scénarios (mode « scénario »).

Décisions : un agent par jetée (A..E). Une décision est demandée pour une rotation quand
  (i)  une mise à jour d'ETA prévoit un chevauchement sur son stand (elle arrive après l'occupant),
  (ii) elle arrive et son stand est occupé ou absent,
  (iii) elle attend au sol depuis `wait_recheck` minutes.
Actions : garder ; déplacer vers un stand libre de la jetée ; envoyer vers un stand éloigné ; transférer la
décision à une jetée voisine. Le simulateur est une coroutine : `decisions()` produit des requêtes
(`Request`) et reçoit l'indice de l'action choisie via `send()`.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ZONES = ["A", "B", "C", "D", "E"]
CAT_RANK = {"RJ": 0, "NB": 1, "WB": 2}
FUTURE, WAITING, ON_STAND, DEPARTED = 0, 1, 2, 3
EV_ETA, EV_ARR, EV_DEP, EV_WAIT, EV_TICK = 0, 1, 2, 3, 4
F_DIM, C_DIM, G_DIM = 19, 10, 25
T_KEEP, T_STAND, T_REMOTE, T_TRANSFER = 0, 1, 2, 3


@dataclass
class Request:
    t: float
    i: int                    # rotation concernée
    zone: str                 # agent (jetée) qui décide
    kind: str                 # "eta" | "arrival" | "wait"
    flight: np.ndarray        # caractéristiques de la rotation (F_DIM)
    cand: np.ndarray          # tokens candidats (N_TOK x C_DIM)
    mask: np.ndarray          # actions autorisées (N_TOK)
    targets: list             # pour chaque token : ("keep",) | ("stand", k) | ("transfer", zone)
    glob: np.ndarray          # état global (G_DIM), utilisé par le critique centralisé
    transferred: bool = False
    meta: dict = field(default_factory=dict)


class DaySim:
    def __init__(self, day: pd.DataFrame, a_real: np.ndarray, d_real: np.ndarray, stands: pd.DataFrame,
                 plan: np.ndarray, comp: np.ndarray, cfg: dict, seed: int = 0, eta_sigma0: float | None = None,
                 closed: np.ndarray | None = None, triggers: str = "proactive", central: bool = False):
        tw = cfg["twin"]
        self.cfg, self.cost_w = cfg, cfg["cost"]
        self.n = len(day)
        self.a_s = day["a_sched"].to_numpy(float); self.d_s = day["d_sched"].to_numpy(float)
        self.a_r = np.asarray(a_real, float); self.d_r = np.asarray(d_real, float)
        self.cat = day["category"].map(CAT_RANK).fillna(1).to_numpy(int)
        self.pax = day["pax"].fillna(140).to_numpy(float)
        self.is_aa = day["carrier"].isin(cfg["layout"]["aa_group"]).to_numpy()
        self.first = day["first_departure"].to_numpy(bool)
        self.mtt = day["category"].map(tw["mtt"]).fillna(47).to_numpy(float)
        self.st = stands
        self.K = len(stands)
        self.zone_of = stands["zone"].to_numpy()
        self.remote = stands["remote"].to_numpy(bool)
        self.dist = stands["dist"].to_numpy(float)
        self.comp = comp.copy()
        if closed is not None:            # stress : stands fermés (maintenance)
            self.comp[:, closed] = False
        self.zone_stands = {z: np.where(self.zone_of == z)[0] for z in ZONES + ["R"]}
        self.zone_stands["ALL"] = np.where(~self.remote)[0]
        self.central = central
        from standtwin.data.layout_osm import zone_neighbours
        self.neigh = zone_neighbours(stands)
        self.b_phys = tw["b_phys"]; self.horizons = tw["eta_horizons"]
        self.sigma0 = tw["eta_sigma0"] if eta_sigma0 is None else eta_sigma0
        self.alpha = tw["eta_alpha"]; self.recheck = tw["wait_recheck"]; self.late_thr = tw["late_threshold"]
        self.n_own = cfg["policy"]["n_own"]; self.n_rem = cfg["policy"]["n_remote"]
        self.n_tok = 3 + self.n_own + self.n_rem
        self.triggers = triggers
        self.rng = np.random.default_rng(seed)
        self.plan = np.asarray(plan, int).copy()
        # stands planifiés devenus indisponibles (fermeture) : rotation sans stand
        for i in range(self.n):
            if self.plan[i] >= 0 and not self.comp[i, self.plan[i]]:
                self.plan[i] = -1
        self.stand = np.full(self.n, -1)
        self.assigned = [set() for _ in range(self.K)]
        for i in range(self.n):
            self._set_stand(i, self.plan[i])
        self.home = np.array([self._home_zone(i) for i in range(self.n)])
        self.status = np.full(self.n, FUTURE)
        self.eta = self.a_s.copy()
        self.sig = np.full(self.n, self.sigma0 * 2.0)
        self.start = np.full(self.n, np.nan); self.dep = np.full(self.n, np.nan)
        self.n_reass = np.zeros(self.n, int); self.moved_remote = np.zeros(self.n, bool)
        self.occupant = np.full(self.K, -1)          # rotation physiquement au stand
        self.last_dep = np.full(self.K, -1e9)
        self.flag = np.zeros(self.n, bool)           # conflit prévu lors de la dernière vérification
        self.cost_discrete = 0.0
        self.cost_i = np.zeros(self.n)              # coûts discrets imputés à chaque rotation
        self.n_late = 0; self.n_decisions = 0
        self.t = float(min(self.a_s.min(), 0.0)) - 1
        # horizon : dernière arrivée réelle + 3 h (les départs de nuit des rotations ouvertes sont hors horizon)
        self.t_horizon = float(self.a_r.max() + 180)
        self.ev = []
        self._seq = 0
        for i in range(self.n):
            if self.first[i]:
                self._push(self.a_s[i], EV_ARR, i)
                continue
            for h in self.horizons:
                te = self.a_r[i] - h
                if self.triggers == "proactive" and te > self.t:
                    self._push(te, EV_ETA, i, h)
            self._push(self.a_r[i], EV_ARR, i)

    # ------------------------------------------------------------------ outils
    def _push(self, t, kind, i, extra=None):
        self._seq += 1
        heapq.heappush(self.ev, (float(t), kind, self._seq, i, extra))

    def _home_zone(self, i):
        k = self.plan[i]
        if k >= 0 and self.zone_of[k] in ZONES:
            return self.zone_of[k]
        if not self.is_aa[i]:
            return "A"
        return "E" if self.cat[i] == 0 else "C"

    def _sigma(self, h):
        return self.sigma0 * (max(h, 1.0) / 60.0) ** self.alpha

    def _dhat(self, j):
        """Départ prévu de j."""
        if self.status[j] == ON_STAND:
            return max(self.d_s[j], self.start[j] + self.mtt[j], self.t + 1)
        base = self.eta[j] if self.status[j] == FUTURE else self.t
        return max(self.d_s[j], base + self.mtt[j])

    def _sstart(self, j):
        if self.status[j] == ON_STAND:
            return self.start[j]
        if self.status[j] == WAITING:
            return self.t
        return self.eta[j]

    def _occupants(self, k, exclude=-1):
        """Rotations non parties affectées au stand k (sauf exclude)."""
        return [j for j in self.assigned[k] if j != exclude]

    def _set_stand(self, i, k):
        old = self.stand[i]
        if old >= 0:
            self.assigned[old].discard(i)
        self.stand[i] = k
        if k >= 0:
            self.assigned[k].add(i)

    def _overlap_on(self, i, k, s_i=None, e_i=None):
        """Minutes de chevauchement prévues si i est (ou reste) sur k (dégagement b_phys inclus), et rotations
        en conflit : ov = min(e_i, e_j) + b_phys - max(s_i, s_j)."""
        s_i = self._sstart(i) if s_i is None else s_i
        e_i = self._dhat(i) if e_i is None else e_i
        tot, conf = 0.0, []
        for j in self._occupants(k, i):
            s_j, e_j = self._sstart(j), self._dhat(j)
            ov = min(e_i, e_j) + self.b_phys - max(s_i, s_j)
            if ov > 0:
                tot += ov; conf.append(j)
        return tot, conf

    def _gaps(self, i, k):
        s_i, e_i = self._sstart(i), self._dhat(i)
        before, after, nfut = 240.0, 240.0, 0
        for j in self._occupants(k, i):
            s_j, e_j = self._sstart(j), self._dhat(j)
            if e_j <= s_i:
                before = min(before, s_i - e_j)
            if s_j >= e_i:
                after = min(after, s_j - e_i)
            if self.status[j] == FUTURE:
                nfut += 1
        return before, after, nfut

    # ------------------------------------------------------------------ coûts
    def wait_minutes(self, upto=None):
        t = self.t if upto is None else upto
        w = np.where(~np.isnan(self.start), self.start - self.a_r, np.nan)
        waiting = self.status == WAITING
        w = np.where(waiting, t - self.a_r, w)
        w = np.where(np.isnan(w) | self.first, 0, w)
        return np.clip(w, 0, None)

    def total_cost(self):
        return self.cost_w["wait_min"] * self.wait_minutes().sum() + self.cost_discrete

    def flight_cost(self, i):
        """Coût imputé à la rotation i jusqu'à maintenant (attente + coûts discrets) ; la somme sur toutes les
        rotations est exactement le coût d'équipe."""
        w = 0.0
        if self.first[i]:
            w = 0.0
        elif self.status[i] == WAITING:
            w = max(self.t - self.a_r[i], 0.0)
        elif not np.isnan(self.start[i]):
            w = max(self.start[i] - self.a_r[i], 0.0)
        return self.cost_w["wait_min"] * w + self.cost_i[i]

    # ------------------------------------------------------------------ observation
    def _flight_vec(self, i, zone):
        f = np.zeros(F_DIM, np.float32)
        f[self.cat[i]] = 1
        f[3] = self.pax[i] / 250
        arrived = self.status[i] != FUTURE
        f[4] = 0 if arrived else np.clip((self.eta[i] - self.t) / 120, 0, 2)
        f[5] = 0 if arrived else self.sig[i] / 20
        f[6] = (self.eta[i] - self.a_s[i]) / 60
        k = self.stand[i]
        f[7] = (self._overlap_on(i, k)[0] / 60) if k >= 0 else 2.0
        f[8] = float(arrived)
        f[9] = (self.t - self.a_r[i]) / 60 if self.status[i] == WAITING else 0
        f[10] = self.t / 1440
        f[11] = self.n_reass[i] / 3
        f[12] = float(k >= 0 and self.remote[k])
        f[13] = float(self.is_aa[i])
        if zone in ZONES:
            f[14 + ZONES.index(zone)] = 1
        return f

    def _glob(self, zone):
        g = np.zeros(G_DIM, np.float32)
        on = self.status == ON_STAND; fut = self.status == FUTURE; wt = self.status == WAITING
        soon = fut & (self.eta < self.t + 120)
        for zi, z in enumerate(ZONES + ["R"]):
            ks = self.zone_stands[z]
            inz = np.isin(self.stand, ks)
            g[3 * zi] = (self.occupant[ks] >= 0).mean() if len(ks) else 0
            g[3 * zi + 1] = (inz & soon & self.flag).sum() / 10
            g[3 * zi + 2] = (inz & wt).sum() / 5
        g[18] = self.t / 1440
        g[19] = self.total_cost() / 2000
        if zone in ZONES:
            g[20 + ZONES.index(zone)] = 1
        return g

    def _candidates(self, i, zone, allow_transfer):
        """Tokens : [garder, transfert voisin 1, transfert voisin 2, stands libres de la jetée, éloignés]."""
        C = np.zeros((self.n_tok, C_DIM), np.float32); mask = np.zeros(self.n_tok, bool); targets = [None] * self.n_tok
        k0 = self.stand[i]
        ov0 = self._overlap_on(i, k0)[0] if k0 >= 0 else 120.0
        C[0, 0 + 2] = 1; C[0, 4] = min(ov0, 240) / 60; C[0, 9] = 1
        mask[0] = True; targets[0] = ("keep",)
        # stands libres (sans chevauchement prévu)
        def free_list(ks):
            out = []
            for k in ks:
                if k == k0 or not self.comp[i, k]:
                    continue
                if self.status[i] != FUTURE and self.occupant[k] >= 0:
                    continue
                ov, _ = self._overlap_on(i, k)
                if ov > 0:
                    continue
                b, a, nf = self._gaps(i, k)
                out.append((b, a, nf, k))
            out.sort(key=lambda x: (x[0], self.dist[x[3]]))   # meilleur ajustement
            return out
        own = free_list(self.zone_stands[zone])[: self.n_own]
        rem = free_list(self.zone_stands["R"])[: self.n_rem]
        for slot, (b, a, nf, k) in enumerate(own):
            p = 3 + slot
            C[p, 0] = 1; C[p, 5] = b / 120; C[p, 6] = a / 120; C[p, 7] = self.dist[k] / 1000; C[p, 8] = nf / 5
            mask[p] = True; targets[p] = ("stand", k)
        for slot, (b, a, nf, k) in enumerate(rem):
            p = 3 + self.n_own + slot
            C[p, 1] = 1; C[p, 5] = b / 120; C[p, 6] = a / 120; C[p, 7] = self.dist[k] / 1000; C[p, 8] = nf / 5
            mask[p] = True; targets[p] = ("stand", k)
        if allow_transfer:
            for slot, z2 in enumerate(self.neigh[zone][:2]):
                p = 1 + slot
                n_free = len(free_list(self.zone_stands[z2])) if self.comp[i, self.zone_stands[z2]].any() else 0
                C[p, 3] = 1; C[p, 9] = min(n_free, 10) / 10
                mask[p] = n_free > 0; targets[p] = ("transfer", z2)
        # une rotation sans stand (stand prévu fermé ou absent) ne peut pas « garder » s'il existe une alternative
        if k0 < 0 and mask[1:].any():
            mask[0] = False
        return C, mask, targets

    def _request(self, i, zone, kind, transferred=False):
        if self.central:
            zone, transferred = "ALL", True
        C, mask, targets = self._candidates(i, zone, allow_transfer=not transferred)
        return Request(self.t, i, zone, kind, self._flight_vec(i, zone), C, mask, targets, self._glob(zone),
                       transferred)

    # ------------------------------------------------------------------ dynamique
    def _check_conflict(self, i):
        """Vrai si i (non arrivée) arriverait sur un stand occupé (absent ou chevauchement prévu)."""
        k = self.stand[i]
        if k < 0:
            return True, []
        ov, conf = self._overlap_on(i, k)
        return ov > 0, conf

    def _apply(self, i, target):
        if target[0] != "stand":
            return
        k = target[1]
        if k == self.stand[i]:
            return
        self._set_stand(i, k)
        self.n_reass[i] += 1
        c = self.cost_w["reassign"]
        late = self.status[i] != FUTURE or (self.eta[i] - self.t) < self.late_thr
        if late:
            c += self.cost_w["late_reassign"]; self.n_late += 1
        if self.remote[k] and not (self.plan[i] >= 0 and self.remote[self.plan[i]]) and not self.moved_remote[i]:
            c += self.cost_w["remote"]; self.moved_remote[i] = True
        self.cost_discrete += c
        self.cost_i[i] += c
        if self.status[i] == WAITING:
            self._try_board(i)

    def _try_board(self, i):
        k = self.stand[i]
        if k < 0 or self.occupant[k] >= 0:
            return False
        # priorité FIFO : un autre avion en attente sur k arrivé plus tôt passe d'abord
        others = np.where((self.stand == k) & (self.status == WAITING))[0]
        if len(others) and others[np.argmin(self.a_r[others])] != i:
            return False
        s = max(self.t, self.last_dep[k] + self.b_phys)
        if s > self.t + 1e-9:
            self._push(s, EV_WAIT, i, "board")
            return False
        self.status[i] = ON_STAND; self.start[i] = self.t; self.occupant[k] = i
        self.dep[i] = max(self.d_r[i], self.start[i] + self.mtt[i])
        self._push(self.dep[i], EV_DEP, i)
        return True

    def decisions(self):
        """Coroutine : yield Request -> reçoit l'indice d'action."""
        def decide(i, zone, kind):
            req = self._request(i, zone, kind)
            a = yield req
            self.n_decisions += 1
            tgt = req.targets[a]
            if tgt[0] == "transfer":
                req2 = self._request(i, tgt[1], kind, transferred=True)
                a2 = yield req2
                self.n_decisions += 1
                tgt = req2.targets[a2]
            self._apply(i, tgt)

        while self.ev:
            t, kind, _, i, extra = heapq.heappop(self.ev)
            if t > self.t_horizon:
                break
            self.t = max(self.t, t)
            if kind == EV_TICK:
                yield ("tick", t)
                continue
            if self.status[i] == DEPARTED:
                continue
            if kind == EV_ETA:
                if self.status[i] != FUTURE:
                    continue
                h = extra
                sg = self._sigma(h)
                self.eta[i] = self.a_r[i] + self.rng.normal(0, sg)
                self.sig[i] = sg
                bad, conf = self._check_conflict(i)
                self.flag[i] = bad
                victims = []
                if bad:
                    # dans chaque paire en conflit, c'est la rotation qui arrive après l'autre qui doit bouger
                    if self.stand[i] < 0 or any(self.status[j] != FUTURE or self.eta[j] <= self.eta[i] for j in conf):
                        victims.append(i)
                    victims += [j for j in conf if self.status[j] == FUTURE and self.eta[j] > self.eta[i]]
                for v in dict.fromkeys(victims):
                    if self.status[v] != FUTURE:
                        continue
                    zone = self.zone_of[self.stand[v]] if self.stand[v] >= 0 and self.zone_of[self.stand[v]] in ZONES else self.home[v]
                    yield from decide(v, zone, "eta")
            elif kind == EV_ARR:
                if self.status[i] != FUTURE:
                    continue
                self.eta[i] = self.a_r[i]; self.sig[i] = 0
                self.status[i] = WAITING
                if not self._try_board(i):
                    if self.first[i]:
                        # avion présent en début de journée sans stand libre : il attend (rare)
                        pass
                    zone = self.zone_of[self.stand[i]] if self.stand[i] >= 0 and self.zone_of[self.stand[i]] in ZONES else self.home[i]
                    if self.status[i] == WAITING and (self.stand[i] < 0 or self.occupant[self.stand[i]] >= 0):
                        yield from decide(i, zone, "arrival")
                        if self.status[i] == WAITING:
                            self._push(self.t + self.recheck, EV_WAIT, i, "recheck")
            elif kind == EV_WAIT:
                if self.status[i] != WAITING:
                    continue
                if self._try_board(i):
                    continue
                if extra == "recheck":
                    zone = self.zone_of[self.stand[i]] if self.stand[i] >= 0 and self.zone_of[self.stand[i]] in ZONES else self.home[i]
                    yield from decide(i, zone, "wait")
                    if self.status[i] == WAITING:
                        self._push(self.t + self.recheck, EV_WAIT, i, "recheck")
            elif kind == EV_DEP:
                if self.status[i] != ON_STAND:
                    continue
                k = self.stand[i]
                self.status[i] = DEPARTED
                self.assigned[k].discard(i)
                self.occupant[k] = -1; self.last_dep[k] = self.t
                nxt = np.where((self.stand == k) & (self.status == WAITING))[0]
                if len(nxt):
                    j = nxt[np.argmin(self.a_r[nxt])]
                    self._push(self.t + self.b_phys, EV_WAIT, j, "board")
        # fin : avions encore en attente -> attente comptée jusqu'à la fin de l'horizon
        self.t = max(self.t, min(self.t_horizon, self.a_r.max() + 60))
        self.t_end = self.t

    def add_ticks(self, period):
        t0 = self.t + 1
        t = np.ceil(t0 / period) * period
        while t < 1440 + 300:
            self._push(t, EV_TICK, -1)
            t += period

    # ------------------------------------------------------------------ indicateurs
    def kpis(self) -> dict:
        w = self.wait_minutes(upto=getattr(self, "t_end", self.t))
        ww = w[w > 0.5]
        return {
            "n_rotations": int(self.n),
            "n_wait": int((w > 0.5).sum()),
            "wait_min": float(w.sum()),
            "wait_mean": float(ww.mean()) if len(ww) else 0.0,
            "wait_p90": float(np.percentile(ww, 90)) if len(ww) else 0.0,
            "wait_max": float(ww.max()) if len(ww) else 0.0,
            "n_wait15": int((w > 15).sum()),
            "n_wait30": int((w > 30).sum()),
            "n_reassign": int(self.n_reass.sum()),
            "n_late_reassign": int(self.n_late),
            "n_moved_remote": int(self.moved_remote.sum()),
            "n_on_remote": int(sum(self.remote[k] for k in self.stand if k >= 0)),
            "n_unassigned_end": int((self.stand < 0).sum()),
            "cost": float(self.cost_w["wait_min"] * w.sum() + self.cost_discrete),
            "n_decisions": int(self.n_decisions),
        }
