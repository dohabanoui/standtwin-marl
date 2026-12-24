"""Entraînement PPO multi-agents (MAPPO / IPPO / PPO agent unique) dans le jumeau numérique.

Les agents (jetées) décident de façon asynchrone ; chaque décision est un pas de la trajectoire commune et reçoit
la récompense d'équipe r_n = -(C(t_{n+1}) - C(t_n)) × reward_scale, où C est le coût opérationnel cumulé
(minutes d'attente + réaffectations + réaffectations tardives + stands éloignés). Paramètres partagés entre
agents (one-hot de la jetée dans l'observation). Collecte parallèle des épisodes (processus), mise à jour PPO
centrale, sélection du meilleur point de contrôle sur les journées réelles de validation (nov.-déc. 2023).
"""
from __future__ import annotations

import json
import os
import time
from multiprocessing import get_context

import numpy as np
import torch

from standtwin.marl.model import Policy

VARIANTS = {
    "mappo": dict(critic="central", central=False),
    "ippo": dict(critic="local", central=False),
    "ppo_central": dict(critic="central", central=True),
    "mappotm": dict(critic="central", central=False, reward="team"),   # ablation : récompense d'équipe brute
    "mappodr": dict(critic="central", central=False, closure_dr=True), # + randomisation des fermetures de stands
}


# ----------------------------------------------------------------------------------------- collecte (workers)
def _episode(policy, job, greedy=False):
    from standtwin.eval.episode import make_sim
    sim = make_sim(job["date"], job["source"], job["scen_seed"], job["eta_seed"],
                   eta_sigma0=job.get("eta_sigma0"), correlation_scale=job.get("correlation_scale", 1.0),
                   central=job.get("central", False), closed_frac=job.get("closed_frac", 0.0),
                   closure_seed=job.get("closure_seed", 0))
    buf = {k: [] for k in ("flight", "cand", "mask", "glob", "action", "logp", "value", "cost", "fid", "fcost")}
    if not greedy:
        # Actions are sampled in parallel workers: one seed per episode makes a training run reproducible whatever
        # worker handles the episode. (Added after the published policies were trained; see README.md.)
        torch.manual_seed((int(job["scen_seed"]) * 1_000_003 + int(job["eta_seed"])) % (2 ** 63))
    gen = sim.decisions()
    times = []
    try:
        msg = next(gen)
        while True:
            if isinstance(msg, tuple):
                msg = gen.send(None); continue
            t0 = time.perf_counter()
            with torch.no_grad():
                logits, v = policy(torch.from_numpy(msg.flight)[None], torch.from_numpy(msg.cand)[None],
                                   torch.from_numpy(msg.mask)[None], torch.from_numpy(msg.glob)[None])
                dist = torch.distributions.Categorical(logits=logits[0])
                a = int(torch.argmax(logits[0])) if greedy else int(dist.sample())
                lp = float(dist.log_prob(torch.tensor(a)))
            times.append(time.perf_counter() - t0)
            if not greedy:
                buf["flight"].append(msg.flight); buf["cand"].append(msg.cand); buf["mask"].append(msg.mask)
                buf["glob"].append(msg.glob); buf["action"].append(a); buf["logp"].append(lp)
                buf["value"].append(float(v[0])); buf["cost"].append(sim.total_cost())
                buf["fid"].append(msg.i); buf["fcost"].append(sim.flight_cost(msg.i))
            msg = gen.send(a)
    except StopIteration:
        pass
    k = sim.kpis()
    k["decision_ms_median"] = float(np.median(times) * 1000) if times else 0.0
    k["decision_ms_p95"] = float(np.percentile(times, 95) * 1000) if times else 0.0
    if greedy:
        return None, k
    costs = np.array(buf["cost"] + [k["cost"]])
    buf["reward_team"] = -(np.diff(costs))
    # récompense décomposée par rotation : coût imputé à la rotation entre cette décision et la suivante
    # (ou la fin de la journée) ; la somme sur toutes les rotations est le coût d'équipe
    final = {i: sim.flight_cost(i) for i in set(buf["fid"])}
    nxt = np.full(len(buf["fid"]), -1)
    last = {}
    for n in range(len(buf["fid"]) - 1, -1, -1):
        i = buf["fid"][n]
        nxt[n] = last.get(i, -1)
        last[i] = n
    fc = np.asarray(buf["fcost"])
    buf["reward_flight"] = np.array([-((fc[m] if m >= 0 else final[buf["fid"][n]]) - fc[n]) for n, m in enumerate(nxt)])
    buf["next"] = nxt
    return buf, k


def _worker(args):
    state, variant, jobs, greedy = args
    torch.set_num_threads(1)
    pol = Policy(critic=VARIANTS[variant]["critic"])
    pol.load_state_dict(state)
    pol.eval()
    out = []
    for job in jobs:
        out.append(_episode(pol, {**job, "central": VARIANTS[variant]["central"]}, greedy))
    return out


# ----------------------------------------------------------------------------------------- PPO
def gae_flight(rew, val, nxt, gamma, lam):
    """GAE le long de la suite des décisions de chaque rotation (nxt[n] = décision suivante, -1 = fin)."""
    adv = np.zeros(len(rew))
    for n in range(len(rew) - 1, -1, -1):
        m = nxt[n]
        nv = val[m] if m >= 0 else 0.0
        na = adv[m] if m >= 0 else 0.0
        adv[n] = rew[n] + gamma * nv - val[n] + gamma * lam * na
    return adv, adv + np.asarray(val)


def gae(rew, val, gamma, lam):
    adv = np.zeros_like(rew); last = 0.0
    for t in reversed(range(len(rew))):
        nv = val[t + 1] if t + 1 < len(val) else 0.0
        delta = rew[t] + gamma * nv - val[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + np.asarray(val)


def ppo_update(pol, opt, batch, pc):
    N = len(batch["action"])
    idx = np.arange(N)
    t = {k: torch.as_tensor(np.asarray(batch[k])) for k in ("flight", "cand", "mask", "glob", "action", "logp", "adv", "ret")}
    t["adv"] = (t["adv"] - t["adv"].mean()) / (t["adv"].std() + 1e-8)
    stats = []
    for _ in range(pc["epochs"]):
        np.random.shuffle(idx)
        for s in range(0, N, pc["minibatch"]):
            mb = idx[s:s + pc["minibatch"]]
            logits, v = pol(t["flight"][mb].float(), t["cand"][mb].float(), t["mask"][mb], t["glob"][mb].float())
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(t["action"][mb])
            ratio = torch.exp(lp - t["logp"][mb].float())
            a = t["adv"][mb].float()
            pl = -torch.min(ratio * a, torch.clamp(ratio, 1 - pc["clip"], 1 + pc["clip"]) * a).mean()
            vl = ((v - t["ret"][mb].float()) ** 2).mean()
            ent = dist.entropy().mean()
            loss = pl + pc["vf_coef"] * vl - pc["ent_coef"] * ent
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), pc["max_grad_norm"])
            opt.step()
            stats.append((float(pl), float(vl), float(ent)))
    return np.mean(stats, 0)


def sample_jobs(rng, train_days, source, n, randomize=True, closure_dr=False):
    jobs = []
    for _ in range(n):
        j = {"date": str(train_days[rng.integers(len(train_days))])[:10], "source": source,
             "scen_seed": int(rng.integers(1e9)), "eta_seed": int(rng.integers(1e9))}
        if randomize:
            j["eta_sigma0"] = float(rng.uniform(7, 13))
            if source != "real" and source != "independent":
                j["correlation_scale"] = float(rng.uniform(0.6, 1.4))
        if closure_dr and rng.random() < 0.5:      # la moitié des journées : 5 à 25 % des stands de contact fermés
            j["closed_frac"] = float(rng.uniform(0.05, 0.25))
            j["closure_seed"] = int(rng.integers(1e9))
        jobs.append(j)
    return jobs


def evaluate(pool, state, variant, jobs, workers):
    chunks = [jobs[w::workers] for w in range(workers)]
    res = pool.map(_worker, [(state, variant, c, True) for c in chunks if c])
    return [k for r in res for (_, k) in r]


def train(cfg, variant="mappo", source="proposed", seed=0, out_dir=None, updates=None, log=print):
    from standtwin.data import days as D
    from standtwin.eval.episode import context
    pc = cfg["ppo"]
    updates = updates or pc["updates"]
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    _, rot, _, _ = context()
    train_days = D.days_in(rot, cfg["split"]["train"])
    val_days = D.days_in(rot, cfg["split"]["val"], every=3)
    val_jobs = [{"date": str(d)[:10], "source": "real", "scen_seed": 0, "eta_seed": 1000 + i}
                for i, d in enumerate(val_days)]
    pol = Policy(cfg["policy"]["d_model"], cfg["policy"]["n_heads"], cfg["policy"]["n_layers"],
                 critic=VARIANTS[variant]["critic"])
    opt = torch.optim.Adam(pol.parameters(), lr=pc["lr"])
    out_dir = out_dir or os.path.join(cfg["paths"]["models"], f"{variant}_{source}_s{seed}")
    os.makedirs(out_dir, exist_ok=True)
    W = pc["workers"]
    hist, best = [], (np.inf, None)
    ctx = get_context("spawn")
    with ctx.Pool(W) as pool:
        for u in range(updates):
            t0 = time.time()
            state = {k: v.clone() for k, v in pol.state_dict().items()}
            jobs = sample_jobs(rng, train_days, source, pc["episodes_per_update"],
                               closure_dr=VARIANTS[variant].get("closure_dr", False))
            chunks = [jobs[w::W] for w in range(W)]
            res = pool.map(_worker, [(state, variant, c, False) for c in chunks if c])
            eps = [e for r in res for e in r]
            batch = {k: [] for k in ("flight", "cand", "mask", "glob", "action", "logp", "adv", "ret")}
            kp = []
            for buf, k in eps:
                kp.append(k)
                if not buf["action"]:
                    continue
                if VARIANTS[variant].get("reward", pc.get("reward", "flight")) == "team":
                    r = np.asarray(buf["reward_team"]) * pc["reward_scale"]
                    adv, ret = gae(r, buf["value"], pc["gamma"], pc["gae_lambda"])
                else:
                    r = np.asarray(buf["reward_flight"]) * pc["reward_scale"]
                    adv, ret = gae_flight(r, buf["value"], buf["next"], pc["gamma"], pc["gae_lambda"])
                for key in ("flight", "cand", "mask", "glob", "action", "logp"):
                    batch[key].extend(buf[key])
                batch["adv"].extend(adv); batch["ret"].extend(ret)
            pol.train()
            st = ppo_update(pol, opt, batch, pc)
            pol.eval()
            rec = {"update": u, "train_cost": float(np.mean([k["cost"] for k in kp])),
                   "train_wait": float(np.mean([k["wait_min"] for k in kp])),
                   "train_reassign": float(np.mean([k["n_reassign"] for k in kp])),
                   "n_samples": len(batch["action"]), "pi_loss": float(st[0]), "v_loss": float(st[1]),
                   "entropy": float(st[2]), "sec": time.time() - t0}
            if (u + 1) % 10 == 0 or u == updates - 1:
                vk = evaluate(pool, {k: v.clone() for k, v in pol.state_dict().items()}, variant, val_jobs, W)
                rec["val_cost"] = float(np.mean([k["cost"] for k in vk]))
                if rec["val_cost"] < best[0]:
                    best = (rec["val_cost"], u)
                    torch.save(pol.state_dict(), os.path.join(out_dir, "best.pt"))
            hist.append(rec)
            log(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}))
            with open(os.path.join(out_dir, "history.json"), "w") as fh:
                json.dump(hist, fh, indent=1)
    torch.save(pol.state_dict(), os.path.join(out_dir, "last.pt"))
    meta = {"variant": variant, "source": source, "seed": seed, "updates": updates, "best_val_cost": best[0],
            "best_update": best[1]}
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    return out_dir


def load_policy(model_dir, variant):
    pol = Policy(critic=VARIANTS[variant]["critic"])
    pol.load_state_dict(torch.load(os.path.join(model_dir, "best.pt")))
    pol.eval()
    return pol
