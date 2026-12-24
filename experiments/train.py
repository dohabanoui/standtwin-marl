"""Entraînement d'une politique.

Exemples :
  python -m experiments.train --variant mappo --source proposed --seed 0
  python -m experiments.train --variant ippo --source proposed --seed 0
  python -m experiments.train --variant mappo --source noprop --seed 0     # E2 (réalisme du générateur)
  python -m experiments.train --variant mappo --source real --seed 0       # E2 : journées historiques 2023
"""
from __future__ import annotations

import argparse
import os

from standtwin.config import add_output_args, load_config, set_output
from standtwin.marl.mappo import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="mappo", choices=["mappo", "ippo", "ppo_central", "mappotm", "mappodr"])
    ap.add_argument("--source", default="proposed", choices=["proposed", "noprop", "independent", "real"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--updates", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    add_output_args(ap)
    a = ap.parse_args()
    set_output(a)
    cfg = load_config()
    if a.episodes:
        cfg["ppo"]["episodes_per_update"] = a.episodes
    if a.workers:
        cfg["ppo"]["workers"] = a.workers
    out = os.path.join(cfg["paths"]["models"], f"{a.variant}_{a.source}_s{a.seed}")
    log_path = os.path.join(out, "train.log")
    os.makedirs(out, exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
    train(cfg, a.variant, a.source, a.seed, out, a.updates, log)


if __name__ == "__main__":
    main()
