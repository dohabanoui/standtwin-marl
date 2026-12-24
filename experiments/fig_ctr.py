"""Figures 3 and 4 of the article, drawn at single-column width (8 cm, Times New Roman 9 pt).
Same data as make_tables.py (eval_*.csv); no value is modified.
Usage (any shell): python -m experiments.fig_ctr [--out DIR]"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from experiments.make_tables import LABEL, ORDER, per_day
from standtwin.config import add_output_args, load_config, set_output

_ap = argparse.ArgumentParser()
add_output_args(_ap)
set_output(_ap.parse_args())
RES = load_config()["paths"]["results"]
OUT = os.path.join(RES, "figures")
os.makedirs(OUT, exist_ok=True)
CM = 1 / 2.54
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 8, "axes.linewidth": 0.6, "mathtext.fontset": "stix"})
SHORT = {"B1r-reactive": "B1r reactive", "B1-greedy": "B1 proactive", "B1t-threshold": "B1t threshold",
         "B2-rolling-cpsat": "B2 rolling CP-SAT", "ppo_central": "PPO single agent", "ippo": "IPPO",
         "mappotm": "MAPPO, team reward", "mappo": "MAPPO (proposed)", "mappodr": "MAPPO-DR"}

# ---- Fig. 3 : boites horizontales (noms lisibles) ----
pdays, _ = per_day(pd.read_csv(os.path.join(RES, "eval_main.csv")))
fams = [o for o in ORDER if o in set(pdays.fam) and o != "B0-static"][::-1]
fig, ax = plt.subplots(figsize=(8 * CM, 5.6 * CM))
bp = ax.boxplot([pdays[pdays.fam == f].cost.values / 1000 for f in fams], vert=False, showfliers=False,
                patch_artist=True, widths=0.6, medianprops={"color": "black", "lw": 0.9},
                whiskerprops={"lw": 0.6}, capprops={"lw": 0.6}, boxprops={"lw": 0.6})
for patch, f in zip(bp["boxes"], fams):
    patch.set_facecolor("#1f3864" if f == "mappo" else "#c9d3e6")
bp["medians"][fams.index("mappo")].set_color("white")
ax.set_yticks(range(1, len(fams) + 1))
ax.set_yticklabels([SHORT[f] for f in fams])
ax.set_xlabel("Daily operational cost (thousands)")
ax.grid(axis="x", alpha=0.3, lw=0.5)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_box_ctr.{ext}"), dpi=600)

# ---- Fig. 4 : deux panneaux l'un au-dessus de l'autre ----
def load(f):
    p = os.path.join(RES, f)
    return per_day(pd.read_csv(p))[0]


style = {"B1-greedy": ("#9fb3d6", "s--"), "B1t-threshold": ("#6c8ebf", "^--"),
         "B2-rolling-cpsat": ("#d62728", "o-"), "mappo": ("#1f3864", "D-")}
fig, ax = plt.subplots(1, 2, figsize=(8 * CM, 5.4 * CM), sharey=True)
panels = [(["eval_sigma5.csv", "eval_main.csv", "eval_sigma20.csv"], [5, 10, 20], "ETA error $\\sigma_0$ (min)", "(a)"),
          (["eval_main.csv", "eval_closure10.csv", "eval_closure20.csv"], [0, 10, 20], "Stands closed (%)", "(b)")]
for a, (files, xs, xl, tag) in zip(ax, panels):
    dfs = [load(f) for f in files]
    for fam in style:
        ys = [d[d.fam == fam].cost.mean() / 1000 for d in dfs]
        c, m = style[fam]
        a.plot(xs, ys, m, color=c, lw=1.1, ms=3.5, label=SHORT[fam].replace(" (proposed)", ""))
    a.set_xlabel(xl)
    a.set_xticks(xs)
    a.grid(alpha=0.3, lw=0.5)
    a.set_title(tag, fontsize=9, pad=2)
ax[0].set_ylabel("Mean daily cost (thousands)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.0), handlelength=2.2,
           columnspacing=1.0)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.80))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_sensitivity_ctr.{ext}"), dpi=600)
print("ok ->", OUT)
