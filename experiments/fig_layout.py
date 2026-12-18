"""Figure : stands de CLT dérivés d'OpenStreetMap, colorés par jetée, et statistiques de la configuration."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from standtwin.config import load_config

COLORS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c", "D": "#d62728", "E": "#9467bd", "R": "#7f7f7f"}


def main():
    cfg = load_config()
    st = pd.read_csv(cfg["paths"]["layout"])
    out = os.path.join(cfg["paths"]["results"], "figures"); os.makedirs(out, exist_ok=True)
    lat0 = st.lat.mean()
    x = (st.lon - st.lon.mean()) * 111320 * np.cos(np.radians(lat0)); y = (st.lat - lat0) * 110540
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for z, g in st.groupby("zone"):
        lab = {"R": "Remote"}.get(z, f"Concourse {z}")
        ax.scatter(x[g.index], y[g.index], s=9 if z != "R" else 14, c=COLORS[z], marker="o" if z != "R" else "s",
                   label=f"{lab} ({len(g)})", linewidths=0)
    far = y < -900
    if far.any():
        ax.annotate(f"+{int(far.sum())} remote stands {abs(y[far].mean())/1000:.1f} km south", xy=(0.98, 0.03), xycoords="axes fraction", ha="right", fontsize=5.5, color="#555")
    ax.set_ylim(-700, 700); ax.set_xlim(-600, 650)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)", fontsize=7); ax.set_ylabel("y (m)", fontsize=7)
    ax.tick_params(labelsize=6); ax.legend(fontsize=5, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, markerscale=1.2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_layout.pdf")); fig.savefig(os.path.join(out, "fig_layout.png"), dpi=200)
    summary = st.groupby("zone").agg(n=("stand", "size"), max_cat=("max_cat", "first"),
                                     dist_mean=("dist", "mean")).round(0).reset_index()
    summary.to_csv(os.path.join(cfg["paths"]["results"], "layout_summary.csv"), index=False)
    print(summary)


if __name__ == "__main__":
    main()
