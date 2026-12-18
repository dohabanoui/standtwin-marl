"""Agents sur le plan réel de CLT (OpenStreetMap, © contributeurs OSM, ODbL) : un agent par jetée posé sur sa jetée,
observation locale de l'agent C (enveloppe de ses stands) et transferts possibles vers ses jetées voisines
(zone_neighbours). Figure compacte destinée au module 4 de la figure d'architecture.

Sortie : results/figures/fig_agents_real.{svg,png}
"""
from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Polygon
from scipy.spatial import ConvexHull

from experiments.fig_layout_real import DIM, ZC, load_osm, make_proj, plane_poly
from standtwin.config import load_config
from standtwin.data.layout_osm import zone_neighbours

TINT = {"A": "#D6E6F4", "B": "#FBE3CC", "C": "#D4EFDF", "D": "#F5D5D1", "E": "#E8DAEF"}


def heading_of(r, P, conc, pp):
    """Position du centre de l'avion et cap (même règle que fig_layout_real)."""
    gx, gy = P(r.lat, r.lon)
    if r.stand in pp and len(pp[r.stand]) >= 2:
        e0, e1 = pp[r.stand][0], pp[r.stand][-1]
        ref = conc.get(r.zone)
        if ref is not None:
            d0 = np.min(np.hypot(*(ref - e0).T)); d1 = np.min(np.hypot(*(ref - e1).T))
            nose, tail = (e0, e1) if d0 < d1 else (e1, e0)
        else:
            nose, tail = e0, e1
        v = tail - nose
    else:
        ref = conc.get(r.zone)
        nose = np.array([gx, gy])
        if ref is not None:
            k = np.argmin(np.hypot(*(ref - nose).T))
            v = nose - ref[k]
            if np.hypot(*v) < 3:
                v = nose - ref.mean(0)
        else:
            v = np.array([0.0, -1.0])
    v = v / (np.hypot(*v) + 1e-9)
    cat = "RJ" if r.zone in ("E", "R") else "NB"
    cx, cy = nose + v * (DIM[cat][0] / 2 + 4)
    return cx, cy, math.atan2(-v[1], -v[0]), cat


def draw(out_name="fig_agents_real", focus="C"):
    cfg = load_config()
    st = pd.read_csv(cfg["paths"]["layout"])
    P = make_proj(st.lat.mean(), st.lon.mean())
    ways = load_osm(cfg["paths"]["osm"])
    terminals = {t.get("name", ""): np.array([P(a, b) for a, b in pts]) for t, pts in ways if t.get("aeroway") == "terminal"}
    conc = {z: terminals.get(f"Concourse {z}") for z in "ABCDE"}
    pp = {}
    for t, pts in ways:
        if t.get("aeroway") == "parking_position" and t.get("ref"):
            pp.setdefault(t["ref"], np.array([P(a, b) for a, b in pts]))

    fig, ax = plt.subplots(figsize=(3.1, 2.98))
    for t, pts in ways:
        xy = np.array([P(a, b) for a, b in pts])
        a = t.get("aeroway")
        if a == "apron" and len(xy) > 2:
            ax.add_patch(Polygon(xy, closed=True, fc="#EEF1F3", ec="none", zorder=0))
        elif a in ("taxiway", "taxilane"):
            ax.plot(xy[:, 0], xy[:, 1], color="#C3C9CE", lw=2.2 if a == "taxiway" else 1.0, solid_capstyle="round", zorder=1)
    for name, xy in terminals.items():
        if len(xy) < 3 or name in ("Cargo", "FedEx", "UPS", ""):
            continue
        z = name[-1] if name.startswith("Concourse") else None
        ax.add_patch(Polygon(xy, closed=True, fc=TINT.get(z, "#D5D8DC"), ec=ZC.get(z, "#95A5A6"), lw=1.2 if z else 0.6,
                             zorder=2))

    pos = {}
    for r in st.itertuples():
        cx, cy, h, cat = heading_of(r, P, conc, pp)
        if r.remote and cy < -900:
            continue
        pos.setdefault(r.zone, []).append((cx, cy))
        ax.add_patch(Polygon(plane_poly(cx, cy, h, cat), closed=True, fc="#FFFFFF", ec=ZC[r.zone], lw=0.5, zorder=4))

    # observation locale de l'agent `focus` : enveloppe convexe de ses stands
    pts = np.array(pos[focus])
    hull = pts[ConvexHull(pts).vertices]
    c0 = hull.mean(0)
    hull = c0 + (hull - c0) * 1.18
    ax.add_patch(Polygon(hull, closed=True, fc="#CA6F1E", alpha=0.10, ec="none", zorder=3))
    ax.add_patch(Polygon(hull, closed=True, fc="none", ec="#CA6F1E", lw=1.6, ls=(0, (4, 2.5)), zorder=5))

    # badges d'agents sur chaque jetée
    badge = {}
    for z in "ABCDE":
        xy = conc[z] if conc[z] is not None else np.array(pos[z])
        bx, by = xy.mean(0)
        badge[z] = (bx, by)
        ax.plot(bx, by, "o", ms=17, mfc=ZC[z], mec="white", mew=1.8, zorder=8)
        ax.text(bx, by - 2, z, ha="center", va="center", fontsize=12, fontweight="bold", color="white", zorder=9)

    # transferts possibles depuis l'agent `focus` vers ses jetées voisines
    for w in zone_neighbours(st)[focus]:
        (x0, y0), (x1, y1) = badge[focus], badge[w]
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color="#2C3E50",
                                     lw=1.3, ls=(0, (3, 2)), connectionstyle="arc3,rad=0.25", shrinkA=11, shrinkB=11,
                                     zorder=7))

    xs = np.concatenate([np.array(v)[:, 0] for v in pos.values()]); ys = np.concatenate([np.array(v)[:, 1] for v in pos.values()])
    ax.set_xlim(xs.min() - 40, xs.max() + 40); ax.set_ylim(ys.min() - 40, ys.max() + 40)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    ax.annotate("N", xy=(x1 - 45, y1 - 25), xytext=(x1 - 45, y1 - 120), ha="center", fontsize=10, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="#2C3E50", lw=1.2))
    ax.plot([x1 - 260, x1 - 60], [y0 + 45, y0 + 45], color="#2C3E50", lw=1.8)
    ax.text(x1 - 160, y0 + 70, "200 m", ha="center", fontsize=9)
    ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(pad=0.05)
    out = os.path.join(cfg["paths"]["results"], "figures")
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(out, f"{out_name}.{ext}"), dpi=300 if ext == "png" else None, transparent=True)
    plt.close(fig)
    return badge


if __name__ == "__main__":
    print(draw())
