"""Plan réel de l'aire de stationnement de CLT à partir d'OpenStreetMap (© contributeurs OSM, ODbL) :
contours des jetées et du terminal, taxiways / taxilanes, passerelles, et un avion dessiné à l'échelle sur chacun
des stands utilisés dans le jumeau (orientation OSM du poste de stationnement quand elle existe).

Sorties : results/figures/fig_layout_real.{pdf,svg,png} (version propre)
          results/figures/fig_layout_real_annotated.{pdf,svg,png} (scénario conflit -> réaffectation)
"""
from __future__ import annotations

import math
import argparse
import os
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Polygon

from standtwin.config import add_output_args, load_config, set_output

ZC = {"A": "#1F77B4", "B": "#E67E22", "C": "#27AE60", "D": "#C0392B", "E": "#8E44AD", "R": "#7F8C8D"}
# dimensions approximatives (m) : longueur, envergure
DIM = {"RJ": (30, 27), "NB": (38, 35), "WB": (60, 58)}
# silhouette normalisée (x : envergure, y : longueur, nez en +y)
PLANE = np.array([(0, 1.0), (0.06, 0.92), (0.07, 0.45), (0.95, 0.02), (0.95, -0.1), (0.07, 0.08), (0.07, -0.55),
                  (0.32, -0.78), (0.32, -0.88), (0, -0.8), (-0.32, -0.88), (-0.32, -0.78), (-0.07, -0.55),
                  (-0.07, 0.08), (-0.95, -0.1), (-0.95, 0.02), (-0.07, 0.45), (-0.06, 0.92)])


def load_osm(path):
    root = ET.parse(path).getroot()
    nodes = {e.get("id"): (float(e.get("lat")), float(e.get("lon"))) for e in root.iter("node")}
    ways = []
    for el in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
        pts = [nodes[n.get("ref")] for n in el.findall("nd") if n.get("ref") in nodes]
        if tags.get("aeroway") and pts:
            ways.append((tags, pts))
    return ways


def make_proj(lat0, lon0):
    kx = 111320 * math.cos(math.radians(lat0)); ky = 110540
    return lambda lat, lon: ((lon - lon0) * kx, (lat - lat0) * ky)


def plane_poly(cx, cy, heading, cat):
    """heading : angle (radians) de la direction queue -> nez dans le repère (x est, y nord)."""
    L, S = DIM.get(cat, DIM["NB"])
    p = PLANE * np.array([S / 2 / 0.95, L / 2])
    rot = heading - math.pi / 2          # la silhouette a son nez vers +y
    c, s = math.cos(rot), math.sin(rot)
    R = np.array([[c, -s], [s, c]])
    return p @ R.T + np.array([cx, cy])


def draw(annotated=False, out_name="fig_layout_real"):
    cfg = load_config()
    st = pd.read_csv(cfg["paths"]["layout"])
    lat0, lon0 = st.lat.mean(), st.lon.mean()
    P = make_proj(lat0, lon0)
    ways = load_osm(cfg["paths"]["osm"])

    terminals = {t.get("name", ""): np.array([P(a, b) for a, b in pts]) for t, pts in ways if t.get("aeroway") == "terminal"}
    conc = {z: terminals.get(f"Concourse {z}") for z in "ABCDE"}
    gate_xy = {r.stand: P(r.lat, r.lon) for r in st.itertuples()}
    pp = {}
    for t, pts in ways:
        if t.get("aeroway") == "parking_position" and t.get("ref"):
            pp.setdefault(t["ref"], np.array([P(a, b) for a, b in pts]))

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    # aires et voies
    for t, pts in ways:
        xy = np.array([P(a, b) for a, b in pts])
        a = t.get("aeroway")
        if a == "apron" and len(xy) > 2:
            ax.add_patch(Polygon(xy, closed=True, fc="#ECEFF1", ec="none", zorder=0))
        elif a in ("taxiway", "taxilane"):
            ax.plot(xy[:, 0], xy[:, 1], color="#B0B7BE", lw=3.2 if a == "taxiway" else 1.6, solid_capstyle="round", zorder=1)
            if a == "taxiway":
                ax.plot(xy[:, 0], xy[:, 1], color="#F4D03F", lw=0.5, zorder=1.1)
        elif a == "jet_bridge":
            ax.plot(xy[:, 0], xy[:, 1], color="#566573", lw=1.0, zorder=3)
    # bâtiments
    for name, xy in terminals.items():
        if len(xy) < 3 or name in ("Cargo", "FedEx", "UPS", ""):
            continue
        z = name[-1] if name.startswith("Concourse") else None
        ax.add_patch(Polygon(xy, closed=True, fc="#D5D8DC", ec=ZC.get(z, "#7F8C8D"), lw=1.6 if z else 0.8, zorder=2))
        if z:
            cx, cy = xy.mean(0)
            ax.text(cx, cy, z, ha="center", va="center", fontsize=13, fontweight="bold", color=ZC[z], zorder=6)
    for name in ("Atrium", "Main Terminal"):
        if name in terminals:
            cx, cy = terminals[name].mean(0)
            ax.text(cx, cy - 25 if name == "Atrium" else cy + 25, name, ha="center", va="center", fontsize=6,
                    color="#2C3E50", zorder=6)

    # avions sur les stands
    heads = {}
    for r in st.itertuples():
        gx, gy = gate_xy[r.stand]
        # taille dessinée : avion type de la jetée (E : régional ; éloignés : régional pour lisibilité ; autres : monocouloir)
        cat = "RJ" if r.zone in ("E", "R") else "NB"
        if r.stand in pp and len(pp[r.stand]) >= 2:
            line = pp[r.stand]
            e0, e1 = line[0], line[-1]
            ref = conc.get(r.zone) if r.zone in conc and conc.get(r.zone) is not None else None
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
        L = DIM[cat][0]
        cx, cy = nose + v * (L / 2 + 4)
        heading = math.atan2(-v[1], -v[0])
        heads[r.stand] = (cx, cy, heading, cat)
        if r.remote and cy < -900:
            continue                                    # postes SC éloignés (zone fret), hors cadre
        col = ZC[r.zone]
        if r.stand in pp:
            ax.add_patch(Polygon(plane_poly(cx, cy, heading, cat), closed=True, fc="#FFFFFF", ec=col, lw=0.7, zorder=4))
        else:   # pas d'orientation dans OSM : simple point à la position de la porte
            ax.plot(gx, gy, "o", ms=3.2, mfc="white", mec=col, mew=1.0, zorder=4)
    # emprise
    xs = [h[0] for h in heads.values() if h[1] > -900]; ys = [h[1] for h in heads.values() if h[1] > -900]
    ax.set_xlim(min(xs) - 60, max(xs) + 60); ax.set_ylim(min(ys) - 60, max(ys) + 60)
    n_far = sum(1 for h in heads.values() if h[1] <= -900)

    if annotated:
        # rotation en retard : stand prévu en C encore occupé -> réaffectée vers un stand libre de D
        busy = "C12" if "C12" in heads else next(s for s in heads if s.startswith("C"))
        free = "D9" if "D9" in heads else next(s for s in heads if s.startswith("D"))
        bx, by, bh, bc = heads[busy]
        fx, fy, fh, fc = heads[free]
        ax.add_patch(Polygon(plane_poly(bx, by, bh, bc), closed=True, fc="#F5B7B1", ec="#C0392B", lw=1.4, zorder=5))
        ax.add_patch(plt.Circle((bx, by), 30, fc="none", ec="#C0392B", lw=1.5, ls="--", zorder=5))
        ax.add_patch(plt.Circle((fx, fy), 30, fc="none", ec="#1E8449", lw=1.5, ls="--", zorder=5))
        ax_x, ax_y = bx - 170, by - 210                 # avion qui arrive sur le taxiway
        ax.add_patch(Polygon(plane_poly(ax_x, ax_y, math.atan2(by - ax_y, bx - ax_x), "NB"), closed=True,
                             fc="#FDEBD0", ec="#2C3E50", lw=1.0, zorder=6))
        ax.add_patch(FancyArrowPatch((ax_x + 15, ax_y + 20), (bx - 22, by - 22), arrowstyle="-|>", mutation_scale=10,
                                     color="#C0392B", lw=1.3, ls="--", zorder=6))
        ax.add_patch(FancyArrowPatch((ax_x + 25, ax_y + 5), (fx - 25, fy - 15), arrowstyle="-|>", mutation_scale=11,
                                     color="#1E8449", lw=1.8, connectionstyle="arc3,rad=-0.25", zorder=6))
        ax.text(bx - 10, by + 45, "planned stand\nstill occupied", color="#C0392B", fontsize=6.5, ha="center",
                fontweight="bold", zorder=7, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        ax.text(fx + 95, fy - 60, "free stand\n(reassigned)", color="#1E8449", fontsize=6.5, ha="center",
                fontweight="bold", zorder=7, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        ax.text(ax_x - 5, ax_y - 45, "late arrival", fontsize=6.5, ha="center", zorder=7,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))

    # légende, échelle, nord
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    sx, sy = x1 - 260, y0 + 75
    ax.plot([sx, sx + 200], [sy, sy], color="#2C3E50", lw=2)
    ax.text(sx + 100, sy + 12, "200 m", ha="center", fontsize=6.5)
    ax.annotate("N", xy=(x1 - 40, y1 - 30), xytext=(x1 - 40, y1 - 90), ha="center", fontsize=8, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="#2C3E50", lw=1.2))
    handles = [plt.Line2D([], [], marker=(3, 0, 0), ls="none", color=ZC[z], markersize=6,
                          label=(f"Concourse {z} ({(st.zone == z).sum()})" if z != "R" else f"Remote ({(st.zone == 'R').sum()})"))
               for z in "ABCDER"]
    handles.append(plt.Line2D([], [], marker="o", ls="none", mfc="white", mec="#566573", markersize=4,
                              label="stand (no orientation in OSM)"))
    handles.append(plt.Line2D([], [], color="#B0B7BE", lw=3, label="taxiway / taxilane"))
    ax.legend(handles=handles, fontsize=6, loc="upper center", bbox_to_anchor=(0.52, 0.93), frameon=True, framealpha=0.95)
    if n_far:
        ax.text(x1 - 10, y0 + 15, f"+{n_far} remote stands (SC) 1.5 km south, not shown", ha="right", fontsize=5.5,
                color="#566573")
    ax.text(x1 - 10, y0 + 40, "© OpenStreetMap contributors (ODbL)", ha="right", fontsize=5, color="#7F8C8D")
    ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(pad=0.2)
    out = os.path.join(cfg["paths"]["results"], "figures")
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(out, f"{out_name}.{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig)
    return heads


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_output_args(ap)
    set_output(ap.parse_args())
    draw(False, "fig_layout_real")
    draw(True, "fig_layout_real_annotated")
    print("ok")
