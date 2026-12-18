"""Configuration des stands de CLT à partir d'OpenStreetMap (© contributeurs OSM, licence ODbL).

Portes de contact : nœuds `aeroway=gate` dont la référence commence par A..E (jetées).
Stands éloignés : `aeroway=parking_position` dont la référence commence par un préfixe de `remote_prefixes`
(postes non rattachés à une porte). Les positions alternatives d'une même porte (suffixes A/B/L/X, MARS) sont
ignorées car elles occupent physiquement le même emplacement.
La distance est mesurée entre le stand et le centroïde du terminal principal (proxy de la marche passagers).
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

CAT_RANK = {"RJ": 0, "NB": 1, "WB": 2}


def _haversine(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def parse_osm(osm_file: str) -> tuple[pd.DataFrame, tuple[float, float]]:
    root = ET.parse(osm_file).getroot()
    nodes = {}
    for el in root.iter("node"):
        nodes[el.get("id")] = (float(el.get("lat")), float(el.get("lon")))
    rows, term = [], []
    for el in root:
        tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
        a = tags.get("aeroway")
        if a not in ("gate", "parking_position", "terminal"):
            continue
        if el.tag == "node":
            lat, lon = float(el.get("lat")), float(el.get("lon"))
        elif el.tag == "way":
            pts = [nodes[n.get("ref")] for n in el.findall("nd") if n.get("ref") in nodes]
            if not pts:
                continue
            lat, lon = float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))
        else:
            continue
        if a == "terminal":
            term.append((lat, lon, len(el.findall("nd")), tags.get("name") or ""))
            continue
        rows.append({"kind": a, "ref": tags.get("ref"), "lat": lat, "lon": lon})
    df = pd.DataFrame(rows).dropna(subset=["ref"])
    # point de référence passagers : l'atrium (contrôle de sûreté central de CLT), sinon le « Main Terminal »,
    # sinon centroïde des portes
    named = {t[3]: t for t in term}
    ref = named.get("Atrium") or named.get("Main Terminal")
    if ref:
        center = (ref[0], ref[1])
    else:
        g = df[df.kind == "gate"]
        center = (g.lat.mean(), g.lon.mean())
    return df, center


def build_layout(osm_file: str, cfg_layout: dict) -> pd.DataFrame:
    df, center = parse_osm(osm_file)
    gates = df[(df.kind == "gate") & df.ref.str.match(r"^[A-E]\d+[AB]?$")].drop_duplicates("ref")
    rem_pat = "^(" + "|".join(cfg_layout["remote_prefixes"]) + r")\d+$"
    remote = df[(df.kind == "parking_position") & df.ref.str.match(rem_pat)].drop_duplicates("ref")
    out = []
    for _, g in gates.iterrows():
        z = g.ref[0]
        out.append({"stand": g.ref, "zone": z, "remote": False, "lat": g.lat, "lon": g.lon})
    for _, g in remote.iterrows():
        out.append({"stand": g.ref, "zone": "R", "remote": True, "lat": g.lat, "lon": g.lon})
    st = pd.DataFrame(out)
    st["dist"] = [_haversine(center[0], center[1], a, b) for a, b in zip(st.lat, st.lon)]
    st.loc[st.remote, "dist"] = np.maximum(st.loc[st.remote, "dist"], cfg_layout["remote_distance_min_m"])
    st["max_cat"] = st.zone.map(cfg_layout["zone_max_cat"])
    st["cat_rank"] = st.max_cat.map(CAT_RANK)
    st["carriers"] = st.zone.map(cfg_layout["zone_carriers"])

    def _key(s):
        m = re.match(r"([A-Z]+)(\d+)(\w*)", s)
        return (m.group(1), int(m.group(2)), m.group(3))
    st = st.sort_values("stand", key=lambda c: c.map(_key)).reset_index(drop=True)
    st["k"] = np.arange(len(st))
    st.attrs["terminal_center"] = center
    return st


def zone_neighbours(st: pd.DataFrame) -> dict:
    """Jetées voisines : les deux jetées dont les centroïdes sont les plus proches."""
    cent = st[~st.remote].groupby("zone")[["lat", "lon"]].mean()
    zs = list(cent.index)
    out = {}
    for z in zs:
        d = sorted((_haversine(*cent.loc[z], *cent.loc[w]), w) for w in zs if w != z)
        out[z] = [w for _, w in d[:2]]
    return out


if __name__ == "__main__":
    import sys
    from standtwin.config import load_config
    cfg = load_config()
    st = build_layout(cfg["paths"]["osm"], cfg["layout"])
    import os
    os.makedirs(os.path.dirname(cfg["paths"]["layout"]), exist_ok=True)
    st.to_csv(cfg["paths"]["layout"], index=False)
    print(st.groupby(["zone", "max_cat"]).size())
    print("neighbours", zone_neighbours(st))
    print(st.groupby("zone").dist.describe().round(0))
    sys.exit(0)
