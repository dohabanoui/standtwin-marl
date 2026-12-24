"""Tables (LaTeX + CSV) et figures de l'article à partir de results/eval_*.csv et des historiques
d'entraînement. Toutes les valeurs de l'article viennent de ce script (jamais éditées à la main)."""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from standtwin.config import add_output_args, load_config, set_output

LABEL = {
    "B0-static": "B0 Static plan", "B1r-reactive": "B1r Reactive greedy", "B1-greedy": "B1 Proactive greedy",
    "B1t-threshold": "B1t Threshold greedy", "B2-rolling-cpsat": "B2 Rolling CP-SAT",
    "ippo": "IPPO (local critics)", "ppo_central": "PPO single agent", "mappotm": "MAPPO, raw team reward",
    "mappodr": "MAPPO-DR (closure randomisation)", "mappo": "MAPPO (proposed)",
}
ORDER = ["B0-static", "B1r-reactive", "B1-greedy", "B1t-threshold", "B2-rolling-cpsat", "ppo_central", "ippo", "mappotm", "mappo", "mappodr"]
KPI = ["cost", "wait_min", "n_wait", "n_wait15", "n_reassign", "n_late_reassign", "n_moved_remote", "decision_ms_median"]


def family(m):
    """'mappo-proposed-s0' -> ('mappo', 'proposed', 0) ; heuristique -> (m, None, None)."""
    if m.count("-") >= 2 and m.split("-")[0] in ("mappo", "ippo", "ppo_central", "mappotm", "mappodr"):
        v, src, s = m.split("-")
        return v, src, int(s[1:])
    return m, None, None


def per_day(df, source="proposed"):
    """Moyenne sur les graines pour chaque (famille, jour) ; garde la source d'entraînement demandée."""
    f = df["method"].map(family)
    df = df.assign(fam=[x[0] for x in f], src=[x[1] for x in f], seed=[x[2] for x in f])
    df = df[(df.src.isna()) | (df.src == source)]
    return df.groupby(["fam", "date"], as_index=False)[KPI].mean(), df


def seed_sd(df, fam, col="cost"):
    d = df[df.fam == fam]
    if d.seed.isna().all():
        return np.nan
    return d.groupby("seed")[col].mean().std(ddof=1)


def fmt(x, nd=0):
    return "--" if pd.isna(x) else f"{x:,.{nd}f}".replace(",", "\\,")


def table_main(df, out, name="T_main", ref="B2-rolling-cpsat"):
    pdays, raw = per_day(df)
    rows = []
    refd = pdays[pdays.fam == ref].set_index("date")["cost"]
    for fam in [o for o in ORDER if o in set(pdays.fam)]:
        d = pdays[pdays.fam == fam]
        r = {"Method": LABEL.get(fam, fam)}
        for c in KPI:
            r[c] = d[c].mean()
        r["cost_sd_seeds"] = seed_sd(raw, fam)
        x = d.set_index("date")["cost"].reindex(refd.index)
        r["delta_vs_ref_pct"] = 100 * (x.mean() - refd.mean()) / refd.mean() if fam != ref else 0.0
        try:
            r["p_vs_ref"] = stats.wilcoxon(x, refd).pvalue if fam != ref else np.nan
        except ValueError:
            r["p_vs_ref"] = np.nan
        r["win_rate_vs_ref"] = float((x < refd).mean()) if fam != ref else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, name + ".csv"), index=False)
    lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"Method & Cost & $\Delta$ vs B2 & Wait (min) & Waiting a/c & Wait $>$15 & Reassign. & Late & Remote & ms \\",
             r"\midrule"]
    for _, r in t.iterrows():
        cost = fmt(r["cost"]) + (f" $\\pm$ {fmt(r['cost_sd_seeds'])}" if not pd.isna(r["cost_sd_seeds"]) else "")
        dl = "--" if r["Method"].startswith("B2") else f"{r['delta_vs_ref_pct']:+.1f}\\%"
        if not pd.isna(r.get("p_vs_ref")) and r["p_vs_ref"] < 0.01 and not r["Method"].startswith("B2"):
            dl += "$^{*}$"
        bold = r["Method"] == "MAPPO (proposed)"
        cells = [r["Method"], cost, dl, fmt(r["wait_min"]), fmt(r["n_wait"], 1), fmt(r["n_wait15"], 1), fmt(r["n_reassign"]),
                 fmt(r["n_late_reassign"]), fmt(r["n_moved_remote"], 1), fmt(r["decision_ms_median"], 1)]
        if bold:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, name + ".tex"), "w", encoding="utf-8").write("\n".join(lines))
    return t


def table_realism(df_real, df_gap, out):
    rows = []
    for src, lab in [("proposed", "Full generator (DASA'26)"), ("noprop", "Without propagation"),
                     ("independent", "Independent delays"), ("real", "Historical 2023 days only")]:
        fam = df_real[df_real.method.str.startswith(f"mappo-{src}-")]
        if fam.empty:
            continue
        by_seed = fam.groupby("method")["cost"].mean()
        r = {"source": lab, "real_cost": by_seed.mean(), "real_sd": by_seed.std(ddof=1), "n_seeds": len(by_seed),
             "real_wait": fam["wait_min"].mean(), "real_reassign": fam["n_reassign"].mean()}
        if df_gap is not None:
            g = df_gap[df_gap.method.str.startswith(f"mappo-{src}-")]
            r["sim_cost"] = g.groupby("method")["cost"].mean().mean() if len(g) else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    base = t.loc[t.source.str.startswith("Full"), "real_cost"].iloc[0]
    t["delta_pct"] = 100 * (t.real_cost - base) / base
    if "sim_cost" in t:
        t["sim_to_real_gap_pct"] = 100 * (t.real_cost - t.sim_cost) / t.sim_cost
    t.to_csv(os.path.join(out, "T_realism.csv"), index=False)
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Training scenarios & Cost on real 2024 & $\Delta$ & Wait (min) & Reassign. & Sim.$\to$real gap \\", r"\midrule"]
    for _, r in t.iterrows():
        gap = f"{r['sim_to_real_gap_pct']:+.1f}\\%" if "sim_to_real_gap_pct" in r and not pd.isna(r.get("sim_to_real_gap_pct")) else "--"
        dl = "--" if r["source"].startswith("Full") else f"{r['delta_pct']:+.1f}\\%"
        lines.append(f"{r['source']} & {fmt(r['real_cost'])} $\\pm$ {fmt(r['real_sd'])} & {dl} & {fmt(r['real_wait'])} & {fmt(r['real_reassign'])} & {gap} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "T_realism.tex"), "w", encoding="utf-8").write("\n".join(lines))
    return t


def table_stress(res, out):
    files = {"Nominal": "eval_main.csv", "10\\% stands closed": "eval_closure10.csv", "20\\% stands closed": "eval_closure20.csv",
             "$\\sigma_0$ = 5 min": "eval_sigma5.csv", "$\\sigma_0$ = 20 min": "eval_sigma20.csv"}
    rows = []
    for lab, f in files.items():
        p = os.path.join(res, f)
        if not os.path.exists(p):
            continue
        pdays, _ = per_day(pd.read_csv(p))
        for fam in ["B1r-reactive", "B1-greedy", "B1t-threshold", "B2-rolling-cpsat", "mappo", "mappodr"]:
            d = pdays[pdays.fam == fam]
            if len(d):
                rows.append({"setting": lab, "method": fam, "cost": d.cost.mean(), "wait": d.wait_min.mean()})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t.to_csv(os.path.join(out, "T_stress.csv"), index=False)
    piv = t.pivot(index="setting", columns="method", values="cost").reindex([k for k in files if k in set(t.setting)])
    cols = [c for c in ["B1r-reactive", "B1-greedy", "B1t-threshold", "B2-rolling-cpsat", "mappo", "mappodr"] if c in piv.columns]
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             "Setting & " + " & ".join({"mappo": "MAPPO", "mappodr": "MAPPO-DR"}.get(c, LABEL[c].split(" ")[0]) for c in cols) + r" \\", r"\midrule"]
    for s, r in piv.iterrows():
        best = r[cols].min()
        cells = [(f"\\textbf{{{fmt(r[c])}}}" if r[c] == best else fmt(r[c])) for c in cols]
        lines.append(s + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "T_stress.tex"), "w", encoding="utf-8").write("\n".join(lines))
    return t


def fig_sensitivity(res, figs):
    """Coût moyen en fonction de l'erreur d'ETA (σ0) et de la part de stands fermés."""
    def load(f):
        p = os.path.join(res, f)
        return per_day(pd.read_csv(p))[0] if os.path.exists(p) else None
    fams = ["B1-greedy", "B1t-threshold", "B2-rolling-cpsat", "mappo"]
    style = {"B1-greedy": ("#9fb3d6", "s--"), "B1t-threshold": ("#6c8ebf", "^--"),
             "B2-rolling-cpsat": ("#d62728", "o-"), "mappo": ("#1f3864", "D-")}
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
    for files, xs, a, xl in [(["eval_sigma5.csv", "eval_main.csv", "eval_sigma20.csv"], [5, 10, 20], ax[0], "ETA error $\\sigma_0$ (min)"),
                             (["eval_main.csv", "eval_closure10.csv", "eval_closure20.csv"], [0, 10, 20], ax[1], "Contact stands closed (%)")]:
        dfs = [load(f) for f in files]
        if any(d is None for d in dfs):
            continue
        for fam in fams:
            ys = [d[d.fam == fam].cost.mean() for d in dfs]
            c, m = style[fam]
            a.plot(xs, ys, m, color=c, lw=1.2, ms=4, label=LABEL[fam].replace(" (proposed)", ""))
        a.set_xlabel(xl, fontsize=7); a.set_ylabel("Mean daily cost", fontsize=7); a.tick_params(labelsize=6); a.grid(alpha=0.3)
        a.set_xticks(xs)
    ax[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "fig_sensitivity.pdf")); fig.savefig(os.path.join(figs, "fig_sensitivity.png"), dpi=200)


def fig_learning(models_dir, figs):
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.4))
    colors = {"proposed": "#1f3864", "noprop": "#d62728", "independent": "#ff7f0e", "real": "#2ca02c"}
    for d in sorted(glob.glob(os.path.join(models_dir, "mappo_*_s[0-9]"))):
        src = os.path.basename(d).split("_")[1]
        h = json.load(open(os.path.join(d, "history.json")))
        u = [r["update"] for r in h]; c = [r["train_cost"] for r in h]
        ax[0].plot(u, pd.Series(c).rolling(3, min_periods=1).mean(), color=colors.get(src, "k"), lw=0.8, alpha=0.8)
        vu = [r["update"] for r in h if "val_cost" in r]; vc = [r["val_cost"] for r in h if "val_cost" in r]
        ax[1].plot(vu, vc, "o-", color=colors.get(src, "k"), lw=0.8, ms=2.5, alpha=0.8)
    for s, c in colors.items():
        ax[1].plot([], [], color=c, label={"proposed": "full generator", "noprop": "no propagation",
                                          "independent": "independent", "real": "historical 2023"}[s])
    ax[0].set_title("Training cost (generated days)", fontsize=8); ax[1].set_title("Validation cost (real Nov-Dec 2023)", fontsize=8)
    for a in ax:
        a.set_xlabel("PPO update", fontsize=7); a.tick_params(labelsize=6); a.grid(alpha=0.3)
    ax[0].set_ylabel("Daily cost", fontsize=7); ax[1].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "fig_learning.pdf")); fig.savefig(os.path.join(figs, "fig_learning.png"), dpi=200)


def fig_box(df, figs):
    pdays, _ = per_day(df)
    fams = [o for o in ORDER if o in set(pdays.fam) and o != "B0-static"]
    fig, ax = plt.subplots(figsize=(7, 2.5))
    data = [pdays[pdays.fam == f].cost.values for f in fams]
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.55)
    for patch, f in zip(bp["boxes"], fams):
        patch.set_facecolor("#1f3864" if f == "mappo" else "#c9d3e6")
    ax.set_xticks(range(1, len(fams) + 1)); ax.set_xticklabels([LABEL[f].split(" (")[0].replace("MAPPO, raw team reward", "MAPPO team rew.") for f in fams], fontsize=6.5, rotation=15)
    ax.set_ylabel("Daily operational cost", fontsize=7); ax.tick_params(labelsize=6); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "fig_box.pdf")); fig.savefig(os.path.join(figs, "fig_box.png"), dpi=200)


def fig_regime(df, regime, figs, out):
    pdays, _ = per_day(df)
    pdays = pdays.merge(regime[["date", "regime"]].assign(date=lambda x: x.date.astype(str).str[:10]), on="date", how="left")
    fams = [f for f in ["B1r-reactive", "B1t-threshold", "B2-rolling-cpsat", "mappo"] if f in set(pdays.fam)]
    t = pdays[pdays.fam.isin(fams)].groupby(["regime", "fam"]).cost.mean().unstack()
    t.to_csv(os.path.join(out, "T_regime.csv"))
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    w = 0.8 / len(fams)
    for n, f in enumerate(fams):
        ax.bar(np.arange(len(t.index)) + n * w, t[f].values, w, label=LABEL[f].replace(" (proposed)", ""),
               color=["#9fb3d6", "#6c8ebf", "#3b5b92", "#1f3864"][n % 4])
    ax.set_xticks(np.arange(len(t.index)) + 0.4 - w / 2); ax.set_xticklabels([f"{r} days" for r in t.index], fontsize=7)
    ax.set_ylabel("Mean daily cost", fontsize=7); ax.tick_params(labelsize=6); ax.legend(fontsize=5.5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "fig_regime.pdf")); fig.savefig(os.path.join(figs, "fig_regime.png"), dpi=200)
    return t


REQUIRED = ["eval_main.csv", "eval_simgap.csv", "eval_closure10.csv", "eval_closure20.csv", "eval_sigma5.csv",
            "eval_sigma20.csv"]


def main():
    ap = argparse.ArgumentParser()
    add_output_args(ap)
    set_output(ap.parse_args())
    cfg = load_config()
    res = cfg["paths"]["results"]
    absent = [f for f in REQUIRED if not os.path.exists(os.path.join(res, f))]
    if absent:
        raise FileNotFoundError(f"missing in {res}: {', '.join(absent)}. Run experiments.run_all --stage eval first.")
    out = os.path.join(res, "tables"); figs = os.path.join(res, "figures")
    os.makedirs(out, exist_ok=True); os.makedirs(figs, exist_ok=True)
    main_csv = os.path.join(res, "eval_main.csv")
    summary = {}
    if os.path.exists(main_csv):
        df = pd.read_csv(main_csv)
        t = table_main(df, out)
        summary["main"] = t.to_dict("records")
        fig_box(df, figs)
        reg = pd.read_parquet(cfg["paths"]["regime"])
        summary["regime"] = fig_regime(df, reg, figs, out).reset_index().to_dict("records")
        gap = os.path.join(res, "eval_simgap.csv")
        tr = table_realism(df, pd.read_csv(gap) if os.path.exists(gap) else None, out)
        summary["realism"] = tr.to_dict("records")
        # architecture (E3) : mêmes données que le tableau principal, autres familles
    summary["stress"] = table_stress(res, out).to_dict("records")
    fig_learning(cfg["paths"]["models"], figs)
    fig_sensitivity(res, figs)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
