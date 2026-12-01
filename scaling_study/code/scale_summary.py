"""Aggregate the scaling study by box count: CSV tables, trend estimates, and figures.

usage: python3 -I scale_summary.py <scale_all.jsonl> <timing.json> <out_dir> [map_budget_states] [fixed_cutoff.csv]
"""
import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INP, TIM, OUT = sys.argv[1:4]
CAP = int(sys.argv[4]) if len(sys.argv) > 4 else 4_000_000
FIXED = sys.argv[5] if len(sys.argv) > 5 else None  # false alarms / catches at frozen cutoffs (probe_eval.py)
os.makedirs(OUT, exist_ok=True)
recs, run_timing = [], {}
for line in open(INP):
    r = json.loads(line)
    if "timing" in r:
        run_timing.update(r["timing"])
    else:
        recs.append(r)
tim = json.load(open(TIM)) if os.path.exists(TIM) else {"per_boxes": {}, "latency_ms": {}}
BOXES = sorted({r["boxes"] for r in recs})
METHODS = [m for m in ("drc_probe", "drc", "tied32", "cnn32", "heuristic") if any(f"auc_just_lost_{m}" in r for r in recs)]
NAMES = {"drc_probe": "FAR AI DRC + probe", "drc": "FAR AI DRC(3,3) value", "tied32": "Tied32 (ours)", "cnn32": "CNN32", "heuristic": "Distance heuristic"}
rng = np.random.default_rng(0)


def spe(b):
    v = tim["per_boxes"].get(str(b), {}).get("sec_per_expansion_median")
    if v:
        return v
    vals = [r["sec_per_expansion"] for r in recs if r["boxes"] == b and r.get("sec_per_expansion")]
    return float(np.median(vals)) if vals else float("nan")


def pct(v, p):
    return float(np.percentile(v, p)) if len(v) else float("nan")


def share(v):
    return float(np.mean(v)) if len(v) else float("nan")


def strata(r):
    rows = r.get("rows") or []
    return ([x for x in rows if x["st"] == "just_lost"], [x for x in rows if x["st"] == "hard"],
            [x for x in rows if x["st"] == "solvable"])


# ---------- per-level table ----------
level_rows = []
for r in sorted(recs, key=lambda r: (r["boxes"], r["file"], r["level"])):
    d = dict(boxes=r["boxes"], file=r["file"], level=r["level"], floor_cells=r["floor"],
             map_states=r["map_states"] if r["mappable"] else "", over_budget=not r["mappable"],
             map_seconds=r["map_seconds"])
    if r.get("rows"):
        jl, hd, so = strata(r)
        missed = [x for x in jl if not x["rule"]]
        d.update(solvable_states=r["n_solvable"], deadlocked_states=r["n_unsolvable"],
                 just_lost_states=r["n_just_lost"], sampled_just_lost=len(jl), sampled_hard=len(hd),
                 sampled_winnable=len(so),
                 rules_share_just_lost=round(share([x["rule"] for x in jl]), 4),
                 ladder_share_just_lost=round(share([x["ladder"] > 0 for x in jl]), 4),
                 rules_or_ladder_share_just_lost=round(share([x["rule"] or x["ladder"] > 0 for x in jl]), 4),
                 ladder_share_hard=round(share([x["ladder"] > 0 for x in hd]), 4),
                 search_expansions_p90_rule_missed=pct([x["exhaust"] for x in missed], 90) if missed else "",
                 search_expansions_max_rule_missed=max([x["exhaust"] for x in missed]) if missed else "")
        for sub in ("just_lost", "hard"):
            for m in METHODS:
                v = r.get(f"auc_{sub}_{m}")
                d[f"auc_{sub}_{m}"] = round(v, 4) if v is not None else ""
    level_rows.append(d)
keys = []
for d in level_rows:
    keys += [k for k in d if k not in keys]
with open(os.path.join(OUT, "per_level.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(level_rows)


# ---------- by box count ----------
def pooled_auc(rs, sub, m):
    ys, ss = [], []
    for r in rs:
        for x in r["rows"]:
            if x["st"] in (sub, "solvable") and m in x:
                ys.append(x["y"])
                ss.append(x[m])
    return float(roc_auc_score(ys, ss)) if len(set(ys)) > 1 else float("nan")


def level_aucs(rs, sub, m):
    return [r[f"auc_{sub}_{m}"] for r in rs if r.get(f"auc_{sub}_{m}") is not None]


summary = []
for b in BOXES:
    rs = [r for r in recs if r["boxes"] == b]
    mp = [r for r in rs if r.get("rows")]
    jl = [x for r in mp for x in strata(r)[0]]
    hd = [x for r in mp for x in strata(r)[1]]
    missed = [x for x in jl if not x["rule"]]
    missed2 = [x for x in jl if not x["rule"] and not x["ladder"]]
    s = spe(b)
    t = tim["per_boxes"].get(str(b), {})
    d = dict(boxes=b, levels=len(rs), levels_mapped=len(mp), levels_over_budget=len(rs) - len(mp),
             map_states_median=int(np.median([r["map_states"] for r in mp])) if mp else "",
             map_states_max=max(r["map_states"] for r in mp) if mp else "",
             sampled_just_lost=len(jl), sampled_hard=len(hd),
             rules_share_just_lost=share([x["rule"] for x in jl]),
             ladder_share_just_lost=share([x["ladder"] > 0 for x in jl]),
             rules_or_ladder_share_just_lost=share([x["rule"] or x["ladder"] > 0 for x in jl]),
             ladder_share_hard=share([x["ladder"] > 0 for x in hd]),
             rule_missed_just_lost=len(missed),
             search_exp_median_rule_missed=pct([x["exhaust"] for x in missed], 50),
             search_exp_p90_rule_missed=pct([x["exhaust"] for x in missed], 90),
             search_exp_max_rule_missed=max([x["exhaust"] for x in missed]) if missed else float("nan"),
             search_exp_median_hard=pct([x["exhaust"] for x in hd], 50),
             search_exp_p90_hard=pct([x["exhaust"] for x in hd], 90),
             search_exp_max_hard=max([x["exhaust"] for x in hd]) if hd else float("nan"),
             missed_by_rules_and_ladder_just_lost=len(missed2),
             sec_per_expansion=s)
    for k in ("median", "p90", "max"):
        d[f"search_s_{k}_rule_missed"] = d[f"search_exp_{k}_rule_missed"] * s
        d[f"search_s_{k}_hard"] = d[f"search_exp_{k}_hard"] * s
    d["rule_ms_median"] = t.get("rule_ms_winnable_median", float("nan"))
    d["ladder_ms_median_winnable"] = t.get("ladder_ms_winnable_median", float("nan"))
    d["ladder_ms_median_deadlocked"] = t.get("ladder_ms_dead_median", float("nan"))
    d["ladder_tables_s_median"] = t.get("ladder_tables_s_median", float("nan"))
    for sub in ("just_lost", "hard"):
        for m in METHODS:
            v = level_aucs(mp, sub, m)
            d[f"auc_{sub}_{m}_median"] = pct(v, 50)
            d[f"auc_{sub}_{m}_q25"] = pct(v, 25)
            d[f"auc_{sub}_{m}_q75"] = pct(v, 75)
            d[f"auc_{sub}_{m}_min"] = min(v) if v else float("nan")
            d[f"auc_{sub}_{m}_pooled"] = pooled_auc(mp, sub, m)
    summary.append(d)
with open(os.path.join(OUT, "by_box_count.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    for d in summary:
        w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()})


# ---------- trends with level-bootstrap 95% intervals ----------
def boot_slope(values_by_b, stat=None, log=False, n=2000):
    """OLS slope over box count. values_by_b: {b: [per-level items]}; stat maps a list of items to one number
    (then the fit is over one point per box count), otherwise the items are numbers fitted directly."""
    def fit(groups):
        if stat is None:
            xs = [b for b, v in groups.items() for _ in v]
            ys = [y for v in groups.values() for y in v]
        else:
            xs, ys = list(groups), [stat(v) for v in groups.values()]
        ys = np.log10(np.maximum(ys, 1e-12)) if log else np.asarray(ys, float)
        return float(np.polyfit(xs, ys, 1)[0])
    est = fit(values_by_b)
    bs = []
    for _ in range(n):
        g = {b: [v[i] for i in rng.integers(0, len(v), len(v))] for b, v in values_by_b.items() if v}
        bs.append(fit(g))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, float(lo), float(hi)


mapped_by_b = {b: [r for r in recs if r["boxes"] == b and r.get("rows")] for b in BOXES}
trends = {}
for sub in ("just_lost", "hard"):
    for m in METHODS:
        vb = {b: level_aucs(mapped_by_b[b], sub, m) for b in BOXES}
        trends[f"auc_{sub}_{m}_per_box"] = boot_slope(vb)


def missed_exp(levels):
    return [x["exhaust"] for r in levels for x in strata(r)[0] if not x["rule"]]


for k, p in (("median", 50), ("p90", 90)):
    est, lo, hi = boot_slope(mapped_by_b, stat=lambda lv, p=p: pct(missed_exp(lv), p) if missed_exp(lv) else 1,
                             log=True)
    trends[f"search_expansions_{k}_rule_missed_growth_per_box"] = (10 ** est, 10 ** lo, 10 ** hi)
for k in ("rules_share_just_lost", "rules_or_ladder_share_just_lost"):
    f_ = (lambda lv: share([x["rule"] for r in lv for x in strata(r)[0]])) if k.startswith("rules_share") else \
        (lambda lv: share([x["rule"] or x["ladder"] > 0 for r in lv for x in strata(r)[0]]))
    trends[f"{k}_per_box"] = boot_slope(mapped_by_b, stat=f_)
latency = dict(tim.get("latency_ms", {}))

# ---------- what drives search cost: box count or state-space size? (per level, log scale) ----------
lv_stats = []
for r in recs:
    if r.get("rows"):
        ex = [x["exhaust"] for x in strata(r)[0] if not x["rule"]]
        if len(ex) >= 5:
            lv_stats.append((r["boxes"], r["map_states"], pct(ex, 50), pct(ex, 90), max(ex)))
LV = np.array(lv_stats, float)


def ols(cols, y):
    X = np.column_stack([np.ones(len(y))] + cols)
    c = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(1 - ((y - X @ c) ** 2).sum() / ((y - y.mean()) ** 2).sum()), c


drivers = {}
for j, name in ((2, "median"), (3, "p90"), (4, "max")):
    y = np.log10(np.maximum(LV[:, j], 1))
    r2b, _ = ols([LV[:, 0]], y)
    r2m, cm = ols([np.log10(LV[:, 1])], y)
    r2j, cj = ols([LV[:, 0], np.log10(LV[:, 1])], y)
    drivers[f"search_expansions_{name}_rule_missed"] = dict(
        levels=len(LV), r2_box_count_only=r2b, r2_log_state_space_only=r2m, r2_both=r2j,
        log_log_slope_on_state_space=float(cm[1]), box_coef_given_state_space=float(cj[1]),
        spearman_box_count=float(spearmanr(LV[:, 0], LV[:, j]).correlation),
        spearman_state_space=float(spearmanr(LV[:, 1], LV[:, j]).correlation))
json.dump(dict(trends={k: dict(estimate=v[0], ci95=[v[1], v[2]]) for k, v in trends.items()},
               search_cost_drivers=drivers, latency_ms=latency, run_timing=run_timing, map_budget_states=CAP),
          open(os.path.join(OUT, "trends.json"), "w"), indent=1)

# ---------- figures ----------
SURF, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]  # ordinal blue, validated with --ordinal
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 9,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": BASE, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "xtick.major.pad": 6, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "grid.linestyle": "-", "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK2,
    "legend.handlelength": 2.6, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
})
n_tot = {b: sum(1 for r in recs if r["boxes"] == b) for b in BOXES}
n_map = {b: sum(1 for r in recs if r["boxes"] == b and r.get("rows")) for b in BOXES}


def style(ax):
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_xticks(BOXES)
    ax.set_xticklabels([f"{b}\n{n_map[b]}/{n_tot[b]}" for b in BOXES])
    ax.set_xlim(BOXES[0] - 0.4, BOXES[-1] + 0.4)
    ax.set_xlabel("Boxes  (levels mapped / generated)")
    ax.set_axisbelow(True)


def line(ax, xs, ys, color, label):
    ax.plot(xs, ys, color=color, label=label, marker="o", markersize=7, markerfacecolor=color,
            markeredgecolor=SURF, markeredgewidth=1.6, zorder=3)


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points", va="center", ha="left",
                color=INK2, fontsize=8.5)


xs = np.array(BOXES)
col = {d["boxes"]: d for d in summary}

# Figure 1: proof side, by box count
fig, axs = plt.subplots(1, 3, figsize=(12.8, 4.0), gridspec_kw=dict(wspace=0.34))
ax = axs[0]
for b in BOXES:
    rs = [r for r in recs if r["boxes"] == b]
    jit = np.random.default_rng(b).uniform(-0.17, 0.17, len(rs))
    for j, r in enumerate(rs):
        if r["mappable"]:
            ax.plot(b + jit[j], r["map_states"], "o", color=C1, markersize=6.5, markeredgecolor=SURF,
                    markeredgewidth=1.4, zorder=3)
        else:
            ax.plot(b + jit[j], CAP * 1.7, "o", markerfacecolor=SURF, markeredgecolor=C1, markersize=6,
                    markeredgewidth=1.6, zorder=3)
ax.axhline(CAP, color=BASE, linewidth=0.8, zorder=1)
ax.set_yscale("log")
ax.set_ylim(80, CAP * 5)
ax.annotate(f"mapping budget: {CAP / 1e6:.0f}M states", (BOXES[0] - 0.35, CAP), xytext=(0, -11),
            textcoords="offset points", color=INK2, fontsize=8)
ax.annotate("open dots: over budget, not mapped", (BOXES[0] - 0.35, CAP * 1.7), xytext=(0, 10),
            textcoords="offset points", color=INK2, fontsize=8)
ax.set_title("State-space size per level")
ax.set_ylabel("Push states in the pruned map (log)")
style(ax)

ax = axs[1]
ys1 = [col[b]["rules_share_just_lost"] * 100 for b in BOXES]
ys2 = [col[b]["rules_or_ladder_share_just_lost"] * 100 for b in BOXES]
line(ax, xs, ys2, C2, "Rules + question ladder")
line(ax, xs, ys1, C1, "Classic rules")
end_label(ax, xs[-1], ys2[-1], f"{ys2[-1]:.0f}%")
end_label(ax, xs[-1], ys1[-1], f"{ys1[-1]:.0f}%")
ax.set_ylim(0, 105)
ax.set_title("Just-lost states proven without search")
ax.set_ylabel("Share of sampled just-lost states (%)")
ax.legend(loc="lower left")
style(ax)

ax = axs[2]
for k, c, lab in (("max", C3, "Worst case"), ("p90", C2, "90th percentile"), ("median", C1, "Median")):
    ys = [col[b][f"search_s_{k}_rule_missed"] for b in BOXES]
    line(ax, xs, ys, c, lab)
    end_label(ax, xs[-1], ys[-1], f"{ys[-1]:.2g} s")
ax.set_yscale("log")
ax.set_title("Search time on just-lost states the rules miss")
ax.set_ylabel("Seconds to prove lost (log, Python)")
ax.legend(loc="upper left")
style(ax)
fig.text(0.125, -0.07, "Middle and right panels use mapped levels only. At 7 and 8 boxes the levels over the "
         "budget are the larger ones, so those points understate search cost (see the state-space figure).",
         color=INK2, fontsize=8.5)
fig.savefig(os.path.join(OUT, "fig1_proof_scaling.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# Figure 2: search cost against state-space size, with the learned checks' cost for reference
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ms_per = []
for r in recs:
    if r.get("rows"):
        ex = [x["exhaust"] for x in strata(r)[0] if not x["rule"]]
        if len(ex) >= 5:
            ms_per.append((r["boxes"], r["map_states"], pct(ex, 90) * spe(r["boxes"]) * 1000))
MP = np.array(ms_per, float)
for i, b in enumerate(BOXES):
    m = MP[:, 0] == b
    ax.plot(MP[m, 1], MP[m, 2], "o", color=RAMP[i], markersize=7, markeredgecolor=SURF, markeredgewidth=1.4,
            label=f"{b} boxes", zorder=3, linestyle="none")
c = np.polyfit(np.log10(MP[:, 1]), np.log10(MP[:, 2]), 1)
xx = np.logspace(np.log10(MP[:, 1].min()), np.log10(MP[:, 1].max()), 50)
ax.plot(xx, 10 ** np.polyval(c, np.log10(xx)), color=INK2, linewidth=1.2, zorder=2)
r2_ms, _ = ols([np.log10(MP[:, 1])], np.log10(MP[:, 2]))
r2_bx, _ = ols([MP[:, 0]], np.log10(MP[:, 2]))
ax.annotate(f"Line: fit on log scales, R\u00b2 = {r2_ms:.2f}\n"
            f"Box count alone explains R\u00b2 = {r2_bx:.2f}", (0.985, 0.2), xycoords="axes fraction",
            ha="right", va="center", color=INK2, fontsize=8.5)
x_lo, x_hi = MP[:, 1].min() / 1.8, MP[:, 1].max() * 1.8
for key, lab in (("drc_2ticks", "FAR AI DRC(3,3), 2 ticks"), ("tied32", "Tied32")):
    if key in latency:
        ax.axhline(latency[key], color=MUTED, linewidth=1.2, zorder=1)
        ax.annotate(f"{lab}: {latency[key]:.2g} ms per state", (x_hi, latency[key]), xytext=(0, -12),
                    textcoords="offset points", ha="right", color=INK2, fontsize=8.5)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(x_lo, x_hi)
ax.set_ylim(min(MP[:, 2].min(), latency.get("tied32", np.inf)) / 2.5, MP[:, 2].max() * 2.5)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.set_axisbelow(True)
ax.set_xlabel("Push states in the level's pruned map (log)")
ax.set_ylabel("Milliseconds per state (log, CPU)")
ax.set_title("Search cost grows with the state space; learned checks stay flat", pad=22)
ax.text(0, 1.02, "Dots: 90th-percentile time to prove a just-lost state the rules miss (one per mapped level)",
        transform=ax.transAxes, color=INK2, fontsize=8.5, va="bottom")
ax.legend(loc="upper left", handlelength=1.0)
fig.savefig(os.path.join(OUT, "fig2_search_cost_vs_state_space.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# Figure 3: learned checks, accuracy by box count
show = [m for m in ("drc_probe", "tied32", "heuristic") if m in METHODS]
if "drc_probe" not in show and "drc" in METHODS:
    show = ["drc"] + show
colors = {"drc_probe": C1, "drc": C1, "tied32": C2, "heuristic": C3}
fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.0), sharey=True, gridspec_kw=dict(wspace=0.12))
for ax, sub, title in ((axs[0], "just_lost", "Just-lost vs winnable states"),
                       (axs[1], "hard", "Deadlocks the rules miss vs winnable states")):
    off = dict(zip(show, np.linspace(-0.13, 0.13, len(show))))
    for m in show:
        med = np.array([col[b][f"auc_{sub}_{m}_median"] for b in BOXES])
        lo = np.array([col[b][f"auc_{sub}_{m}_q25"] for b in BOXES])
        hi = np.array([col[b][f"auc_{sub}_{m}_q75"] for b in BOXES])
        ax.vlines(xs + off[m], lo, hi, color=colors[m], linewidth=1.2, alpha=0.9, zorder=2)
        line(ax, xs + off[m], med, colors[m], NAMES[m])
        end_label(ax, xs[-1] + off[m], med[-1], f"{med[-1]:.2f}")
    ax.set_ylim(0.45, 1.02)
    ax.axhline(0.5, color=BASE, linewidth=0.8, zorder=1)
    ax.set_title(title)
    style(ax)
axs[0].set_ylabel("Per-level AUC (median, bars = IQR)")
axs[0].annotate("0.5 = chance", (BOXES[0] - 0.35, 0.5), xytext=(0, 5), textcoords="offset points",
                color=INK2, fontsize=8)
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=len(show), bbox_to_anchor=(0.5, -0.12))
fig.savefig(os.path.join(OUT, "fig3_learned_auc.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# Figure 4: one cutoff per learned check, fixed on 4-box validation levels (<= 1% false alarms there)
if FIXED and os.path.exists(FIXED):
    fx = list(csv.DictReader(open(FIXED)))
    val = lambda chk, col: [100 * float(next(r[col] for r in fx if r["check"] == chk and int(r["boxes"]) == b))
                            for b in BOXES]
    C4 = "#eda100"
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.0), gridspec_kw=dict(wspace=0.3))
    ax = axs[0]
    ax.axhline(1, color=BASE, linewidth=0.8, zorder=1)
    ax.annotate("1% = target on the 4-box validation levels", (BOXES[0] - 0.35, 1), xytext=(0, 5),
                textcoords="offset points", color=INK2, fontsize=8)
    for m in ("drc_probe", "tied32", "heuristic"):
        ys = val(m, "false_alarm_rate")
        line(ax, xs, ys, colors[m], NAMES[m])
    ax.set_ylim(0, max(10, ax.get_ylim()[1]))
    ax.set_title("False alarms at a fixed cutoff (values in fixed_cutoff.csv)")
    ax.set_ylabel("Winnable positions flagged (%)")
    ax.legend(loc="upper right")
    style(ax)
    ax = axs[1]
    for m, c, lab in (("rules+ladder", C4, "Rules + question ladder (0 false alarms)"),
                      ("drc_probe", C1, NAMES["drc_probe"]), ("tied32", C2, NAMES["tied32"]),
                      ("heuristic", C3, NAMES["heuristic"])):
        ys = val(m, "catch_just_lost")
        line(ax, xs, ys, c, lab)
    ax.set_ylim(0, 105)
    ax.set_title("Losses caught at the same cutoff")
    ax.set_ylabel("Just-lost positions flagged (%)")
    ax.legend(loc="lower left")
    style(ax)
    fig.savefig(os.path.join(OUT, "fig4_false_alarms_fixed_cutoff.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

print(json.dumps({k: dict(estimate=round(v[0], 4), ci95=[round(v[1], 4), round(v[2], 4)]) for k, v in trends.items()},
                 indent=1))
print(json.dumps(drivers, indent=1))
