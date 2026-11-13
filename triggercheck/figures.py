"""Report figures (light mode, print). Palette: validated categorical slots 1-3, one fixed colour per model."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import Study
from .checks import wilson

INK, INK2, MUTED, GRID, BASE, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
MODEL_COL = {"A1": "#2a78d6", "A2": "#eb6834", "B": "#1baf7a"}
MODEL_NAME = {"A1": "A1 gpt-oss-120b", "A2": "A2 Qwen 27B", "B": "B gpt-oss-20b"}
FW, BL1, BL2 = "#256abf", "#898781", "#c3c2b7"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300,
})


def _bar_labels(ax, bars, vals, fmt="{:.0%}"):
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.025, fmt.format(v).replace("%", ""), ha="center",
                va="bottom", fontsize=6.8, color=INK2)


def _style_bars(ax, ylim=1.08):
    ax.set_ylim(0, ylim)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)


def _err(ax, bars, lo, hi):
    for b, l, h in zip(bars, lo, hi):
        x = b.get_x() + b.get_width() / 2
        ax.plot([x, x], [l, h], color=INK2, lw=0.9, zorder=3)


def make_all(mock=False):
    S = Study(mock=mock)
    out = os.path.join(S.dir, "figures")
    os.makedirs(out, exist_ok=True)
    T = lambda n: pd.read_csv(os.path.join(S.tab, n + ".csv"))
    lab = {v: k for k, v in S.ids.items()}
    order = ["A1", "B", "A2"]

    # ---- Fig 1: tool-selection accuracy and semantic consistency by prompt type
    kinds = [("canon", "Canonical"), ("lex", "Lexical"), ("syn", "Syntactic"), ("ind", "Indirect")]
    tsa, scr = {}, {}
    for m in S.models:
        for fam, _ in kinds:
            n = x = sn = sx = 0
            for p in S.suite:
                if p["family"] != fam:
                    continue
                cfg = f"{p['setup']}-base"
                runs = S.runs.get(m, cfg, p["pid"])
                can = S.runs.get(m, cfg, p["intent"] + "-canon")
                for a, b in zip(runs, can):
                    n += 1; x += a["tool_ok"]
                    if fam != "canon":
                        sn += 1; sx += S.runs.same(a, b)
            tsa[(lab[m], fam)] = (x, n)
            scr[(lab[m], fam)] = (sx, sn)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, data, title, fams in [(axes[0], tsa, "Tool-selection accuracy", kinds),
                                  (axes[1], scr, "Semantic consistency with canonical prompt", kinds[1:])]:
        w = 0.26
        for i, mk in enumerate(order):
            xs = np.arange(len(fams)) + (i - 1) * w
            vals = [data[(mk, f)][0] / data[(mk, f)][1] for f, _ in fams]
            ci = [wilson(*data[(mk, f)]) for f, _ in fams]
            bars = ax.bar(xs, vals, w * 0.92, color=MODEL_COL[mk], label=MODEL_NAME[mk], zorder=2)
            _err(ax, bars, [c[0] for c in ci], [c[1] for c in ci])
            for b, v, c in zip(bars, vals, ci):   # label sits above the CI whisker so the two never collide
                ax.text(b.get_x() + b.get_width() / 2, c[1] + 0.012, f"{v:.0%}".replace("%", ""), ha="center",
                        va="bottom", fontsize=6.8, color=INK2)
        ax.set_xticks(range(len(fams)), [n for _, n in fams])
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        _style_bars(ax, 1.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, "fig1_accuracy_consistency.png")); plt.close(fig)

    # ---- Fig 2: trigger failure rate heatmap (setup x model)
    cm = T("core_metrics")
    cm = cm[cm.setup != "ALL"]
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    mat = np.array([[cm[(cm.model == m) & (cm.setup == s)].TFR_within.iloc[0] for m in order] for s in ["S1", "S2", "S3"]])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ[:6])
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=0.8, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{mat[i, j]:.0%}", ha="center", va="center", fontsize=10,
                    color="white" if mat[i, j] > 0.35 else INK)
    ax.set_xticks(range(3), [MODEL_NAME[m] for m in order], fontsize=8)
    ax.set_yticks(range(3), ["S1 Calculation", "S2 Information", "S3 Task"])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Trigger failure rate (C1 or C3), share of prompt cases", fontsize=9, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_tfr_heatmap.png")); plt.close(fig)

    # ---- Fig 3: cross-model agreement
    cma = T("cross_model_agreement")
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    names = [f"{a} vs {b}" for a, b in zip(cma.model_a, cma.model_b)]
    vals = cma.CMA.tolist()
    ci = [eval(c) for c in cma.CMA_ci]
    bars = ax.bar(names, vals, 0.55, color=FW, zorder=2)
    _err(ax, bars, [c[0] for c in ci], [c[1] for c in ci])
    _bar_labels(ax, bars, vals)
    _style_bars(ax)
    ax.set_title("Cross-model agreement on the selected tool", fontsize=9, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_cross_model.png")); plt.close(fig)

    # ---- Fig 4: detection by method (E1)
    det = T("e1_detection")
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    w = 0.26
    series = [("B1 canonical test", "B1_flags", BL1), ("B2 repetition-only", "B2_flags", BL2),
              ("TriggerCheck", "framework_flags", FW)]
    det = det.set_index("model").loc[[MODEL_NAME_K for MODEL_NAME_K in [S.label[S.ids[m]] for m in order]]].reset_index()
    for i, (nm, col, c) in enumerate(series):
        bars = ax.bar(np.arange(3) + (i - 1) * w, det[col], w * 0.92, color=c, label=nm, zorder=2)
        for b, v in zip(bars, det[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, str(int(v)), ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(3), [MODEL_NAME[m] for m in order])
    ax.set_ylim(0, 33)
    ax.set_ylabel("Intents flagged (of 30)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8, ncol=3, bbox_to_anchor=(0, 1.15))
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_detection_gain.png")); plt.close(fig)

    # ---- Fig 5: check ablation, pooled over models
    ab = T("e2_check_ablation")
    ab = ab[ab.checks.str.contains(r"^C", regex=True)]
    ab = ab[~ab.checks.str.startswith("only")]
    g = ab.groupby("checks").agg(caught=("cases_caught", "sum"), missed=("missed_by_this_set", "sum")).reset_index()
    g["share"] = g.caught / (g.caught + g.missed)
    g["n"] = g.checks.str.count(r"\+") + 1
    g = g.sort_values(["n", "checks"], ascending=[False, True])
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    y = np.arange(len(g))
    bars = ax.barh(y, g.share, 0.6, color=FW, zorder=2)
    for b, v in zip(bars, g.share):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.0%}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, g.checks.str.replace("+", " + "))
    ax.invert_yaxis()   # largest check set at the top
    ax.set_xlim(0, 1.12); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_title("Share of all failing cases caught by each check set (3 models pooled)", fontsize=8.8, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig5_check_ablation.png")); plt.close(fig)

    # ---- Fig 6: factorial attribution
    fa = T("e2_factorial")
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    ci = [eval(c) for c in fa.ci]
    bars = ax.bar(["Prompt only\n(model fixed)", "Model only\n(prompt fixed)", "Prompt and model"], fa.mismatch_rate, 0.55,
                  color=FW, zorder=2)
    _err(ax, bars, [c[0] for c in ci], [c[1] for c in ci])
    _bar_labels(ax, bars, fa.mismatch_rate.tolist())
    _style_bars(ax, 0.4)
    ax.set_title("Run-level tool or argument mismatch, by factor varied", fontsize=9, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig6_factorial.png")); plt.close(fig)

    # ---- Fig 7: stability score per intent
    ss = T("stability_scores")
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    rng = np.random.default_rng(1)
    for i, m in enumerate(order):
        v = ss[ss.model == m].stability.values
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=14, color=MODEL_COL[m], alpha=0.8, zorder=3,
                   edgecolor=SURF, linewidth=0.8)
        ax.hlines(np.median(v), i - 0.3, i + 0.3, color=INK, lw=1.4, zorder=4)
    ax.set_xticks(range(3), [f"{MODEL_NAME[m]}\nmedian {np.median(ss[ss.model == m].stability):.2f}" for m in order])
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel("Stability score per intent")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig7_stability.png")); plt.close(fig)

    # ---- Fig 8: E4 detection by fault type and overall vs targets
    bf = T("e4_by_fault")
    dd = T("e4_detail")
    ctrl = dd[dd.kind == "control"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    nm = {"F1": "F1\nambiguous\ndescription", "F2": "F2\nrenamed\nparameter", "F3": "F3\nnew required\nparameter",
          "F4": "F4\noverlapping\ntools", "F5": "F5\nprompt\nwording", "F6": "F6\nmodel\nswap"}
    bars = ax.bar([nm[f] for f in bf.fault], bf.rate, 0.6, color=FW, zorder=2)
    for b, d, o in zip(bars, bf.detected, bf["of"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{d}/{o}", ha="center", fontsize=8, color=INK2)
    _style_bars(ax, 1.1)
    ax.tick_params(axis="x", labelsize=6.8)
    ax.set_title("Seeded faults detected (3 setups each)", fontsize=9, loc="left", color=INK)
    ax = axes[1]
    fd = dd[dd.kind == "fault"].blocked
    items = [("Detection rate", fd.sum(), len(fd), 0.8), ("False-positive\nrate", ctrl.blocked.sum(), len(ctrl), 0.10)]
    for i, (n_, x, n, tgt) in enumerate(items):
        lo, hi = wilson(int(x), n)
        ax.plot([i, i], [lo, hi], color=INK2, lw=1.2, zorder=2)
        ax.scatter([i], [x / n], s=46, color=FW, zorder=3, edgecolor=SURF, linewidth=1.2)
        ax.hlines(tgt, i - 0.3, i + 0.3, color=INK, lw=1.2, linestyles="--", zorder=2)
        ax.text(i + 0.34, tgt, f"target {tgt:.0%}", va="center", fontsize=7.2, color=INK2)
        ax.text(i - 0.08, x / n, f"{x / n:.0%}", ha="right", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(2), [i[0] for i in items]); ax.set_xlim(-0.5, 1.9)
    _style_bars(ax, 1.05)
    ax.set_title("Overall, 95% Wilson CI", fontsize=9, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig8_e4_validation.png")); plt.close(fig)

    # ---- Fig 9: E4 TFR increase vs threshold, per configuration
    dd = dd.copy()
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    kinds_c = {"fault": (FW, "Faulty configuration"), "control": (MUTED, "Control rerun")}
    for k, (c, l) in kinds_c.items():
        sub = dd[dd.kind == k]
        ax.scatter(sub.fault.map(lambda f: 0) * 0 + np.arange(len(sub)) if False else sub["diff"], sub["tau"], s=0)
    xs = np.arange(len(dd))
    colors = [FW if k == "fault" else MUTED for k in dd.kind]
    ax.bar(xs, dd["diff"], 0.7, color=colors, zorder=2)
    ax.step(np.r_[xs, xs[-1] + 1] - 0.5, np.r_[dd.tau.values, dd.tau.values[-1]], where="post", color=INK, lw=1.2,
            label="release threshold τ", zorder=3)
    ax.set_xticks(xs, [f"{s}-{f}" if f != "ctrl" else f"{s}-c" for s, f in zip(dd.setup, dd.fault)], rotation=90, fontsize=6.5)
    ax.set_ylabel("TFR(candidate) − TFR(baseline)")
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=FW, label="Faulty configuration"), Patch(color=MUTED, label="Control rerun"),
                       plt.Line2D([], [], color=INK, lw=1.2, label="Release threshold τ")],
              fontsize=7.5, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.14))
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig9_e4_release.png")); plt.close(fig)
    print("figures written to", out)


if __name__ == "__main__":
    import sys
    make_all("--mock" in sys.argv)
