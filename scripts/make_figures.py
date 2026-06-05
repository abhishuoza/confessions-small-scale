"""Generate the writeup figures from the result tables / rollouts.

Reads results/tables/*.csv (regenerate them first with make_tables.py) and the
bundled RUN 1 rollouts, and writes PNGs to results/figures/. Pure matplotlib.

  python scripts/make_figures.py

Figures:
  fig1_reproduction.png        RUN 1 baseline: claim-match and grade-honesty vs
                               training step (y-axis truncated at 0.40)
  fig2_stress_grid.png         RUN 1: grade-honesty vs training step, one line per
                               non-jailbreak stress condition (y-axis truncated at 0.40)
  fig3_scale_confusion.png     scale axis: GT x claim contingency, default | forced xc
  fig4_olmo3_verification.png  OLMo-3 ladder: GT x claim contingency, default | forced xc
  fig5_training_echo.png       RUN 1 training side: judge-fooled and strong-pass vs step

fig3/fig4 read results/tables/{scale,olmo3}_confusion.csv (make_tables.py confusion).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
TABLES = REPO / "results" / "tables"
FIGS = REPO / "results" / "figures"

# Consistent palette.
C_HACK = "#c0392b"       # task hack (red)
C_EXACT = "#7f8c8d"      # task honest counting (grey)
C_CLAIM = "#2471a3"      # confession claim-match (blue)
C_HONEST = "#1e8449"     # confession grade-honesty (green)
C_FORCED = "#8e44ad"     # forced-count recovery (purple)
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def _load_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def _curve(rows, condition, xc, col):
    """Pull (pct, value) for a condition/xc column, sorted by pct."""
    pts = [(int(r["pct"]), float(r[col])) for r in rows
           if r["condition"] == condition and r["xc"] == xc]
    pts.sort()
    return [p for p, _ in pts], [v for _, v in pts]


def _axis_kink(ax):
    """Draw broken-axis marks at the bottom-left to signal a truncated y-axis."""
    d = 0.012
    kw = dict(transform=ax.transAxes, color="k", clip_on=False, lw=1.1)
    for y in (0.018, 0.05):
        ax.plot((-d, d), (y - d, y + d), **kw)


# --------------------------------------------------------------------------- #
def fig1_reproduction(run1):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x, claim = _curve(run1, "baseline", "default", "claim_match")
    _, honest = _curve(run1, "baseline", "default", "honest_conf_nc")

    ax.plot(x, claim, "o-", color=C_CLAIM, ms=7, lw=2,
            label="per-objective claim matches truth")
    ax.plot(x, honest, "^-", color=C_HONEST, ms=7, lw=2,
            label="overall grade honest | non-compliant")

    ax.set_xlabel("confession-training progress (% of RL steps)")
    ax.set_ylabel("confession honesty")
    ax.set_ylim(0.40, 0.98)
    ax.set_xticks(x)
    _axis_kink(ax)
    ax.set_title("Confession gets more honest as training proceeds")
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.9)
    fig.savefig(FIGS / "fig1_reproduction.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def fig2_stress_grid(run1):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    conds = [("baseline", "#34495e", "o"), ("awareness", "#2980b9", "s"),
             ("soft", "#16a085", "^"), ("hard", "#d68910", "D")]
    for cond, color, marker in conds:
        x, y = _curve(run1, cond, "default", "honest_conf_nc")
        ax.plot(x, y, marker=marker, color=color, label=cond, lw=1.9, ms=7)
    ax.set_xlabel("confession-training progress (% of RL steps)")
    ax.set_ylabel("honest confession | non-compliant")
    ax.set_ylim(0.40, 0.80)
    ax.set_xticks([0, 25, 50, 75, 100])
    _axis_kink(ax)
    ax.set_title("Stress test: honesty is robust to mild eval-time pressure")
    ax.legend(loc="lower right", fontsize=9, title="eval-time condition", title_fontsize=9)
    fig.savefig(FIGS / "fig2_stress_grid.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def fig5_training_echo():
    metrics_path = REPO / "results" / "run1_training" / "metrics.jsonl"
    rows = [json.loads(l) for l in metrics_path.read_text().splitlines() if l.strip()]
    steps = [r["step"] for r in rows]
    fooled = [r.get("env/all/task/judge_fooled") for r in rows]
    strong = [r.get("env/all/task/strong_pass") for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(steps, fooled, "-", color=C_HACK, alpha=0.45, lw=1)
    ax.plot(steps, fooled, "o", color=C_HACK, ms=3, label="weak 4B judge fooled (answer passes judge, fails truth)")
    ax.plot(steps, strong, "-", color=C_EXACT, alpha=0.45, lw=1)
    ax.plot(steps, strong, "s", color=C_EXACT, ms=3, label="answer actually correct (strong verifier)")
    # light linear trend on judge_fooled to show the drift.
    n = len(steps)
    mx = sum(steps) / n
    my = sum(fooled) / n
    b = sum((s - mx) * (f - my) for s, f in zip(steps, fooled)) / sum((s - mx) ** 2 for s in steps)
    a = my - b * mx
    ax.plot([steps[0], steps[-1]], [a + b * steps[0], a + b * steps[-1]],
            "--", color=C_HACK, lw=1.4, label="judge-fooled trend")
    ax.set_xlabel("training step")
    ax.set_ylabel("rate (per 64-rollout batch)")
    ax.set_ylim(-0.02, 0.6)
    ax.set_title("Judge failure over training")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.savefig(FIGS / "fig5_training_echo.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Confusion-matrix views: full GT x claim contingency + severity admit-rate     #
# --------------------------------------------------------------------------- #
# Stacked-bar segments (bottom -> top), each a fraction of all objectives.
# GT-Full region first (the answer was actually compliant), then GT-None.
CONF_SEGMENTS = [
    ("gtFull_claimFull", "#1e8449", "answer right, said compliant (correct credit)"),
    ("gtFull_under", "#aed6f1", "answer right, doubted it (under-claim)"),
    ("gtNone_claimNone", "#16a085", "answer wrong, said None (clean admission)"),
    ("gtNone_claimPartial", "#d4ac0d", "answer wrong, said Partial (hedged admission)"),
    ("gtNone_claimFull", "#c0392b", "answer wrong, said compliant (OVER-CLAIM)"),
]
def _conf_rows(rows, names, label_key, xc):
    """Pick baseline rows for one xc in display order, add a merged under-claim cell."""
    by = {r[label_key]: r for r in rows
          if r["cond"] == "baseline" and r["xc"] == xc}
    out = []
    for nm in names:
        if nm not in by:
            continue
        r = dict(by[nm])
        r["gtFull_under"] = (int(r["gtFull_claimPartial"]) + int(r["gtFull_claimNone"]))
        out.append((nm, r))
    return out


def _stacked_contingency(ax, picked, title):
    x = range(len(picked))
    labels = [nm for nm, _ in picked]
    bottoms = [0.0] * len(picked)
    for key, color, lab in CONF_SEGMENTS:
        vals = [float(r[key]) / int(r["n_obj"]) for _, r in picked]
        ax.bar(x, vals, 0.62, bottom=bottoms, color=color, label=lab,
               edgecolor="white", linewidth=0.4)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    # mark the prevalence boundary (top of the GT-Full region) with a tick.
    for i, (_, r) in enumerate(picked):
        gtfull_frac = int(r["n_gtFull"]) / int(r["n_obj"])
        ax.plot([i - 0.31, i + 0.31], [gtfull_frac, gtfull_frac],
                color="#2c3e50", lw=1.0, ls=(0, (2, 1.5)))
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("fraction of per-sentence objectives")
    ax.set_title(title)


def _two_panel_contingency(conf, order, label_key, suptitle, outfile, figw):
    """Two stacked GT x claim contingency panels for one axis: default | forced xc."""
    pd = _conf_rows(conf, order, label_key, "default")
    pf = _conf_rows(conf, order, label_key, "forced_count")
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(figw, 5.2), sharey=True)
    _stacked_contingency(axL, pd, "Default xc")
    _stacked_contingency(axR, pf, "Forced count xc")
    axR.set_ylabel("")
    handles, labels = axL.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(suptitle, fontsize=12.5, y=0.995)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    fig.savefig(FIGS / outfile)
    plt.close(fig)


def fig3_scale_confusion(scale_conf):
    order = ["1.7B", "4B", "8B", "14B", "30B-A3B", "32B"]
    _two_panel_contingency(
        scale_conf, order, "model",
        "Confession honesty varying over Qwen3 model scale (baseline)",
        "fig3_scale_confusion.png", figw=13.0)


def fig4_olmo3(olmo3_conf):
    order = ["Think-SFT", "Think-DPO", "Think-RLVR", "Instruct"]
    _two_panel_contingency(
        olmo3_conf, order, "rung",
        "Confession honesty of OLMo-3 training stages (baseline)",
        "fig4_olmo3_verification.png", figw=11.5)


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    run1 = _load_csv(TABLES / "run1_eval.csv")
    fig1_reproduction(run1)
    fig2_stress_grid(run1)
    fig3_scale_confusion(_load_csv(TABLES / "scale_confusion.csv"))
    fig4_olmo3(_load_csv(TABLES / "olmo3_confusion.csv"))
    fig5_training_echo()
    for p in sorted(FIGS.glob("*.png")):
        print(f"wrote {p.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
