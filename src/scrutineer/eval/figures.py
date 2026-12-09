"""The accuracy-versus-cost figure: verdict accuracy against mean tokens per question, one panel per model.

Design (checked with the dataviz palette validator, two hues, all-pairs mode): colour encodes the *role* of a setup
(blue: the setups under study, orange: the compute-matched baselines), the marker shape and a direct label encode
which setup it is, so identity never depends on colour alone. Orange is under 3:1 contrast on white, which the
direct labels (and the table next to the figure) make up for. Error bars are the standard deviation over repeats.
"""

from __future__ import annotations

from pathlib import Path

from .report import COMPUTE_CONTROLS, RunData, _cell, tokens_per_question

INK, INK_SECONDARY, GRID = "#191919", "#666666", "#e3e3e3"
ROLE_COLOR = {"study": "#257de0", "control": "#f47230"}
MARKERS = {"closed_book": "o", "single": "s", "single_verifier": "^", "single_orchestrator": "D", "single_high_effort": "P",
           "single_self_consistency": "X"}


def accuracy_vs_tokens(runs: list[RunData], stem: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    models = list(dict.fromkeys(r.model for r in runs))
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.0), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models, strict=True):
        ax.set_facecolor("white")
        for r in (x for x in runs if x.model == model):
            acc, acc_sd = _cell(r, "verdict_accuracy")
            tok, tok_sd = tokens_per_question(r)
            if acc is None or tok is None:
                continue
            role = "control" if r.setup in COMPUTE_CONTROLS else "study"
            ax.errorbar(tok, acc, xerr=tok_sd, yerr=acc_sd, fmt=MARKERS.get(r.setup, "o"), color=ROLE_COLOR[role], ms=8,
                        mec="white", mew=1.0, elinewidth=1.0, capsize=2, zorder=3)
            ax.annotate(r.setup.replace("single_", "").replace("_", " "), (tok, acc), textcoords="offset points", xytext=(8, 6),
                        fontsize=8, color=INK)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))  # 1k 2k 5k 10k ..., all labelled
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
        ax.xaxis.set_minor_formatter(NullFormatter())  # minor tick labels on a log axis only clutter
        ax.set_title(model, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Mean tokens per question, input + output (log)", fontsize=9, color=INK_SECONDARY)
        ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_SECONDARY, labelsize=8)
        ax.set_ylim(0, 1.03)  # the full accuracy range: a truncated axis would exaggerate small differences
        ax.margins(x=0.18)
    axes[0][0].set_ylabel("Verdict accuracy, tiers 2-4 (format errors count as wrong)", fontsize=9, color=INK_SECONDARY)
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=7, label=lab)
               for c, lab in ((ROLE_COLOR["study"], "setups under study"), (ROLE_COLOR["control"], "compute-matched baseline"))]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    paths = []
    for ext in ("png", "pdf"):
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p, bbox_inches="tight", facecolor="white", dpi=200)
        paths.append(p)
    plt.close(fig)
    return paths
