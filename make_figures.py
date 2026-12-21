#!/usr/bin/env python3
"""Generate the figures for BENCHMARK.md from committed result JSONs.

All numbers come from files produced by the benchmark pipeline and committed
to the repo:

  species_model_results_family_spmean_esm35M.json   regressor + n_seqs, family CV
  species_model_results_family_spmean_esm650M.json  ESM-2 650M, family CV
  benchmark_ceiling_results.json                    oracle / variance-share ceiling
  llm_species_scores_2sample.json                   LLM conditions vs species-mean labels
                                                     (seq_only/tools are 2-sample averages)

Writes PNGs into figures/. Run from the repo root:

    python3 make_figures.py

Colors are the validated light-surface categorical palette from the dataviz
skill (CVD-checked); text/grid inks follow the same reference.

This is a figure-rendering script, not part of the analysis pipeline, so it
needs matplotlib (not a hard dependency of the project). It has no API calls
and a --self-test that checks the inputs load and parse without rendering.
"""
import argparse
import json
import os
import sys

# ---- validated light-surface palette (dataviz skill reference) -------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
YELLOW, MAGENTA, GREEN = "#f2a600", "#ee7fac", "#008a17"
VIOLET, RED = "#6a4ce2", "#ec4647"
INK, INK2 = "#191919", "#666666"
GRID, BASELINE = "#e7e7e7", "#c2c2c2"
NULL = "#9c9c9c"

TARGETS = ["strength", "toughness", "E", "strain"]
TLABEL = {"strength": "Strength", "toughness": "Toughness", "E": "Modulus (E)",
          "strain": "Strain"}
HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")


def _load(name):
    with open(os.path.join(HERE, name)) as fh:
        return json.load(fh)


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 140, "savefig.dpi": 140, "savefig.bbox": "tight",
        "font.size": 10, "font.family": "sans-serif", "text.color": INK,
        "axes.edgecolor": BASELINE, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


# ---------------------------------------------------------------------------
def fig_main(out):
    """Figure 1 — regressor benchmark on species-mean labels, family-held-out CV.

    Within-fold Spearman per model x target with bootstrap 95% CIs; the dashed
    line is the family-wise permutation 95th-percentile null (significance bar).
    """
    import numpy as np
    import matplotlib.pyplot as plt

    d = _load("species_model_results_family_spmean_esm35M.json")
    null95 = float(np.percentile(d["null_max_rho"], 95))
    res = d["results"]
    models = ["n_seqs", "n_seqs+length", "categories", "comp_all", "comp_masp",
              "tools_masp", "tools_masp_gbm", "esm_masp"]
    mlabel = {"n_seqs": "n_seqs", "n_seqs+length": "n_seqs+len",
              "categories": "categories", "comp_all": "comp (all)",
              "comp_masp": "comp (MaSp)", "tools_masp": "tools (MaSp)",
              "tools_masp_gbm": "tools GBM", "esm_masp": "ESM-2 35M"}
    # shortcut controls muted, feature models in blue, ESM highlighted
    color = {m: BLUE for m in models}
    color["n_seqs"] = NULL
    color["n_seqs+length"] = NULL
    color["esm_masp"] = ORANGE

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, t in zip(axes, TARGETS):
        rhos = [res[m][t]["rho"] for m in models]
        los = [res[m][t]["rho"] - res[m][t]["rho_ci95"][0] for m in models]
        his = [res[m][t]["rho_ci95"][1] - res[m][t]["rho"] for m in models]
        sig = [res[m][t]["p_familywise"] <= 0.05 for m in models]
        bars = ax.barh(y, rhos, color=[color[m] for m in models], height=0.68,
                       zorder=3)
        ax.errorbar(rhos, y, xerr=[los, his], fmt="none", ecolor=INK2,
                    elinewidth=1.0, capsize=2.5, zorder=4)
        for yi, s, r in zip(y, sig, rhos):
            if s:
                ax.text(max(r, null95) + 0.015, yi, "\u2605", va="center",
                        ha="left", color=GREEN, fontsize=9, zorder=5)
        ax.axvline(null95, ls=(0, (4, 2)), color=NULL, lw=1.1, zorder=2)
        ax.axvline(0, color=BASELINE, lw=0.8, zorder=2)
        ax.set_title(TLABEL[t], fontsize=11, pad=6)
        ax.set_xlim(-0.12, 0.47)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([mlabel[m] for m in models])
    fig.supxlabel("within-fold Spearman \u03c1  (family-held-out CV, species-mean labels)",
                  y=-0.04, color=INK2, fontsize=10)
    axes[-1].text(null95, len(models) - 0.3, f"  null 95% = +{null95:.2f}",
                  color=NULL, fontsize=8.5, va="bottom", ha="left")
    fig.text(0.09, -0.10,
             "\u2605 passes family-wise permutation test (p \u2264 0.05)",
             color=GREEN, fontsize=9, va="top", ha="left")
    fig.suptitle("MaSp sequence \u2192 dragline mechanics: regressor benchmark",
                 fontsize=12.5, y=1.05, x=0.09, ha="left", color=INK)
    fig.savefig(out)
    plt.close(fig)


def fig_ceiling(out):
    """Figure 2 — the data ceiling: oracle correlation and variance share."""
    import numpy as np
    import matplotlib.pyplot as plt

    c = _load("benchmark_ceiling_results.json")["noise_floor"]
    oracle = c["oracle"]
    share = c["between_group_share"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.0))
    x = np.arange(len(TARGETS))

    # (a) leave-one-out group-mean oracle ceiling
    w = 0.38
    sp = [oracle["species"][t][0] for t in TARGETS]
    ge = [oracle["genus"][t][0] for t in TARGETS]
    axL.bar(x - w / 2, sp, w, color=BLUE, label="species-mean oracle", zorder=3)
    axL.bar(x + w / 2, ge, w, color=ORANGE, label="genus-mean oracle", zorder=3)
    axL.set_title("(a) Ceiling: leave-one-out group-mean oracle", fontsize=11,
                  loc="left", pad=6)
    axL.set_ylabel("Spearman \u03c1 at the individual level", color=INK2)
    axL.set_ylim(0, 0.42)

    # (b) between-group share of rank variance
    w = 0.26
    levels = [("species", BLUE), ("genus", ORANGE), ("family", AQUA)]
    for i, (lv, col) in enumerate(levels):
        vals = [share[lv][t] for t in TARGETS]
        axR.bar(x + (i - 1) * w, vals, w, color=col, label=f"{lv}", zorder=3)
    axR.set_title("(b) Between-group share of rank variance", fontsize=11,
                  loc="left", pad=6)
    axR.set_ylabel("variance share", color=INK2)
    axR.set_ylim(0, 0.82)
    axR.axhspan(0, 0.10, color=RED, alpha=0.06, zorder=0)
    axR.text(0.01, 0.105, "shaded: family share < 0.10", color=RED,
             fontsize=7.5, ha="left", va="bottom", alpha=0.8,
             transform=axR.get_yaxis_transform())

    for ax in (axL, axR):
        ax.set_xticks(x)
        ax.set_xticklabels([TLABEL[t] for t in TARGETS])
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for spn in ("top", "right"):
            ax.spines[spn].set_visible(False)
        leg = ax.legend(frameon=False, fontsize=9, loc="upper right")
        for txt in leg.get_texts():
            txt.set_color(INK)
    fig.suptitle("Why the scores are modest: a data ceiling, not a model limit",
                 fontsize=12.5, y=1.02, x=0.065, ha="left", color=INK)
    fig.savefig(out)
    plt.close(fig)


def fig_llm(out):
    """Figure 3 — LLM reasoning vs the regressor on the two signal-bearing
    targets (toughness, strain), species-mean labels, family-held-out CV."""
    import numpy as np
    import matplotlib.pyplot as plt

    s = _load("llm_species_scores_2sample.json")
    null95 = float(np.percentile(
        _load("species_model_results_family_spmean_esm35M.json")["null_max_rho"], 95))
    rows = [
        ("LLM seq_only", "llm_seq_only", NULL),
        ("LLM tools", "llm_tools", BLUE),
        ("LLM tools_model", "llm_tools_model", BLUE),
        ("LLM taxonomy*", "llm_taxonomy", NULL),
        ("comp (MaSp)", "species_model[comp_masp]", AQUA),
        ("tools (MaSp)", "species_model[tools_masp]", AQUA),
        ("ESM-2 35M", "species_model[esm_masp]", ORANGE),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, t in zip(axes, ["toughness", "strain"]):
        rhos, los, his, cols = [], [], [], []
        for _, key, col in rows:
            v = s[f"{key}|{t}"]
            rhos.append(v["rho_family_folds"])
            los.append(v["rho_family_folds"] - v["rho_ci95"][0])
            his.append(v["rho_ci95"][1] - v["rho_family_folds"])
            cols.append(col)
        ax.barh(y, rhos, color=cols, height=0.66, zorder=3)
        ax.errorbar(rhos, y, xerr=[los, his], fmt="none", ecolor=INK2,
                    elinewidth=1.0, capsize=2.5, zorder=4)
        ax.axvline(null95, ls=(0, (4, 2)), color=NULL, lw=1.1, zorder=2)
        ax.axvline(0, color=BASELINE, lw=0.8, zorder=2)
        ax.set_title(TLABEL[t], fontsize=11, pad=6)
        ax.set_xlim(-0.12, 0.47)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for spn in ("top", "right", "left"):
            ax.spines[spn].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows])
    # divider between LLM block and regressor block
    for ax in axes:
        ax.axhline(2.5, color=GRID, lw=1.0, zorder=1)
    axes[1].text(null95, len(rows) - 0.3, f"  null 95% = +{null95:.2f}",
                 color=NULL, fontsize=8.5, va="bottom", ha="left")
    fig.supxlabel("within-fold Spearman \u03c1  (family-held-out CV, species-mean labels)",
                  y=-0.03, color=INK2, fontsize=10)
    fig.suptitle("Prompted LLM reasoning does not reach the regressor bar",
                 fontsize=12.5, y=1.03, x=0.065, ha="left", color=INK)
    fig.text(0.065, -0.07,
             "LLM seq_only / tools are 2-sample averages;  "
             "* taxonomy is a clade/memorization probe, not sequence\u2192mechanics",
             color=INK2, fontsize=8, va="top", ha="left")
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true",
                    help="check inputs load/parse without rendering")
    args = ap.parse_args()

    inputs = ["species_model_results_family_spmean_esm35M.json",
              "species_model_results_family_spmean_esm650M.json",
              "benchmark_ceiling_results.json",
              "llm_species_scores_2sample.json"]
    missing = [f for f in inputs if not os.path.exists(os.path.join(HERE, f))]
    if missing:
        print("MISSING input files:", ", ".join(missing))
        return 1
    for f in inputs:
        _load(f)  # parse check
    print(f"inputs OK: {len(inputs)} result files parse")

    if args.self_test:
        # sanity: the headline cell is present and in range
        d = _load("species_model_results_family_spmean_esm35M.json")
        r = d["results"]["esm_masp"]["toughness"]["rho"]
        assert 0.2 < r < 0.45, f"unexpected ESM toughness rho {r}"
        print(f"self-test PASS (ESM-2 35M toughness \u03c1 = {r:+.3f})")
        return 0

    os.makedirs(FIGDIR, exist_ok=True)
    _style()
    fig_main(os.path.join(FIGDIR, "fig1_regressor_benchmark.png"))
    fig_ceiling(os.path.join(FIGDIR, "fig2_data_ceiling.png"))
    fig_llm(os.path.join(FIGDIR, "fig3_llm_vs_regressor.png"))
    print("wrote 3 figures to", FIGDIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
