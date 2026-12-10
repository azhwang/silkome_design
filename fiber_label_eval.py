"""
Score fiber-label OOF predictions without the grouped-CV mean-shift artifact
============================================================================

Fiber labels (d5ma00154d2_suppl.csv `pre_*`) are one value per species,
shared by every protein of that species, so CV must hold out whole species.
Pooling out-of-fold predictions across folds then manufactures a negative
correlation: each held-out species' label is missing from its fold's training
mean, so predictions shift away from it. On the real data, length-only, which
has ~0 correlation with any fiber label, scored pooled rho = -0.35 on fiber
strength.

This scores instead:
  * seq level:     Spearman inside each test fold, averaged over folds
  * species level: same, after averaging predictions per species (one
                   fiber measurement per species is the real unit)
with a species-cluster bootstrap 95% CI.

Usage:
  python3 fiber_label_eval.py silk_tool_model_results_fiber_oof.csv
  python3 fiber_label_eval.py            # synthetic self-test
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

FIBER_TARGETS = ["fiber_strength", "fiber_toughness", "fiber_E", "fiber_strain"]


def within_fold_rho(df, target, model, level):
    vals = []
    for _, f in df.groupby("fold"):
        if level == "species":
            f = f.groupby("cluster")[[target, f"pred_{target}__{model}"]].mean()
        if len(f) > 3:
            vals.append(spearmanr(f[target], f[f"pred_{target}__{model}"])[0])
    return float(np.nanmean(vals))


def evaluate(oof, targets, folds=5, reps=200, seed=0):
    """oof: columns cluster (species), <target>, pred_<target>__<model>. Folds
    are recomputed with the same deterministic GroupKFold the models used."""
    oof = oof.copy()
    g = oof.cluster.to_numpy()
    oof["fold"] = 0
    for k, (_, te) in enumerate(GroupKFold(n_splits=folds).split(oof, groups=g)):
        oof.iloc[te, oof.columns.get_loc("fold")] = k
    models = sorted({c.split("__")[1] for c in oof.columns if "__" in c})
    rng = np.random.default_rng(seed)
    species = np.unique(g)
    idx = {s: np.where(g == s)[0] for s in species}
    res = {}
    print(f"{'model':<15}{'target':<17}{'seq-level within-fold rho':>28}{'species-level within-fold rho':>32}")
    for t in targets:
        for m in models:
            row = {}
            for level in ("seq", "species"):
                point, boot = within_fold_rho(oof, t, m, level), []
                for _ in range(reps):
                    pick = rng.choice(species, len(species))
                    b = oof.iloc[np.concatenate([idx[s] for s in pick])].copy()
                    b["cluster"] = np.repeat(np.arange(len(pick)), [len(idx[s]) for s in pick])
                    boot.append(within_fold_rho(b, t, m, level))
                row[level] = {"rho": point, "ci95": [float(x) for x in np.nanpercentile(boot, [2.5, 97.5])]}
            res[f"{m}|{t}"] = row
            print(f"{m:<15}{t:<17}" + "".join(
                f"{row[l]['rho']:+12.2f} [{row[l]['ci95'][0]:+.2f},{row[l]['ci95'][1]:+.2f}]   " for l in ("seq", "species")))
    return res


def _synthetic(n_species=120, seed=0):
    """Species-level label; 'signal' predictions track it, 'null' ones do not."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_species):
        y = rng.normal()
        for _ in range(rng.integers(1, 8)):
            rows.append({"cluster": s, "fiber_strength": y,
                         "pred_fiber_strength__signal": y + rng.normal(0, 0.7),
                         "pred_fiber_strength__null": rng.normal()})
    return pd.DataFrame(rows)


def main():
    if len(sys.argv) > 1:
        res = evaluate(pd.read_csv(sys.argv[1]), FIBER_TARGETS)
        out = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1].replace("_oof.csv", "_within_fold.json")
        json.dump(res, open(out, "w"), indent=1)
        print(f"wrote {out}")
        return
    print("No OOF file: synthetic self-test\n")
    res = evaluate(_synthetic(), ["fiber_strength"], reps=100)
    checks = [("signal model scores clearly positive at species level",
               res["signal|fiber_strength"]["species"]["rho"] > 0.5),
              ("null model scores ~0 (no manufactured negative rho)",
               abs(res["null|fiber_strength"]["species"]["rho"]) < 0.15)]
    print()
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
