#!/usr/bin/env python3
"""Rank-average ensembles of the species-mean family-CV predictors.

On toughness, three near-independent representations sit at similar strength
(ESM-2 35M +0.33, MaSp composition +0.27, MaSp tool features +0.27). An
UNWEIGHTED rank average needs no fitted weights, so it introduces no leakage:
nothing is estimated from the out-of-fold predictions it combines.

Reads the committed out-of-fold predictions written by species_model.py and
scores every single model and every candidate ensemble through the SAME
function used for the ESM bars and the GRPO student (llm_species_eval.cv_score),
so the numbers are directly comparable. Single-model scores are printed first as
a CONTROL: they must reproduce species_model.py's published values, otherwise the
ensemble numbers from this path mean nothing.

    python3 ensemble_stack.py                 # self-test on synthetic data
    python3 ensemble_stack.py --oof <csv>     # real run
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from llm_species_eval import family_folds, score as cv_score
from species_model import load_idv_grouped

TARGETS = ["strength", "toughness", "E", "strain"]
BASE = ["esm_masp", "comp_masp", "tools_masp", "comp_all", "tools_masp_gbm"]


def rank_avg(df, target, models):
    """Unweighted mean of within-cohort ranks. No parameters are fit."""
    cols = [f"pred_{target}__{m}" for m in models]
    R = np.column_stack([rankdata(df[c].to_numpy(float)) for c in cols])
    return R.mean(axis=1)


def score_vec(pred, y, z, folds, fams, reps=500):
    r = cv_score(np.asarray(pred, float), y, z, folds, fams, reps=reps)
    return (r["rho_family_folds"], r["rho_ci95"], r["partial_given_n_seqs"])


def run(oof_path, data_path, reps=500):
    oof = pd.read_csv(oof_path)
    df = load_idv_grouped(data_path)
    oof = oof.set_index(oof.idv.astype(str)).loc[df.idv.astype(str)].reset_index(drop=True)
    folds = family_folds(df)
    fams = df.family.values
    z = np.array([np.log(max(1, sum(1 for s in ss if s))) for ss in df.seqs])

    out = {"oof": oof_path, "n": len(df), "control_single_models": {}, "ensembles": {}}
    for t in TARGETS:
        y = df[t].to_numpy(float)
        print(f"\n=== {t} " + "=" * 52)
        print(f"  {'predictor':<34}{'rho':>8}{'CI95':>18}{'partial':>9}")
        singles = {}
        for m in BASE:
            rho, ci, pp = score_vec(oof[f"pred_{t}__{m}"].to_numpy(float), y, z, folds, fams, reps)
            singles[m] = dict(rho=round(rho, 3), ci95=[round(c, 3) for c in ci],
                              partial=round(pp, 3))
            print(f"  {m:<34}{rho:>+8.3f}{f'[{ci[0]:+.2f},{ci[1]:+.2f}]':>18}{pp:>+9.3f}")
        out["control_single_models"][t] = singles

        combos = [("esm_masp", "comp_masp"), ("esm_masp", "tools_masp"),
                  ("comp_masp", "tools_masp"),
                  ("esm_masp", "comp_masp", "tools_masp"),
                  ("esm_masp", "comp_masp", "tools_masp", "tools_masp_gbm")]
        ens = {}
        for c in combos:
            rho, ci, pp = score_vec(rank_avg(oof, t, list(c)), y, z, folds, fams, reps)
            name = "+".join(m.replace("_masp", "").replace("_all", "*") for m in c)
            ens[name] = dict(models=list(c), rho=round(rho, 3),
                             ci95=[round(x, 3) for x in ci], partial=round(pp, 3))
            best = max(singles[m]["rho"] for m in c)
            print(f"  {'ENS ' + name:<34}{rho:>+8.3f}{f'[{ci[0]:+.2f},{ci[1]:+.2f}]':>18}"
                  f"{pp:>+9.3f}   vs best member {best:+.3f} -> {rho - best:+.3f}")
        out["ensembles"][t] = ens
    return out


def self_test():
    rng = np.random.default_rng(0)
    n = 120
    y = rng.normal(size=n)
    a, b = y + rng.normal(scale=1.2, size=n), y + rng.normal(scale=1.2, size=n)
    df = pd.DataFrame({"pred_x__m1": a, "pred_x__m2": b})
    ra = rank_avg(df, "x", ["m1", "m2"])
    from scipy.stats import spearmanr
    s_single = max(abs(spearmanr(a, y)[0]), abs(spearmanr(b, y)[0]))
    s_ens = abs(spearmanr(ra, y)[0])
    assert s_ens > s_single, "averaging two noisy views of y should beat either"
    assert len(ra) == n and np.all(np.isfinite(ra))
    print(f"ensemble_stack self-test PASS (rank-avg {s_ens:.3f} > best single {s_single:.3f})")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", help="species_model *_oof.csv; omit for self-test")
    ap.add_argument("--data-path", default="sp_labels.parquet")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--out", default="ensemble_results.json")
    a = ap.parse_args()
    if not a.oof:
        self_test()
        return
    res = run(a.oof, a.data_path, a.reps)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
