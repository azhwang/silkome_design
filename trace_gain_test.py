"""Is the LLM's tools gain real? Replication, test-retest and permutation
tests for species_trace_generation.py output.

Given trace JSONLs that hold >= 1 sample per (individual, condition):

  1. per-sample scores   within-fold rho (species_model family folds) of each
                         sample on its own: does the gain replicate in fresh
                         completions?
  2. test-retest         Spearman between two samples' predictions for the
                         same individual and condition: how much of a
                         prediction is the individual, how much the draw.
  3. averaged scores     rho of the per-individual mean over samples.
  4. paired gap test     H0: condition a and b predict equally well. Per
                         individual, the two conditions' predictions
                         (percentile-ranked within condition) are swapped
                         with p = 1/2; p-value of the observed gap in
                         within-fold rho, per target and family-wise (max
                         |gap| over targets).
  5. family-wise null    H0: no prediction tracks the labels. Labels permuted
                         across individuals; p of each cell against the max
                         rho over all conditions x targets.

Usage:
  python3 trace_gain_test.py                                   # synthetic self-test
  python3 trace_gain_test.py species_traces.jsonl species_traces_rep1.jsonl
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from llm_species_eval import family_folds
from species_model import load_idv_grouped, within_fold

TARGETS = ["strength", "toughness", "E", "strain"]


def load(paths):
    recs = [json.loads(l) for p in paths for l in open(p)]
    return pd.DataFrame([dict(idv=str(r["idv"]), condition=r["condition"], sample=r.get("sample", 0),
                              **r["prediction"]) for r in recs if r.get("prediction")])


def wf(pred, y, fold_id, idx=None):
    return within_fold(np.tile(pred, (fold_id.shape[0], 1)), fold_id, y, idx=idx)


def pct(x):
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    out[ok] = rankdata(x[ok]) / ok.sum()
    return out


def analyze(df, P, a="tools", b="seq_only", n_perm=1000, seed=0):
    df = df.assign(idv=df.idv.astype(str)).reset_index(drop=True)
    fold_id = family_folds(df)
    Y = {t: df[t].values.astype(float) for t in TARGETS}
    rng = np.random.default_rng(seed)
    out = {}

    def mat(cond, sample=None):
        g = P[P.condition == cond]
        if sample is not None:
            g = g[g["sample"] == sample]
        return g.groupby("idv")[TARGETS].mean().reindex(df.idv)

    conds = sorted(P.condition.unique())
    samples = sorted(P["sample"].unique())

    print("1. per-sample within-fold rho (family folds)")
    out["per_sample"] = {}
    for c in conds:
        for s in samples:
            m = mat(c, s)
            if m.notna().all(axis=1).sum() < 20:
                continue
            row = {t: wf(m[t].values, Y[t], fold_id, np.where(m[t].notna())[0]) for t in TARGETS}
            out["per_sample"][f"{c}#{s}"] = row
            print(f"   {c:12} sample {s}: " + "  ".join(f"{t} {v:+.2f}" for t, v in row.items()))

    print("\n2. test-retest Spearman between samples 0 and 1 (same individual, same condition)")
    out["test_retest"] = {}
    for c in conds:
        if not {0, 1} <= set(P[P.condition == c]["sample"]):
            continue
        m0, m1 = mat(c, 0), mat(c, 1)
        row = {t: float(spearmanr(m0[t], m1[t], nan_policy="omit")[0]) for t in TARGETS}
        out["test_retest"][c] = row
        print(f"   {c:12} " + "  ".join(f"{t} {v:+.2f}" for t, v in row.items()))

    print("\n3. averaged over samples: within-fold rho")
    avg = {c: mat(c) for c in conds}
    out["averaged"] = {c: {t: wf(avg[c][t].values, Y[t], fold_id) for t in TARGETS} for c in conds}
    for c in conds:
        print(f"   {c:12} " + "  ".join(f"{t} {v:+.2f}" for t, v in out["averaged"][c].items()))

    print(f"\n4. paired permutation test of the gap {a} - {b} (averaged predictions, {n_perm} permutations)")
    A = {t: pct(avg[a][t].values) for t in TARGETS}
    B = {t: pct(avg[b][t].values) for t in TARGETS}
    obs = {t: wf(A[t], Y[t], fold_id) - wf(B[t], Y[t], fold_id) for t in TARGETS}
    null = np.zeros((n_perm, len(TARGETS)))
    for i in range(n_perm):
        sw = rng.random(len(df)) < 0.5
        for j, t in enumerate(TARGETS):
            pa, pb = np.where(sw, B[t], A[t]), np.where(sw, A[t], B[t])
            null[i, j] = wf(pa, Y[t], fold_id) - wf(pb, Y[t], fold_id)
    maxabs = np.abs(null).max(axis=1)
    out["gap_test"] = {}
    for j, t in enumerate(TARGETS):
        p = (1 + (np.abs(null[:, j]) >= abs(obs[t])).sum()) / (n_perm + 1)
        pfw = (1 + (maxabs >= abs(obs[t])).sum()) / (n_perm + 1)
        out["gap_test"][t] = dict(gap=obs[t], p=float(p), p_familywise=float(pfw),
                                  null_sd=float(null[:, j].std()))
        print(f"   {t:9} gap {obs[t]:+.3f}  null sd {null[:, j].std():.3f}  p {p:.3f}  p(family-wise over targets) {pfw:.3f}")

    print(f"\n5. family-wise label-permutation null over {len(conds)} conditions x {len(TARGETS)} targets "
          f"({n_perm // 2} permutations)")
    cells = {(c, t): avg[c][t].values for c in conds for t in TARGETS}
    obs_c = {k: wf(v, Y[k[1]], fold_id) for k, v in cells.items()}
    mx = []
    for _ in range(n_perm // 2):
        perm = rng.permutation(len(df))
        mx.append(max(wf(v, Y[k[1]][perm], fold_id) for k, v in cells.items()))
    mx = np.array(mx)
    out["familywise"] = {"null_95": float(np.percentile(mx, 95)), "cells": {}}
    print(f"   null max rho: median {np.median(mx):+.2f}, 95th pct {np.percentile(mx, 95):+.2f}")
    for k, v in sorted(obs_c.items(), key=lambda kv: -kv[1]):
        p = (1 + (mx >= v).sum()) / (len(mx) + 1)
        out["familywise"]["cells"][f"{k[0]}|{k[1]}"] = dict(rho=v, p_familywise=float(p))
        if v > 0.08:
            print(f"   {k[0]:12} {k[1]:9} {v:+.2f}  p_familywise {p:.3f}")
    return out


def _synthetic(seed=0):
    rng = np.random.default_rng(seed)
    n = 240
    df = pd.DataFrame(dict(idv=[str(i) for i in range(n)], family=[f"F{i % 12}" for i in range(n)],
                           **{t: rng.normal(size=n) for t in TARGETS}))
    rows = []
    for s in (0, 1):
        for i in range(n):
            # 'tools' tracks toughness (with per-draw noise); 'seq_only' is noise
            rows.append(dict(idv=str(i), condition="tools", sample=s, strength=rng.normal(),
                             toughness=df.toughness[i] + rng.normal(0, 1.5), E=rng.normal(), strain=rng.normal()))
            rows.append(dict(idv=str(i), condition="seq_only", sample=s,
                             **{t: rng.normal() for t in TARGETS}))
    return df, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", nargs="*")
    ap.add_argument("--data-path", default="silkome-full-idv-grouped.parquet")
    ap.add_argument("--a", default="tools")
    ap.add_argument("--b", default="seq_only")
    ap.add_argument("--conditions", nargs="+", help="restrict to these conditions")
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--out", default="trace_gain_test_results.json")
    args = ap.parse_args()

    if args.jsonl:
        P = load(args.jsonl)
        if args.conditions:
            P = P[P.condition.isin(args.conditions)]
        print(f"{len(P)} predictions; samples per condition: "
              f"{P.groupby('condition')['sample'].nunique().to_dict()}\n")
        res = analyze(load_idv_grouped(args.data_path), P, args.a, args.b, args.permutations)
        json.dump(res, open(args.out, "w"), indent=2)
        print(f"\nwrote {args.out}")
        return

    print("No input: synthetic self-test ('tools' tracks toughness, 'seq_only' is noise).\n")
    df, P = _synthetic()
    r = analyze(df, P, n_perm=200)
    checks = [
        ("real gap detected on toughness", r["gap_test"]["toughness"]["p"] < 0.01),
        ("no gap on noise targets", all(r["gap_test"][t]["p"] > 0.01 for t in ("strength", "E", "strain"))),
        ("tools test-retest positive on toughness, ~0 elsewhere",
         r["test_retest"]["tools"]["toughness"] > 0.2 and abs(r["test_retest"]["seq_only"]["E"]) < 0.2),
        ("tools/toughness family-wise significant", r["familywise"]["cells"]["tools|toughness"]["p_familywise"] < 0.05),
        ("averaging samples helps the real signal",
         r["averaged"]["tools"]["toughness"] > max(r["per_sample"]["tools#0"]["toughness"],
                                                   r["per_sample"]["tools#1"]["toughness"]) - 0.02),
    ]
    print()
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
