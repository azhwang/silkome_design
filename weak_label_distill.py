#!/usr/bin/env python3
"""Does the weakly-labelled per-chain set add anything to the species model?

Every other lever tried (stacking, pooling, embedding size) only re-slices the
same 270 measured individuals. The d1 per-chain set (1,726 sequences with
force-extension-derived strength/toughness) is extra DATA the species model
currently ignores, so it is the one remaining option that adds information.

Weak-label distillation, CPU-sized: fit ESM-2 -> per-chain property on d1, apply
that model to every MaSp sequence of each measured individual, pool the
per-sequence predictions, and use them as features for the species benchmark.

Leakage: d1's labels are per-chain, force-extension-derived (probably simulated)
properties -- a DIFFERENT quantity from the measured species-mean fiber labels
this benchmark scores against. Some d1 sequences do occur in the 270
individuals' transcriptomes, but no evaluation label is involved in fitting the
weak heads, so the target is never seen. The caveat to watch is the opposite
one: d1 per-chain toughness is ~entirely chain length, so the distilled feature
may be a length proxy -- which is why every cell carries species_model's
[log n_seqs, log10 len mean/max] base block and the partial-given-n_seqs column.

    python3 weak_label_distill.py                       # self-test, no data
    python3 weak_label_distill.py --data-path sp_labels.parquet \
        --embeddings esm_masp_esm2_t12_35M_UR50D.npz --d1 d5ma00154d1_suppl.csv
"""
import argparse
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

from species_model import MASP, _model, load_idv_grouped, masp_sequences, run

WEAK_TARGETS = ["strength", "log10_toughness"]


def fit_weak_heads(d1_path, d1_emb_path, seed=0, folds=5):
    """Fit ESM -> per-chain property on d1. Returns {target: fitted model} and the
    cross-validated rho of each head, so a head that learned nothing is visible."""
    from silk_regressor import load_dataset
    d1 = load_dataset(d1_path)
    z = np.load(d1_emb_path, allow_pickle=True)
    emb = dict(zip(z["seqs"], z["emb"]))
    seqs = d1["seq"].astype(str).tolist()
    missing = [s for s in seqs if s not in emb]
    if missing:
        raise ValueError(f"{len(missing)} d1 sequences missing from {d1_emb_path}")
    X = np.stack([emb[s] for s in seqs])

    heads, quality = {}, {}
    for t in WEAK_TARGETS:
        y = d1[t].to_numpy(float)
        ok = np.isfinite(y)
        oof = np.full(len(y), np.nan)
        for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X[ok]):
            m = _model("ridge", seed).fit(X[ok][tr], y[ok][tr])
            oof[np.flatnonzero(ok)[te]] = m.predict(X[ok][te])
        quality[t] = float(spearmanr(oof[ok], y[ok])[0])
        heads[t] = _model("ridge", seed).fit(X[ok], y[ok])
    return heads, quality


def distilled_features(df, embeddings, heads):
    """Per-individual pooled predictions of the weak heads over its MaSp sequences."""
    z = np.load(embeddings, allow_pickle=True)
    emb = dict(zip(z["seqs"], z["emb"]))
    missing = [s for s in masp_sequences(df) if s not in emb]
    if missing:
        raise ValueError(f"{len(missing)} sequences missing from {embeddings}")

    esm, weak, base = [], [], []
    for seqs, cats in zip(df.seqs, df.cats):
        pairs = [(s, c) for s, c in zip(seqs, cats) if s]
        allseq = [s for s, _ in pairs]
        masp = [s for s, c in pairs if c in MASP] or allseq
        Lm = np.array([len(s) for s in masp], float)
        L = np.array([len(s) for s in allseq], float)
        E = np.stack([emb[s] for s in masp])
        esm.append(np.average(E, axis=0, weights=Lm))
        row = []
        for t in WEAK_TARGETS:                       # pool each head's predictions
            p = heads[t].predict(E)
            row += [float(np.average(p, weights=Lm)), float(p.max()), float(p.min())]
        weak.append(row)
        base.append([np.log(len(allseq)), np.log10(L).mean(), np.log10(L).max()])

    esm, weak, base = np.array(esm), np.array(weak), np.array(base)
    X = {"weak_only": np.hstack([weak, base]),
         "esm": np.hstack([esm, base]),
         "esm+weak": np.hstack([esm, weak, base])}
    return X, base[:, 0]


def self_test():
    rng = np.random.default_rng(0)
    dim = 8
    seqs = ["A" * 20, "C" * 50, "D" * 30]
    emb = {s: rng.normal(size=dim) for s in seqs}
    np.savez("/tmp/_wl_emb.npz", seqs=np.array(list(emb)), emb=np.stack(list(emb.values())))

    class _Head:                       # stand-in for a fitted ridge
        def predict(self, X):
            return X[:, 0] * 2.0
    heads = {t: _Head() for t in WEAK_TARGETS}

    import pandas as pd
    df = pd.DataFrame({"idv": ["a", "b"], "seqs": [seqs, [seqs[1]]],
                       "cats": [["MaSp1", "MaSp2", "MaSp1"], ["MaSp2"]]})
    X, ns = distilled_features(df, "/tmp/_wl_emb.npz", heads)
    assert set(X) == {"weak_only", "esm", "esm+weak"}
    assert X["weak_only"].shape == (2, 3 * len(WEAK_TARGETS) + 3)
    assert X["esm"].shape == (2, dim + 3)
    assert X["esm+weak"].shape[1] == X["esm"].shape[1] + 3 * len(WEAK_TARGETS)
    # single-sequence individual: pooled mean == max == min == that prediction
    want = emb[seqs[1]][0] * 2.0
    assert np.allclose(X["weak_only"][1, :3], [want, want, want])
    assert np.allclose(ns, [np.log(3), np.log(1)])
    print(f"weak_label_distill self-test PASS ({X['esm+weak'].shape[1]} cols for esm+weak)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path")
    ap.add_argument("--embeddings", help="MaSp ESM npz (species benchmark)")
    ap.add_argument("--d1", help="d5ma00154d1_suppl.csv")
    ap.add_argument("--d1-embeddings", default="esm_d1_esm2_t12_35M_UR50D.npz")
    ap.add_argument("--cv", choices=["genus", "family"], default="family")
    ap.add_argument("--out", default="weak_distill_results")
    ap.add_argument("--permutations", type=int, default=50)
    a = ap.parse_args()
    if not (a.data_path and a.embeddings and a.d1):
        self_test()
        return
    heads, quality = fit_weak_heads(a.d1, a.d1_embeddings)
    print("weak head quality (5-fold CV on d1, rho): "
          + ", ".join(f"{t} {q:+.3f}" for t, q in quality.items()), file=sys.stderr)
    df = load_idv_grouped(a.data_path)
    X, ns = distilled_features(df, a.embeddings, heads)
    run(df, f"{a.out}_{a.cv}", cv=a.cv, folds=5, repeats=5,
        n_perm=a.permutations, X=X, n_seqs=ns)


if __name__ == "__main__":
    main()
