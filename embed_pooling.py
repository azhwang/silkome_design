#!/usr/bin/env python3
"""Do the ESM-2 per-individual POOLING choices matter?

species_model.py aggregates an individual's MaSp sequence embeddings with one
arbitrary statistic: a length-weighted mean. Silk mechanics are driven by the
spidroins actually spun, so a mean over every recovered MaSp sequence may dilute
the dominant one. This scores alternative poolings of the SAME embeddings, so it
is a different view of one representation rather than another correlated feature
family (which `ensemble_stack.py` showed buys nothing).

Variants, all hstacked with the same [log n_seqs, log10 len mean/max] base that
species_model uses, and scored through species_model.run -> identical RidgeCV,
group folds, within-fold Spearman, bootstrap CI and family-wise permutation test:

  lenwmean  length-weighted mean over MaSp sequences (species_model's baseline;
            must reproduce its esm_masp number -- this is the control)
  mean      unweighted mean
  longest   the single longest MaSp sequence
  top2      mean of the two longest
  maxpool   element-wise max over sequences
  meanmax   concat(unweighted mean, element-wise max)
  bytype    concat(mean over MaSp1-like, mean over MaSp2-like) -- separates the
            two spidroins whose ratio carries the textbook toughness signal

    python3 embed_pooling.py                       # self-test, no data needed
    python3 embed_pooling.py --data-path sp_labels.parquet \
        --embeddings esm_masp_esm2_t12_35M_UR50D.npz --cv family
"""
import argparse
import sys

import numpy as np

from species_model import MASP, load_idv_grouped, masp_sequences, run

MASP1_LIKE = {"MaSp1"}
MASP2_LIKE = {"MaSp2", "MaSp2B"}


def _base(allseq):
    L = np.array([len(s) for s in allseq], float)
    return [np.log(len(allseq))], [np.log10(L).mean(), np.log10(L).max()]


def pooled_variants(df, embeddings):
    """Per-individual features for each pooling variant, plus n_seqs."""
    z = np.load(embeddings, allow_pickle=True)
    emb = dict(zip(z["seqs"], z["emb"]))
    missing = [s for s in masp_sequences(df) if s not in emb]
    if missing:
        raise ValueError(f"{len(missing)} sequences missing from {embeddings}")
    dim = len(next(iter(emb.values())))

    names = ["lenwmean", "mean", "longest", "top2", "maxpool", "meanmax", "bytype"]
    R = {k: [] for k in names}
    R["_base"] = []
    for seqs, cats in zip(df.seqs, df.cats):
        pairs = [(s, c) for s, c in zip(seqs, cats) if s]
        allseq = [s for s, _ in pairs]
        masp_pairs = [(s, c) for s, c in pairs if c in MASP] or [(s, None) for s in allseq]
        masp = [s for s, _ in masp_pairs]
        Lm = np.array([len(s) for s in masp], float)
        E = np.stack([emb[s] for s in masp])
        order = np.argsort(-Lm)                      # longest first

        ns, ln = _base(allseq)
        R["_base"].append(ns + ln)
        R["lenwmean"].append(np.average(E, axis=0, weights=Lm))
        R["mean"].append(E.mean(0))
        R["longest"].append(E[order[0]])
        R["top2"].append(E[order[:2]].mean(0))
        R["maxpool"].append(E.max(0))
        R["meanmax"].append(np.concatenate([E.mean(0), E.max(0)]))

        def _grp(members):
            sel = [e for e, (_, c) in zip(E, masp_pairs) if c in members]
            return np.mean(sel, axis=0) if sel else np.zeros(dim)
        R["bytype"].append(np.concatenate([_grp(MASP1_LIKE), _grp(MASP2_LIKE)]))

    base = np.array(R.pop("_base"))
    X = {f"esm_{k}": np.hstack([np.array(v), base]) for k, v in R.items()}
    return X, base[:, 0]


def self_test():
    rng = np.random.default_rng(0)
    dim, n = 6, 4
    seqs = ["A" * 10, "C" * 40, "D" * 20]
    emb = {s: rng.normal(size=dim) for s in seqs}
    np.savez("/tmp/_ep_test.npz", seqs=np.array(list(emb)), emb=np.stack(list(emb.values())))

    import pandas as pd
    df = pd.DataFrame({"idv": [f"i{i}" for i in range(n)],
                       "seqs": [seqs, seqs[:2], [seqs[1]], seqs],
                       "cats": [["MaSp1", "MaSp2", "MaSp1"], ["MaSp1", "MaSp2"],
                                ["MaSp2"], ["MaSp1", "MaSp2", "MaSp2B"]]})
    X, ns = pooled_variants(df, "/tmp/_ep_test.npz")
    assert set(X) == {f"esm_{k}" for k in
                      ["lenwmean", "mean", "longest", "top2", "maxpool", "meanmax", "bytype"]}
    assert X["esm_mean"].shape == (n, dim + 3), X["esm_mean"].shape
    assert X["esm_meanmax"].shape == (n, 2 * dim + 3)
    assert X["esm_bytype"].shape == (n, 2 * dim + 3)
    # the longest sequence of individual 0 is seqs[1]
    assert np.allclose(X["esm_longest"][0, :dim], emb[seqs[1]])
    # a single-sequence individual: every mean-like pooling collapses to it
    assert np.allclose(X["esm_mean"][2, :dim], emb[seqs[1]])
    assert np.allclose(X["esm_lenwmean"][2, :dim], emb[seqs[1]])
    # weighting must actually differ from the plain mean when lengths differ
    assert not np.allclose(X["esm_mean"][0, :dim], X["esm_lenwmean"][0, :dim])
    print(f"embed_pooling self-test PASS ({len(X)} variants, dim {dim} -> "
          f"{X['esm_meanmax'].shape[1]} cols for meanmax)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path")
    ap.add_argument("--embeddings")
    ap.add_argument("--cv", choices=["genus", "family", "individual"], default="family")
    ap.add_argument("--out", default="embed_pooling_results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--permutations", type=int, default=300)
    a = ap.parse_args()
    if not (a.data_path and a.embeddings):
        self_test()
        return
    df = load_idv_grouped(a.data_path)
    X, ns = pooled_variants(df, a.embeddings)
    print(f"{len(X)} pooling variants over {len(df)} individuals", file=sys.stderr)
    run(df, f"{a.out}_{a.cv}", cv=a.cv, folds=a.folds, repeats=a.repeats,
        n_perm=a.permutations, X=X, n_seqs=ns)


if __name__ == "__main__":
    main()
