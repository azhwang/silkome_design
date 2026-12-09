"""Shortcut-controlled baselines on simulated protein unfolding force (BSDB).

Peptide option 3 ("quick track"): before asking whether a model can predict
*measured* unfolding forces, check what the simulated BSDB forces reward.
Same protocol as the silk benchmark (`silk_regressor.py`): cluster-grouped
CV ridge baselines, scored by Spearman and by partial Spearman given chain
length, so a model gets no credit for re-discovering "longer chain".

Data: the PRESTO-protein-force release of BSDB (Hugging Face
lamm-mit/PRESTO-protein-force, train/test parquet). Not redistributed here.

    python3 unfolding_force_benchmark.py                      # synthetic demo
    python3 unfolding_force_benchmark.py --data-dir <dir with train.parquet>
    python3 unfolding_force_benchmark.py --data-dir <dir> --esm-model esm2_t12_35M_UR50D
    python3 unfolding_force_benchmark.py --data-dir <dir> --measured \
        --embeddings unfolding_force_results_emb.npz   # score vs. measured AFM forces

Cleaning (reported, not hidden):
- rows with Fmax_pN == 0 are dropped: their Dmax is ~21 A on almost all of
  them, which reads as a failed/aborted pull, not a zero-force protein;
- rows with empty sequences are dropped;
- duplicate sequences are averaged (BSDB lists several chains/entries per
  sequence);
- test.parquet is reported for overlap with train and otherwise not used:
  the CV here replaces it.
"""

import argparse
import os

import numpy as np
import pandas as pd

import silk_regressor as sr

TARGET = "Fmax_pN"

# Measured single-molecule AFM unfolding forces (pN), whole-domain N-to-C
# pulls, from Sikora, Sulkowska & Cieplak 2009, PLoS Comput Biol 5:e1000547
# (PMC2759523), last table. Dropped: fragment constructs (GFP sub-domains),
# a linkage variant (K48 ubiquitin), and duplicates. Several PDB entries of
# one protein share a measured value; they are averaged per protein below.
# Pulling speeds differ (300-3000 nm/s), which this small set cannot control.
MEASURED = [
    ("1tit", 204, "I27"), ("1nct", 210, "I54-59"), ("1g1c", 127, "I5 titin"),
    ("1b6i", 64, "T4 lysozyme"), ("1aj3", 68, "spectrin R16"), ("1dqv", 60, "C2A"),
    ("1rsy", 60, "C2A"), ("1byn", 60, "C2A"), ("1bni", 70, "barnase"), ("1bnr", 70, "barnase"),
    ("1bny", 70, "barnase"), ("1hz6", 152, "protein L"), ("1hz5", 152, "protein L"),
    ("2ptl", 152, "protein L"), ("1ubq", 230, "ubiquitin"), ("1emb", 104, "GFP"),
    ("1fnf", 75, "FNIII-10"), ("1ttf", 75, "FNIII-10"), ("1ttg", 75, "FNIII-10"),
    ("1oww", 220, "FNIII-1"), ("1ten", 135, "TNfn3"), ("1pga", 190, "protein G"),
    ("1gb1", 190, "protein G"), ("1aoh", 480, "cohesin c7A"), ("1g1k", 425, "cohesin c1C"),
    ("1anu", 214, "cohesin c2A"), ("1qjo", 15, "E2lip3"),
]


def load_presto(data_dir):
    train = pd.read_parquet(os.path.join(data_dir, "train.parquet"))
    info = {"rows": len(train)}
    d = train.dropna(subset=["Sequence", TARGET])
    d = d[d["Sequence"].str.len() > 0]
    info["dropped_zero_force"] = int((d[TARGET] == 0).sum())
    d = d[d[TARGET] > 0]
    df = d.groupby("Sequence", as_index=False)[TARGET].mean().rename(columns={"Sequence": "seq"})
    info["unique_sequences"] = len(df)
    test_path = os.path.join(data_dir, "test.parquet")
    if os.path.exists(test_path):
        test = pd.read_parquet(test_path).dropna(subset=["Sequence"])
        ts = set(test["Sequence"])
        info["test_unique"] = len(ts)
        info["test_in_train"] = len(ts & set(train["Sequence"]))
    return df, info


def measured_eval(data_dir, emb_cache, esm_model="esm2_t12_35M_UR50D", threshold=0.5, out="unfolding_force_measured_eval.csv"):
    """Train on BSDB minus the measured proteins' similarity clusters; score vs. AFM."""
    from scipy.stats import spearmanr
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    raw = pd.concat([pd.read_parquet(os.path.join(data_dir, f)) for f in ("train.parquet", "test.parquet")])
    raw["pdb"] = raw.PDB_ID.str.lower()
    m = pd.DataFrame(MEASURED, columns=["pdb", "F_exp_pN", "protein"]).merge(
        raw[["pdb", "Sequence", TARGET]], on="pdb").dropna(subset=["Sequence"])
    prot = m.groupby("protein").agg(F_exp=("F_exp_pN", "first"), F_sim=(TARGET, "mean"),
                                    seqs=("Sequence", lambda s: sorted(set(s)))).reset_index()
    tr, _ = load_presto(data_dir)
    test_seqs = sorted({s for ss in prot.seqs for s in ss})
    allseq = tr.seq.tolist() + [s for s in test_seqs if s not in set(tr.seq)]
    cl = dict(zip(allseq, sr.kmer_clusters(allseq, threshold=threshold)))
    held = {cl[s] for s in test_seqs}
    keep = tr[[cl[s] not in held for s in tr.seq]]
    print(f"{len(prot)} measured proteins; training on {len(keep)}/{len(tr)} BSDB sequences "
          f"outside their {len(held)} clusters (3-mer cosine >= {threshold})")

    z = np.load(emb_cache, allow_pickle=True)
    E = dict(zip(z["seqs"], z["emb"]))
    miss = [s for s in test_seqs if s not in E]
    if miss:
        E.update(zip(miss, sr.esm_embeddings(miss, esm_model, cache_path=emb_cache + ".measured.npz")))

    def feats(name, seqs):
        if name == "esm+len":
            return np.array([np.r_[E[s], np.log10(len(s))] for s in seqs])
        return np.array([sr.HANDCRAFTED[name](s) for s in seqs])

    y = prot.F_exp.to_numpy(float)
    L = np.array([np.mean([len(s) for s in ss]) for ss in prot.seqs])
    preds = {"BSDB simulation": prot.F_sim.to_numpy(float), "length": L}
    for name in ["comp", "dipep", "esm+len"]:
        Xtr = feats(name, keep.seq)
        sc = StandardScaler().fit(Xtr)
        mdl = RidgeCV(alphas=sr.ALPHAS).fit(sc.transform(Xtr), keep[TARGET].to_numpy())
        preds[name] = np.array([mdl.predict(sc.transform(feats(name, ss))).mean() for ss in prot.seqs])
    print(f"\n{'predictor':<18}{'rho vs measured [95% CI]':>28}{'partial|len':>13}")
    for k, p in preds.items():
        lo, hi = sr.bootstrap_ci(lambda i: spearmanr(p[i], y[i])[0], len(y))
        print(f"{k:<18}{spearmanr(p, y)[0]:>+10.2f} [{lo:+.2f},{hi:+.2f}]{sr.partial_rho(p, y, L):>+15.2f}")
    prot.drop(columns="seqs").assign(**{f"pred_{k}": v for k, v in preds.items()}).to_csv(out, index=False)
    print("wrote", out)


def synthetic(n=400, seed=0):
    """Force grows with length plus a beta-rich signal independent of length."""
    rng = np.random.default_rng(seed)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    seqs, y = [], []
    for _ in range(n):
        L = int(rng.integers(40, 250))
        beta = rng.uniform(0, 0.4)
        p = np.ones(20) / 20 * (1 - beta)
        for c in "VIY":
            p[aa.index(c)] += beta / 3
        s = "".join(rng.choice(aa, L, p=p / p.sum()))
        seqs.append(s)
        y.append(0.8 * L + 600 * beta + rng.normal(0, 30))
    return pd.DataFrame({"seq": seqs, TARGET: y})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir")
    ap.add_argument("--out", default="unfolding_force_results")
    ap.add_argument("--features", default="length,comp,dipep,biotools")
    ap.add_argument("--esm-model")
    ap.add_argument("--embeddings", help="npz cache path for ESM embeddings")
    ap.add_argument("--cluster-threshold", type=float, default=0.9,
                    help="3-mer cosine for CV clusters; lower = stricter homology control")
    ap.add_argument("--measured", action="store_true",
                    help="score BSDB-trained models against measured AFM forces (needs --embeddings)")
    ap.add_argument("--max-len", type=int, default=0,
                    help="optional length cap (0 = none)")
    args = ap.parse_args()

    if args.measured:
        measured_eval(args.data_dir, args.embeddings)
        return
    if args.data_dir:
        df, info = load_presto(args.data_dir)
        print("Loaded:", info)
        out = args.out
    else:
        import tempfile
        df, info = synthetic(), {"synthetic": True}
        out = os.path.join(tempfile.gettempdir(), "unfolding_force_selftest")
        print("No --data-dir: running the synthetic self-test.")
    if args.max_len:
        df = df[df.seq.str.len() <= args.max_len]

    fsets = [f for f in args.features.split(",") if f]
    res = sr.run(df, fsets, out, esm_model=args.esm_model, embeddings=args.embeddings,
                 cluster_threshold=args.cluster_threshold, targets=[TARGET])
    if not args.data_dir:
        checks = [
            ("length tracks force (shortcut is real)", res["length"][TARGET]["rho"] > 0.3),
            ("length has ~no signal beyond length",
             abs(res["length"][TARGET]["partial_rho_given_length"]) < 0.2),
            ("composition finds the beta-rich signal",
             res["comp"][TARGET]["partial_rho_given_length"] > 0.5),
        ]
        print()
        for name, ok in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


if __name__ == "__main__":
    main()
