"""
Per-species fiber-property model
================================

The benchmark target is now fiber-level mechanics: the `pre_*` columns of
d5ma00154d2_suppl.csv, one measured fiber per species (see README, "Fiber-
level labels"). A fiber is spun from several spidroins, so the unit here is
the species: all of a species' sequences are pooled into one feature vector
and the model predicts that species' strength, toughness, Young's modulus E
and strain. One row per species also removes the shared-label problem that
forced within-fold scoring in fiber_label_eval.py.

Species are identified by their label vector (`Pred_Prop`); there is no
species-name column. 449 species, but 349 have a single sequence, so pooling
only matters for the other 100.

Pooled features (per-sequence features from silk_tool_model / silk_regressor):
  n_seqs        log number of sequences — a shortcut: better-studied species
                have more sequences and, here, slightly stronger fibers
  length        mean and max log sequence length
  comp          mean amino-acid composition (length-weighted: the residues a
                species actually has, not one vote per sequence)
  tools         mean and max of the 66 intensive tool features (max catches
                "has at least one GPGXX-rich, MaSp2-like sequence")
  esm           length-weighted mean of ESM-2 embeddings, only if an npz cache
                (seqs, emb) from silk_regressor.py is supplied
Models: ridge on each set (+ n_seqs + length), and gradient-boosted trees on
tools.

Evaluation: 5-fold CV over species, repeated 5 times with different splits.
The primary statistic is Spearman computed INSIDE each test fold, averaged
over folds and repeats. Pooling out-of-fold predictions across folds is
biased negative even with one row per species: with weak features each
fold's predictions sit near its training mean, which is shifted away from
that fold's labels (on the synthetic self-test, pure-noise targets scored
pooled rho -0.15 to -0.23 with CIs excluding 0). Reported per model/target:
  rho              within-fold Spearman, species-bootstrap 95% CI
  partial|n_seqs   within-fold Spearman beyond the n_seqs shortcut
  pooled_rho       pooled out-of-fold Spearman, for reference only
  p_familywise     permutation test against the MAX within-fold rho over
                   every model and target on label-permuted data, so the
                   4 targets x 6-7 models cannot manufacture a
                   "significant" cell by chance

Usage:
  python3 species_model.py                                  # synthetic self-test
  python3 species_model.py --data-path d5ma00154d2_suppl.csv
  python3 species_model.py --data-path d5ma00154d2_suppl.csv --embeddings <esm npz>
"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import bio_tools
from silk_regressor import ALPHAS, AA, partial_rho
from silk_tool_model import tools_rich

TARGETS = {"strength": "pre_strength", "toughness": "pre_toughness", "E": "pre_E", "strain": "pre_strain"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_species(path):
    """One row per species: its unique sequences and its fiber labels."""
    df = pd.read_csv(path, usecols=["seq", "Pred_Prop", *TARGETS.values()])
    df["seq"] = df["seq"].astype(str).str.upper().map(bio_tools._clean)
    df = df[df.seq.str.len() > 0]
    sp = df.groupby("Pred_Prop").agg(seqs=("seq", lambda s: sorted(set(s))),
                                     **{t: (c, "first") for t, c in TARGETS.items()}).reset_index(drop=True)
    return sp


def synthetic_species(n=300, seed=0):
    """Strength is set by the species' mean poly-Ala content; the number of
    sequences is random and unrelated to any label."""
    rng = np.random.default_rng(seed)
    blocks = ["GGAGQGGYGGLGSQGAGRGGLGGQGAG", "GPGGYGPGQQGPGGY", "AAAAAAAAAA", "GSGAGGSGAG"]
    rows = []
    for _ in range(n):
        p_ala = rng.uniform(0.02, 0.4)
        seqs = []
        for _ in range(int(rng.choice([1, 1, 1, 2, 3, 6]))):
            k = rng.integers(6, 30)
            w = np.array([0.5, 0.3, 0, 0.2]) * (1 - p_ala)
            w[2] = p_ala
            seqs.append("".join(blocks[i] for i in rng.choice(4, size=k, p=w / w.sum())))
        ala = np.mean([s.count("AAAAAAAAAA") * 10 / len(s) for s in seqs])
        rows.append({"seqs": sorted(set(seqs)), "strength": 0.5 + 4 * ala + rng.normal(0, 0.1),
                     "toughness": rng.normal(0.12, 0.03), "E": rng.normal(9, 3), "strain": rng.normal(18, 4)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def pooled_features(sp, embeddings=None):
    """Feature matrices (name -> array, one row per species)."""
    uniq = sorted({s for seqs in sp.seqs for s in seqs})
    print(f"computing tool features for {len(uniq)} unique sequences...", file=sys.stderr)
    tool = pd.DataFrame([tools_rich(s) for s in uniq], index=uniq)
    tool = tool.loc[:, tool.std() > 0]
    comp = pd.DataFrame([[s.count(a) for a in AA] for s in uniq], index=uniq, columns=list(AA))
    emb = None
    if embeddings:
        z = np.load(embeddings, allow_pickle=True)
        lookup = dict(zip(z["seqs"], z["emb"]))
        missing = [s for s in uniq if s not in lookup]
        if missing:
            raise ValueError(f"{len(missing)} sequences missing from {embeddings}")
        emb = lookup

    rows = {k: [] for k in ["n_seqs", "length", "comp", "tools_mean", "tools_max", "esm"]}
    for seqs in sp.seqs:
        L = np.array([len(s) for s in seqs], dtype=float)
        rows["n_seqs"].append([np.log(len(seqs))])
        rows["length"].append([np.log10(L).mean(), np.log10(L).max()])
        rows["comp"].append(comp.loc[seqs].sum().to_numpy() / L.sum())
        T = tool.loc[seqs].to_numpy()
        rows["tools_mean"].append(T.mean(0))
        rows["tools_max"].append(T.max(0))
        if emb is not None:
            rows["esm"].append(np.average(np.stack([emb[s] for s in seqs]), axis=0, weights=L))
    A = {k: np.array(v) for k, v in rows.items() if v}
    base = np.hstack([A["n_seqs"], A["length"]])
    X = {"n_seqs": A["n_seqs"],
         "n_seqs+length": base,
         "comp": np.hstack([A["comp"], base]),
         "tools_mean": np.hstack([A["tools_mean"], base]),
         "tools_mean+max": np.hstack([A["tools_mean"], A["tools_max"], base]),
         "tools_gbm": np.hstack([A["tools_mean"], A["tools_max"], base])}
    if "esm" in A:
        X["esm"] = np.hstack([A["esm"], base])
    return X, A["n_seqs"][:, 0]


# ---------------------------------------------------------------------------
# CV and evaluation
# ---------------------------------------------------------------------------

def _model(name, seed):
    if name.endswith("_gbm"):
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=8,
                                             min_samples_leaf=15, l2_regularization=1.0, random_state=seed)
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def cv_predict(name, X, y, folds=5, repeats=5, seed=0):
    """Out-of-fold predictions and fold ids, each (repeats, n)."""
    preds = np.zeros((repeats, len(y)))
    fold_id = np.zeros((repeats, len(y)), dtype=int)
    for r in range(repeats):
        for f, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed + r).split(X)):
            preds[r, te] = _model(name, seed).fit(X[tr], y[tr]).predict(X[te])
            fold_id[r, te] = f
    return preds, fold_id


def within_fold(preds, fold_id, y, z=None, idx=None):
    """Mean over repeats and folds of Spearman (or partial Spearman given z)
    inside each test fold. idx: optional bootstrap resample of species."""
    if idx is None:
        idx = np.arange(len(y))
    vals = []
    for r in range(preds.shape[0]):
        p, f = preds[r, idx], fold_id[r, idx]
        for k in np.unique(f):
            m = f == k
            if m.sum() < 5:
                continue
            vals.append(partial_rho(p[m], y[idx][m], z[idx][m]) if z is not None else spearmanr(p[m], y[idx][m])[0])
    return float(np.nanmean(vals))


def boot_ci(fn, n, reps=300, seed=0):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def run(sp, out_stem, embeddings=None, folds=5, repeats=5, n_perm=50, seed=0):
    X, n_seqs = pooled_features(sp, embeddings)
    targets = [t for t in TARGETS if t in sp]
    Y = {t: sp[t].to_numpy(dtype=float) for t in targets}
    n = len(sp)
    print(f"{n} species ({int((n_seqs > 0).sum())} with >1 sequence), {folds}-fold CV x {repeats} repeats")

    results, preds = {}, {}
    print(f"\n{'model':<16}{'target':<11}{'within-fold rho [95% CI]':>26}{'partial|n_seqs':>16}{'pooled':>9}")
    for t in targets:
        y = Y[t]
        for name, Xf in X.items():
            P, F = cv_predict(name, Xf, y, folds, repeats, seed)
            preds[(name, t)] = P.mean(0)
            r = {"rho": within_fold(P, F, y),
                 "rho_ci95": boot_ci(lambda i: within_fold(P, F, y, idx=i), n),
                 "partial_rho_given_n_seqs": within_fold(P, F, y, z=n_seqs),
                 "pooled_rho": float(spearmanr(P.mean(0), y)[0])}
            results.setdefault(name, {})[t] = r
            print(f"{name:<16}{t:<11}{r['rho']:>+10.2f} [{r['rho_ci95'][0]:+.2f},{r['rho_ci95'][1]:+.2f}]"
                  f"{r['partial_rho_given_n_seqs']:>+14.2f}{r['pooled_rho']:>+10.2f}")

    # Family-wise permutation null: max rho over all models x targets when the
    # species labels are shuffled (one shuffle shared by all targets, keeping
    # their correlation structure), single CV repeat to keep it affordable.
    rng = np.random.default_rng(seed + 1)
    null_max = []
    for k in range(n_perm):
        perm = rng.permutation(n)
        best = -1.0
        for t in targets:
            yp = Y[t][perm]
            for name, Xf in X.items():
                P, F = cv_predict(name, Xf, yp, folds, 1, seed + k)
                best = max(best, within_fold(P, F, yp))
        null_max.append(best)
        print(f"  permutation {k + 1}/{n_perm}: max rho {best:+.3f}", file=sys.stderr)
    null_max = np.array(null_max)
    for name in results:
        for t in targets:
            r = results[name][t]
            r["p_familywise"] = float((1 + (null_max >= r["rho"]).sum()) / (1 + n_perm))
    print(f"\nfamily-wise null (max rho over {len(X)} models x {len(targets)} targets, {n_perm} label "
          f"permutations): median {np.median(null_max):+.2f}, 95th pct {np.percentile(null_max, 95):+.2f}")
    sig = [(nm, t, results[nm][t]["rho"], results[nm][t]["p_familywise"])
           for nm in results for t in targets if results[nm][t]["p_familywise"] <= 0.05]
    print("cells with p_familywise <= 0.05:", ", ".join(f"{nm}/{t} {r:+.2f} (p={p:.2f})" for nm, t, r, p in sig) or "none")

    out = pd.DataFrame({"n_seqs": np.exp(n_seqs).round().astype(int), **{t: Y[t] for t in targets}})
    for (name, t), p in preds.items():
        out[f"pred_{t}__{name}"] = p
    out.to_csv(f"{out_stem}_oof.csv", index=False)
    json.dump({"n_species": n, "folds": folds, "repeats": repeats, "n_perm": n_perm,
               "null_max_rho": null_max.tolist(), "results": results}, open(f"{out_stem}.json", "w"), indent=2)
    print(f"wrote {out_stem}_oof.csv, {out_stem}.json")
    return results, null_max


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", help="d5ma00154d2_suppl.csv; omit for synthetic self-test")
    ap.add_argument("--embeddings", help="ESM npz cache (seqs, emb) from silk_regressor.py")
    ap.add_argument("--out", default="species_model_results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--permutations", type=int, default=50)
    args = ap.parse_args()

    if args.data_path:
        run(load_species(args.data_path), args.out, args.embeddings, args.folds, args.repeats, args.permutations)
        return

    print("No --data-path: synthetic self-test (strength = species' mean poly-Ala content; "
          "other labels and n_seqs are noise)\n")
    res, null_max = run(synthetic_species(), os.path.join(tempfile.gettempdir(), "species_model_selftest"),
                        repeats=2, n_perm=10)
    checks = [
        ("tool model recovers the species-level poly-Ala strength signal",
         res["tools_mean"]["strength"]["rho"] > 0.6),
        ("n_seqs-only model carries ~no strength signal", abs(res["n_seqs"]["strength"]["rho"]) < 0.2),
        # Bias shows up as the AVERAGE noise cell being negative (pooled scoring
        # gave about -0.14 here); single cells scatter +/-0.13 by chance.
        ("no systematic negative rho on noise targets (mean of noise cells ~0)",
         abs(np.mean([res[m][t]["rho"] for m in res for t in ("toughness", "E", "strain")])) < 0.05),
        ("noise targets stay inside the family-wise null",
         all(res[m][t]["p_familywise"] > 0.05 for m in res for t in ("toughness", "E", "strain"))),
        ("real signal clears the family-wise null", res["tools_mean"]["strength"]["p_familywise"] <= 0.1),
    ]
    print()
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
