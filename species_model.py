"""
Fiber-property model on measured Spider Silkome data, genus-grouped CV
======================================================================

Data: `lamm-mit/silkome-full-idv-grouped` (Hugging Face, CC BY-NC 4.0),
built from Arakawa et al. 2022 (Science Advances 8:eabo6043). One row per
measured individual (`idv`): all of that individual's silkome sequences, each
tagged with a spidroin category (MaSp1, MaSp2, MiSp, AcSp, ...), plus the
dragline fiber's measured toughness, Young's modulus E, tensile strength and
strain at break, and family / genus / species. 270 individuals, 224 species,
111 genera, 26 families. The targets were checked against the Spider Silkome
Database API (spider-silkome.org): all 270 match exactly. Download:
  https://huggingface.co/datasets/lamm-mit/silkome-full-idv-grouped
  (data/full-00000-of-00001.parquet; not committed here, like the other
  external datasets).

(The earlier per-species version of this module used d5ma00154d2_suppl.csv's
`pre_*` columns as labels; those turned out to be a generative model's
predictions, not measurements. See README.)

Why genus-grouped CV: related species share both sequence features and fiber
properties, so a random split lets a model "predict" a test spider from its
congeners in training. Every genus is kept entirely in one fold (which also
keeps every species and individual together). `--cv individual` gives the
row-level split for comparison; `--cv family` is stricter still.

Features (pooled per individual):
  n_seqs        log number of sequences (sampling effort; a shortcut to beat)
  length        mean / max log sequence length
  categories    counts of MaSp1 / MaSp2 / MaSp3 (+B) / MiSp / ... sequences;
                Arakawa et al. tie MaSp paralog makeup to performance
  comp_all      length-weighted composition over all sequences
  comp_masp     same, MaSp sequences only (the dragline's main proteins)
  tools_masp    mean and max of the 66 intensive bio_tools features over the
                MaSp sequences (ridge, and gradient-boosted trees)
  esm_masp      length-weighted mean ESM-2 embedding of the MaSp sequences,
                if an npz cache (seqs, emb) is supplied
Every set except n_seqs also includes n_seqs and length. Individuals with no
MaSp-category sequence fall back to all sequences (flagged by a feature).

Evaluation: 5 folds x 5 repeats (genus-to-fold assignment reshuffled each
repeat). Primary statistic: Spearman inside each test fold, averaged (pooled
out-of-fold rho is biased negative when labels are weakly predictable).
95% CI from an individual-level bootstrap of that statistic; partial rho
beyond n_seqs; and a family-wise permutation test against the maximum rho
over all models and targets on label-permuted data.

Usage:
  python3 species_model.py                                   # synthetic self-test
  python3 species_model.py --data-path silkome-full-idv-grouped.parquet
  python3 species_model.py --data-path ... --cv individual   # leaky comparison
  python3 species_model.py --data-path ... --esm-model esm2_t12_35M_UR50D   # builds esm_masp_<model>.npz
  python3 species_model.py --data-path ... --embeddings esm_cache.npz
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import bio_tools
from silk_regressor import ALPHAS, AA, partial_rho
from silk_tool_model import tools_rich

TARGETS = ["strength", "toughness", "E", "strain"]
CATEGORY_GROUPS = {"MaSp1": ["MaSp1"], "MaSp2": ["MaSp2", "MaSp2B"], "MaSp3": ["MaSp3", "MaSp3B"],
                   "MaSp_other": ["MaSp", "Ampullate_spidroin"], "MiSp": ["MiSp"], "Flag": ["Flag", "Pflag"],
                   "AcSp": ["AcSp"], "AgSp": ["AgSp1", "AgSp2"], "CySp": ["CySp"], "PySp": ["PySp"]}
MASP = {"MaSp", "MaSp1", "MaSp2", "MaSp2B", "MaSp3", "MaSp3B", "Ampullate_spidroin"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_idv_grouped(path):
    d = pd.read_parquet(path)
    out = pd.DataFrame({
        "idv": d["idv"].astype(str),
        "seqs": [[bio_tools._clean(s) for s in ss] for ss in d["sequences"]],
        "cats": [list(c) for c in d["sequence_categories"]],
        "family": d["family"].astype(str), "genus": d["genus"].astype(str), "species": d["species"].astype(str),
        **{t: d[t].astype(float) for t in TARGETS}})
    keep = [i for i, ss in enumerate(out.seqs) if any(ss)]
    return out.iloc[keep].reset_index(drop=True)


def synthetic_dataset(n_genera=60, seed=0):
    """Genera with shared label offsets (relatedness) and a random per-genus
    composition fingerprint (a 30-residue tag drawn from a genus-specific
    residue distribution). The fingerprint identifies the genus but has no
    consistent relation to the offset across genera, so it can only help a
    model when congeners sit in the training folds.
      strength  = MaSp poly-Ala content (real, transferable signal) + offset
      toughness = offset only (pure relatedness: should vanish under genus CV)
      E, strain = noise"""
    rng = np.random.default_rng(seed)
    blocks = ["GGAGQGGYGGLGSQGAGRGGLGGQGAG", "GPGGYGPGQQGPGGY", "AAAAAAAAAA", "GSGAGGSGAG"]
    rows = []
    for g in range(n_genera):
        off = rng.normal()
        marker = "".join(rng.choice(list(AA), size=30, p=rng.dirichlet(np.full(20, 0.3))))
        for _ in range(int(rng.integers(2, 7))):
            p_ala = rng.uniform(0.02, 0.4)
            seqs, cats = [], []
            for c in rng.choice(["MaSp1", "MaSp2", "MiSp", "AcSp"], size=int(rng.integers(2, 6))):
                w = np.array([0.5, 0.3, 0.0, 0.2]) * (1 - p_ala)
                w[2] = p_ala if c.startswith("MaSp") else 0.02
                s = "".join(blocks[i] for i in rng.choice(4, size=int(rng.integers(6, 25)), p=w / w.sum()))
                seqs.append(s + marker)
                cats.append(str(c))
            masp = [s for s, c in zip(seqs, cats) if c.startswith("MaSp")] or seqs
            ala = np.mean([s.count("AAAAAAAAAA") * 10 / len(s) for s in masp])
            rows.append({"idv": str(len(rows)), "seqs": seqs, "cats": cats, "family": f"F{g % 8}",
                         "genus": f"G{g}", "species": "sp", "strength": 4 * ala + 0.15 * off + rng.normal(0, 0.05),
                         "toughness": off + rng.normal(0, 0.3), "E": rng.normal(), "strain": rng.normal()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def masp_sequences(df):
    """Sequences the esm_masp features need: each individual's MaSp sequences,
    or all of its sequences if it has none."""
    needed = set()
    for ss, cc in zip(df.seqs, df.cats):
        m = [x for x, c in zip(ss, cc) if x and c in MASP]
        needed.update(m or [x for x in ss if x])
    return sorted(needed)


def build_esm_cache(df, model_name, cache_path):
    """Embed masp_sequences(df) with ESM-2 (needs torch + fair-esm) into an npz cache."""
    from silk_regressor import esm_embeddings
    seqs = masp_sequences(df)
    print(f"embedding {len(seqs)} MaSp/fallback sequences with {model_name} -> {cache_path}", file=sys.stderr)
    esm_embeddings(seqs, model_name, cache_path=cache_path)
    return cache_path


def pooled_features(df, embeddings=None):
    uniq = sorted({s for ss in df.seqs for s in ss if s})
    print(f"computing tool features for {len(uniq)} unique sequences...", file=sys.stderr)
    tool = pd.DataFrame([tools_rich(s) for s in uniq], index=uniq)
    tool = tool.loc[:, tool.std() > 0]
    comp = pd.DataFrame([[s.count(a) for a in AA] for s in uniq], index=uniq, columns=list(AA))
    emb = None
    if embeddings:
        z = np.load(embeddings, allow_pickle=True)
        emb = dict(zip(z["seqs"], z["emb"]))
        missing = [s for s in masp_sequences(df) if s not in emb]
        if missing:
            raise ValueError(f"{len(missing)} sequences missing from {embeddings}")

    R = {k: [] for k in ["n_seqs", "length", "categories", "comp_all", "comp_masp", "tools_masp", "esm_masp"]}
    for seqs, cats in zip(df.seqs, df.cats):
        pairs = [(s, c) for s, c in zip(seqs, cats) if s]
        allseq = [s for s, _ in pairs]
        masp = [s for s, c in pairs if c in MASP]
        no_masp = not masp
        masp = masp or allseq
        L, Lm = np.array([len(s) for s in allseq], float), np.array([len(s) for s in masp], float)
        R["n_seqs"].append([np.log(len(allseq))])
        R["length"].append([np.log10(L).mean(), np.log10(L).max()])
        R["categories"].append([np.log1p(sum(c in members for _, c in pairs)) for members in CATEGORY_GROUPS.values()]
                               + [float(no_masp)])
        R["comp_all"].append(comp.loc[allseq].sum().to_numpy() / L.sum())
        R["comp_masp"].append(comp.loc[masp].sum().to_numpy() / Lm.sum())
        T = tool.loc[masp].to_numpy()
        R["tools_masp"].append(np.concatenate([T.mean(0), T.max(0), [float(no_masp)]]))
        if emb is not None:
            R["esm_masp"].append(np.average(np.stack([emb[s] for s in masp]), axis=0, weights=Lm))
    A = {k: np.array(v) for k, v in R.items() if v}
    base = np.hstack([A["n_seqs"], A["length"]])
    X = {"n_seqs": A["n_seqs"], "n_seqs+length": base,
         "categories": np.hstack([A["categories"], base]),
         "comp_all": np.hstack([A["comp_all"], base]),
         "comp_masp": np.hstack([A["comp_masp"], base]),
         "tools_masp": np.hstack([A["tools_masp"], base]),
         "tools_masp_gbm": np.hstack([A["tools_masp"], base])}
    if "esm_masp" in A:
        X["esm_masp"] = np.hstack([A["esm_masp"], base])
    return X, A["n_seqs"][:, 0]


# ---------------------------------------------------------------------------
# Grouped CV and evaluation
# ---------------------------------------------------------------------------

def _model(name, seed):
    if name.endswith("_gbm"):
        return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=8,
                                             min_samples_leaf=10, l2_regularization=1.0, random_state=seed)
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def group_folds(groups, folds, seed):
    """Fold id per row: groups shuffled, then each assigned to the currently
    smallest fold, so folds are balanced and no group is split."""
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(groups, return_counts=True)
    order = rng.permutation(len(uniq))
    order = order[np.argsort(-counts[order], kind="stable")]  # big groups first, random among ties
    size, assign = np.zeros(folds), {}
    for i in order:
        k = int(np.argmin(size + rng.random(folds) * 1e-6))
        assign[uniq[i]] = k
        size[k] += counts[i]
    return np.array([assign[g] for g in groups])


def cv_predict(name, X, y, groups, folds=5, repeats=5, seed=0):
    preds = np.zeros((repeats, len(y)))
    fold_id = np.zeros((repeats, len(y)), dtype=int)
    for r in range(repeats):
        fid = group_folds(groups, folds, seed + r)
        for k in range(folds):
            te, tr = fid == k, fid != k
            preds[r, te] = _model(name, seed).fit(X[tr], y[tr]).predict(X[te])
        fold_id[r] = fid
    return preds, fold_id


def within_fold(preds, fold_id, y, z=None, idx=None):
    if idx is None:
        idx = np.arange(len(y))
    vals = []
    for r in range(preds.shape[0]):
        p, f, yy = preds[r, idx], fold_id[r, idx], y[idx]
        for k in np.unique(f):
            m = f == k
            if m.sum() < 5:
                continue
            vals.append(partial_rho(p[m], yy[m], z[idx][m]) if z is not None else spearmanr(p[m], yy[m])[0])
    return float(np.nanmean(vals))


def boot_ci(fn, n, reps=300, seed=0):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def run(df, out_stem, cv="genus", embeddings=None, folds=5, repeats=5, n_perm=50, seed=0, X=None, n_seqs=None):
    if X is None:
        X, n_seqs = pooled_features(df, embeddings)
    groups = df[cv].to_numpy() if cv != "individual" else df.idv.to_numpy()
    n = len(df)
    print(f"{n} individuals, {df.genus.nunique()} genera, {df.family.nunique()} families; "
          f"CV grouped by {cv} ({len(set(groups))} groups), {folds} folds x {repeats} repeats")
    Y = {t: df[t].to_numpy(float) for t in TARGETS}
    results, preds = {}, {}
    print(f"\n{'model':<16}{'target':<11}{'within-fold rho [95% CI]':>26}{'partial|n_seqs [95% CI]':>26}{'pooled':>9}")
    for t in TARGETS:
        for name, Xf in X.items():
            P, F = cv_predict(name, Xf, Y[t], groups, folds, repeats, seed)
            preds[(name, t)] = P.mean(0)
            r = {"rho": within_fold(P, F, Y[t]),
                 "rho_ci95": boot_ci(lambda i: within_fold(P, F, Y[t], idx=i), n),
                 "partial_rho_given_n_seqs": within_fold(P, F, Y[t], z=n_seqs),
                 "partial_ci95": boot_ci(lambda i: within_fold(P, F, Y[t], z=n_seqs, idx=i), n),
                 "pooled_rho": float(spearmanr(P.mean(0), Y[t])[0])}
            results.setdefault(name, {})[t] = r
            print(f"{name:<16}{t:<11}{r['rho']:>+10.2f} [{r['rho_ci95'][0]:+.2f},{r['rho_ci95'][1]:+.2f}]"
                  f"{r['partial_rho_given_n_seqs']:>+10.2f} [{r['partial_ci95'][0]:+.2f},{r['partial_ci95'][1]:+.2f}]"
                  f"{r['pooled_rho']:>+9.2f}")

    rng = np.random.default_rng(seed + 1)
    null_max = []
    for k in range(n_perm):
        perm = rng.permutation(n)
        best = -1.0
        for t in TARGETS:
            yp = Y[t][perm]
            for name, Xf in X.items():
                P, F = cv_predict(name, Xf, yp, groups, folds, 1, seed + k)
                best = max(best, within_fold(P, F, yp))
        null_max.append(best)
        print(f"  permutation {k + 1}/{n_perm}: max rho {best:+.3f}", file=sys.stderr)
    null_max = np.array(null_max)
    for name in results:
        for t in TARGETS:
            results[name][t]["p_familywise"] = float((1 + (null_max >= results[name][t]["rho"]).sum()) / (1 + n_perm))
    if n_perm:
        print(f"\nfamily-wise null (max rho over {len(X)} models x {len(TARGETS)} targets, {n_perm} permutations): "
              f"median {np.median(null_max):+.2f}, 95th pct {np.percentile(null_max, 95):+.2f}")
    sig = [(m, t, results[m][t]["rho"], results[m][t]["p_familywise"]) for m in results for t in TARGETS
           if results[m][t]["p_familywise"] <= 0.05]
    print("cells with p_familywise <= 0.05:", ", ".join(f"{m}/{t} {r:+.2f} (p={p:.2f})" for m, t, r, p in sig) or "none")

    out = df[["idv", "family", "genus", "species"] + TARGETS].copy()
    for (name, t), p in preds.items():
        out[f"pred_{t}__{name}"] = p
    out.to_csv(f"{out_stem}_oof.csv", index=False)
    json.dump({"n_individuals": n, "cv": cv, "folds": folds, "repeats": repeats, "n_perm": n_perm,
               "null_max_rho": null_max.tolist(), "results": results}, open(f"{out_stem}.json", "w"), indent=2)
    print(f"wrote {out_stem}_oof.csv, {out_stem}.json")
    return results, null_max


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", help="silkome-full-idv-grouped parquet; omit for synthetic self-test")
    ap.add_argument("--cv", choices=["genus", "family", "individual"], default="genus")
    ap.add_argument("--embeddings", help="ESM npz cache (seqs, emb) covering the MaSp sequences")
    ap.add_argument("--esm-model", help="e.g. esm2_t12_35M_UR50D: build (or reuse) esm_masp_<model>.npz "
                    "and use it as --embeddings")
    ap.add_argument("--out", default="species_model_results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--permutations", type=int, default=50)
    args = ap.parse_args()

    if args.data_path:
        df = load_idv_grouped(args.data_path)
        emb = args.embeddings
        if args.esm_model and not emb:
            emb = build_esm_cache(df, args.esm_model, f"esm_masp_{args.esm_model}.npz")
        run(df, args.out, args.cv, emb, args.folds, args.repeats, args.permutations)
        return

    print("No --data-path: synthetic self-test. strength = MaSp poly-Ala + genus offset; toughness = genus "
          "offset only (relatedness); E, strain = noise; a random tag fingerprints each genus.\n")
    df = synthetic_dataset()
    X, n_seqs = pooled_features(df)
    tmp = tempfile.gettempdir()
    leaky, _ = run(df, os.path.join(tmp, "species_selftest_ind"), "individual", repeats=2, n_perm=0, X=X, n_seqs=n_seqs)
    res, null_max = run(df, os.path.join(tmp, "species_selftest_genus"), "genus", repeats=2, n_perm=10, X=X,
                        n_seqs=n_seqs)
    checks = [
        ("MaSp-tool model recovers the transferable poly-Ala strength signal under genus CV",
         res["tools_masp"]["strength"]["rho"] > 0.5),
        ("relatedness-only toughness looks predictable under individual CV (the leak is real)",
         leaky["comp_all"]["toughness"]["rho"] > 0.3),
        ("... and collapses under genus CV",
         abs(res["comp_all"]["toughness"]["rho"]) < 0.2),
        # Over 5 other synthetic seeds the mean noise cell under genus CV was
        # -0.013 (sd 0.036); this seed sits about -0.07, so allow +/-0.1.
        ("no systematic negative rho on noise targets",
         abs(np.mean([res[m][t]["rho"] for m in res for t in ("E", "strain")])) < 0.1),
    ]
    print()
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
