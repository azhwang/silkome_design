"""
Shortcut-controlled baselines for silk mechanical-property prediction
=====================================================================

The non-LLM arms of the benchmark: how well do cheap sequence features and
protein-language-model embeddings predict strength / toughness, and how much
of that is just chain length?

Feature sets (each a ridge regressor, standardized inputs, inner-CV alpha):
  length    log10(length) only — the shortcut baseline
  comp      amino-acid composition + log length
  dipep     dipeptide composition + log length
  biotools  scalar outputs of bio_tools.py + log length
  esm       mean-pooled ESM-2 embeddings (no explicit length feature)
  esm+len   ESM-2 embeddings + log length

Evaluation:
  * Out-of-fold predictions from GroupKFold over sequence-similarity
    clusters (3-mer cosine, single linkage), so near-duplicate MaSp
    variants never sit on both sides of a split.
  * Spearman rho with a 95% bootstrap CI.
  * Partial Spearman given length: does a predictor carry signal BEYOND
    chain length? This is the number that matters for toughness, which is
    ~entirely length (README: Spearman 0.97).
  (A within-length-quintile Spearman was tried and dropped: length still
  ranks toughness inside each bin, so it gave length-only +0.95 "beyond
  length" on the synthetic self-test.)

Outputs (read by llm_vs_regressor_comparison.py):
  <out>_oof.csv   seq, truth columns, cluster, length, pred_<target> for the
                  best feature set, plus pred_<target>__<featureset> for all
  <out>.json      per-feature-set metrics under "results"

Usage:
  python3 silk_regressor.py                              # synthetic self-test
  python3 silk_regressor.py --data-path d5ma00154d1_suppl.csv
  python3 silk_regressor.py --data-path d5ma00154d1_suppl.csv \\
      --esm-model esm2_t12_35M_UR50D --out silk_regressor_results_esm35M
  python3 silk_regressor.py --data-path ... --esm-model esm2_t33_650M_UR50D \\
      --out silk_regressor_results_esm650M

ESM needs `pip install torch fair-esm` and network access to the weights
(dl.fbaipublicfiles.com). Embeddings are cached to <out>_emb.npz; pass
--embeddings to reuse a cache made elsewhere.
"""

import argparse
import json
import os
import tempfile
import sys
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import bio_tools

AA = "ACDEFGHIKLMNPQRSTVWY"
DIPEPS = ["".join(p) for p in product(AA, repeat=2)]
TARGETS = ["strength", "log10_toughness"]
ALPHAS = np.logspace(-3, 4, 15)
ESM_WINDOW = 1000  # ESM-2 positional limit is 1022 residues + BOS/EOS


class EsmNotConfiguredError(RuntimeError):
    """torch/fair-esm missing or weights unreachable — not retryable."""


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_dataset(path):
    """One row per unique sequence (duplicates averaged), with log10 toughness."""
    df = pd.read_csv(path)
    df["seq"] = df["seq"].astype(str).str.upper().map(bio_tools._clean)
    df = df[df.seq.str.len() > 0]
    out = df.groupby("seq", as_index=False)[["strength", "toughness"]].mean()
    out["log10_toughness"] = np.log10(out["toughness"])
    return out


def synthetic_dataset(n=400, seed=0):
    """Silk-like sequences whose labels mix a length effect with a real
    non-length signal (poly-Ala block fraction), so the self-test can check
    that partial-rho-given-length tells the two apart."""
    rng = np.random.default_rng(seed)
    blocks = ["GGAGQGGYGGLGSQGAGRGGLGGQGAG", "GPGGYGPGQQGPGGY", "AAAAAAAA", "AAAAAAAAAA", "GSGAGGSGAG"]
    rows = []
    for _ in range(n):
        k = rng.integers(4, 40)
        idx = rng.choice(len(blocks), size=k, p=[0.35, 0.25, 0.1, 0.1, 0.2])
        s = "".join(blocks[i] for i in idx)
        ala = s.count("AAAAAAAA") * 8 / len(s)
        rows.append({"seq": s,
                     "strength": 400 + 3000 * ala + rng.normal(0, 40),
                     "toughness": len(s) ** 1.5 * (1 + rng.normal(0, 0.05))})
    df = pd.DataFrame(rows).groupby("seq", as_index=False).mean()
    df["log10_toughness"] = np.log10(df["toughness"])
    return df


# ---------------------------------------------------------------------------
# Similarity clusters for grouped CV
# ---------------------------------------------------------------------------

def kmer_clusters(seqs, k=3, threshold=0.9):
    """Greedy representative clustering (CD-HIT style) on cosine similarity
    of k-mer count vectors: longest sequences first; each joins the first
    representative it is >= threshold similar to, else becomes one.

    Not single linkage: repetitive spidroins share repeat blocks, so
    single linkage chains nearly everything into one giant cluster (it put
    all 400 synthetic sequences in one cluster at 0.9)."""
    vocab, rows, cols, vals = {}, [], [], []
    for i, s in enumerate(seqs):
        counts = {}
        for j in range(len(s) - k + 1):
            counts[s[j:j + k]] = counts.get(s[j:j + k], 0) + 1
        for km, c in counts.items():
            rows.append(i); cols.append(vocab.setdefault(km, len(vocab))); vals.append(c)
    X = np.zeros((len(seqs), max(len(vocab), 1)), dtype=np.float32)
    X[rows, cols] = vals
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    # Neighbour lists in row blocks, so the greedy pass below never builds the
    # full n x n similarity matrix (fine for ~20k sequences).
    neigh = []
    for b in range(0, len(seqs), 1000):
        S = X[b:b + 1000] @ X.T
        for row in S:
            idx = np.nonzero(row >= threshold)[0]
            neigh.append((idx, row[idx]))
    labels = np.full(len(seqs), -1)
    is_rep = np.zeros(len(seqs), dtype=bool)
    n_reps = 0
    for i in sorted(range(len(seqs)), key=lambda i: -len(seqs[i])):
        idx, sims = neigh[i]
        m = is_rep[idx]
        if m.any():
            labels[i] = labels[idx[m][np.argmax(sims[m])]]
            continue
        labels[i] = n_reps
        is_rep[i] = True
        n_reps += 1
    return labels


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def f_length(s):
    return [np.log10(len(s))]


def f_comp(s):
    return [s.count(a) / len(s) for a in AA] + f_length(s)


def f_dipep(s):
    n = max(len(s) - 1, 1)
    c = dict.fromkeys(DIPEPS, 0)
    for i in range(len(s) - 1):
        if s[i:i + 2] in c:
            c[s[i:i + 2]] += 1
    return [c[d] / n for d in DIPEPS] + f_length(s)


def f_biotools(s):
    hyd = bio_tools.hydropathy_profile(s)
    chg = bio_tools.charge_profile(s)
    beta = bio_tools.beta_sheet_propensity(s)
    rep = bio_tools.repeat_pattern_analyzer(s)
    dis = bio_tools.disorder_prediction_chplot(s)
    mot = bio_tools.motif_detector(s)
    motif_density = [len(mot["spans"].get(name, [])) / len(s) for name in sorted(bio_tools._MOTIF_PATTERNS)]
    beta_cov = sum(b - a + 1 for a, b in beta["beta_rich_spans"]) / len(s)
    return [hyd["mean_hydropathy"], hyd["max_window_value"] or 0.0, hyd["min_window_value"] or 0.0,
            chg["mean_net_charge_per_residue"],
            beta["mean_alpha_propensity"], beta["mean_beta_propensity"], beta["mean_turn_propensity"], beta_cov,
            rep["dominant_period"] or 0, rep["repeat_score"],
            float(dis["predicted_disordered"]), dis["mean_hydropathy_normalized"],
            *motif_density] + f_length(s)


HANDCRAFTED = {"length": f_length, "comp": f_comp, "dipep": f_dipep, "biotools": f_biotools}


def esm_embeddings(seqs, model_name, cache_path=None, device=None, max_tokens=8000):
    """Mean-pooled final-layer ESM-2 embeddings; sequences longer than the
    positional limit are split into windows and pooled length-weighted.

    Uses a GPU when one is available (or `device`), batches windows up to
    `max_tokens` residues per forward pass, and caches incrementally: only
    sequences missing from `cache_path` are embedded, so an interrupted
    cluster job resumes where it stopped.
    """
    cached = {}
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        cached = dict(zip(z["seqs"], z["emb"]))
    todo = [s for s in dict.fromkeys(seqs) if s not in cached]
    if todo:
        try:
            import torch
            import esm
        except ImportError as e:
            raise EsmNotConfiguredError("ESM baselines need `pip install torch fair-esm`") from e
        try:
            model, alphabet = getattr(esm.pretrained, model_name)()
        except Exception as e:  # weights download blocked / wrong name
            raise EsmNotConfiguredError(f"could not load ESM model {model_name!r}: {e}") from e
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = model.eval().to(device)
        if device != "cpu":
            model = model.half()
        layer = model.num_layers
        conv = alphabet.get_batch_converter()
        # every window of every sequence, longest first so batches pack tightly
        wins = [(i, s[st:st + ESM_WINDOW]) for i, s in enumerate(todo)
                for st in range(0, len(s), ESM_WINDOW)]
        wins.sort(key=lambda w: -len(w[1]))
        sums = [0] * len(todo)
        done, k = 0, 0
        with torch.no_grad():
            while k < len(wins):
                batch = [wins[k]]
                k += 1
                while k < len(wins) and (len(batch) + 1) * len(batch[0][1]) <= max_tokens:
                    batch.append(wins[k])
                    k += 1
                _, _, toks = conv([(str(j), w) for j, (_, w) in enumerate(batch)])
                reps = model(toks.to(device), repr_layers=[layer])["representations"][layer]
                for j, (i, w) in enumerate(batch):
                    sums[i] = sums[i] + reps[j, 1:len(w) + 1].float().sum(0).cpu().numpy()
                done += len(batch)
                if done // 500 != (done - len(batch)) // 500:
                    print(f"  {model_name}: {done}/{len(wins)} windows", file=sys.stderr)
        for s, tot in zip(todo, sums):
            cached[s] = tot / len(s)
        if cache_path:
            keys = list(cached)
            np.savez(cache_path, seqs=np.array(keys, dtype=object), emb=np.stack([cached[q] for q in keys]))
    return np.stack([cached[s] for s in seqs])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def rho(a, b):
    return float(spearmanr(a, b).correlation)


def partial_rho(x, y, z):
    """Spearman of x,y after regressing both (rank-transformed) on z."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.column_stack([np.ones_like(rz), rz])
    res = lambda r: r - A @ np.linalg.lstsq(A, r, rcond=None)[0]
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def bootstrap_ci(fn, n, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def oof_predict(X, y, groups, folds=5):
    pred = np.zeros_like(y, dtype=float)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def metrics(pred, y, length):
    n = len(y)
    return {"rho": rho(pred, y),
            "rho_ci95": bootstrap_ci(lambda i: rho(pred[i], y[i]), n),
            "partial_rho_given_length": partial_rho(pred, y, length),
            "partial_ci95": bootstrap_ci(lambda i: partial_rho(pred[i], y[i], length[i]), n)}


def run(df, feature_sets, out_stem, esm_model=None, embeddings=None, cluster_threshold=0.9, folds=5,
        targets=None):
    targets = targets or TARGETS
    seqs = df.seq.tolist()
    length = np.array([len(s) for s in seqs], dtype=float)
    groups = kmer_clusters(seqs, threshold=cluster_threshold)
    n_clusters = len(set(groups))
    print(f"{len(seqs)} unique sequences, {n_clusters} similarity clusters "
          f"(3-mer cosine >= {cluster_threshold}), {folds}-fold grouped CV")
    if n_clusters < folds:
        raise ValueError(f"only {n_clusters} clusters for {folds} folds; raise --cluster-threshold")

    X = {name: np.array([HANDCRAFTED[name](s) for s in seqs]) for name in feature_sets}
    if esm_model or embeddings:
        emb = esm_embeddings(seqs, esm_model, cache_path=embeddings or f"{out_stem}_emb.npz")
        X["esm"] = emb
        X["esm+len"] = np.column_stack([emb, np.log10(length)])

    oof = pd.DataFrame({"seq": seqs, "cluster": groups, "length": length})
    for t in targets:
        oof[t] = df[t].to_numpy()
    results = {}
    print(f"\n{'features':<10}{'target':<17}{'rho [95% CI]':>22}{'partial|len [95% CI]':>26}")
    for name, Xf in X.items():
        results[name] = {}
        for t in targets:
            y = df[t].to_numpy()
            p = oof_predict(Xf, y, groups, folds)
            oof[f"pred_{t}__{name}"] = p
            m = results[name][t] = metrics(p, y, length)
            print(f"{name:<10}{t:<17}{m['rho']:+.2f} [{m['rho_ci95'][0]:+.2f},{m['rho_ci95'][1]:+.2f}]"
                  f"{m['partial_rho_given_length']:>+12.2f} [{m['partial_ci95'][0]:+.2f},{m['partial_ci95'][1]:+.2f}]")

    # "Best" per target by rho beyond length (plain rho would always crown
    # whatever tracks length best, which is the shortcut we're controlling for).
    best = {}
    for t in targets:
        best[t] = max(results, key=lambda k: results[k][t]["partial_rho_given_length"])
        oof[f"pred_{t}"] = oof[f"pred_{t}__{best[t]}"]
    oof.to_csv(f"{out_stem}_oof.csv", index=False)
    json.dump({"n_sequences": len(seqs), "n_clusters": n_clusters, "folds": folds,
               "cluster_threshold": cluster_threshold, "best_by_partial_rho": best,
               "results": results}, open(f"{out_stem}.json", "w"), indent=2)
    print(f"\nbest by partial rho given length: {best}\nwrote {out_stem}_oof.csv, {out_stem}.json")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", help="silkome CSV (seq, strength, toughness); omit for synthetic self-test")
    ap.add_argument("--out", default="silk_regressor_results")
    ap.add_argument("--features", default="length,comp,dipep,biotools",
                    help="comma-separated handcrafted sets; empty string for ESM only")
    ap.add_argument("--esm-model", help="fair-esm pretrained name, e.g. esm2_t12_35M_UR50D")
    ap.add_argument("--embeddings", help="npz cache of embeddings (seqs, emb)")
    ap.add_argument("--cluster-threshold", type=float, default=0.9)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    feats = [f for f in args.features.split(",") if f]

    if args.data_path:
        run(load_dataset(args.data_path), feats, args.out, args.esm_model, args.embeddings,
            args.cluster_threshold, args.folds)
        return

    print("No --data-path: synthetic self-test (strength = poly-Ala signal, toughness = length)\n")
    res = run(synthetic_dataset(), feats, os.path.join(tempfile.gettempdir(), "silk_regressor_selftest"))
    checks = [
        ("length-only predicts toughness (shortcut is real)", res["length"]["log10_toughness"]["rho"] > 0.9),
        ("length-only has ~no signal beyond length", abs(res["length"]["log10_toughness"]["partial_rho_given_length"]) < 0.2),
        ("composition finds the non-length strength signal", res["comp"]["strength"]["partial_rho_given_length"] > 0.5),
    ]
    print()
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
