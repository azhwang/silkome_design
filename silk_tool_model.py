"""
Silk plan step 2: does a purely tool-based model beat chain length?
===================================================================

Step 1 (silk_regressor.py) scored ESM-2 embeddings against length. This
module asks the same question of the bioinformatics tools the LLM traces
are grounded in (bio_tools.py): if their outputs carry no signal beyond
length, then neither can a reasoning model that only reads them (step 3).

silk_regressor.py's `biotools` set used 13 whole-sequence averages, which
blur the things spidroin biology says matter. `tools_rich` keeps every
feature intensive (per residue, not per chain) and adds:
  * motif coverage, density, and mean/max run length per motif — poly-Ala
    run length is a proxy for beta-crystallite size, not just its amount;
  * beta-rich span coverage, density, and mean span length;
  * hydropathy profile spread (std of the windowed Kyte-Doolittle trace);
  * charge fractions and signed distance from the Uversky disorder boundary;
  * repeat scores at the top three periods, not only the dominant one;
  * the same tools run separately on the N-terminal 15%, the core and the
    C-terminal 15%, because spidroin termini are non-repetitive domains.

Models (same protocol as silk_regressor.py: 3-mer cosine clusters,
GroupKFold, Spearman and partial Spearman given length, bootstrap CIs):
  length          log10 length only (the shortcut)
  comp            amino-acid composition + log length (non-tool reference)
  biotools        silk_regressor.py's original 13 tool averages + log length
  tools           tools_rich, NO length feature: tools alone
  tools+len       tools_rich + log length, ridge
  tools+len_gbm   tools_rich + log length, gradient-boosted trees, for
                  interactions a linear model misses

Decision numbers (the step-2 gate), as paired bootstrap CIs on the
difference in partial rho given length:
  tools+len - length   is there any tool signal beyond length?
  tools+len - comp     do the tools add anything over plain composition?
If the second CI covers zero, the tools only restate composition, and
step 3 should feed the LLM composition or ESM rather than tool outputs.

Each tool feature's own partial Spearman with the target given length is
written out too (not ridge coefficients: the tool features are strongly
collinear, so coefficients spread signal arbitrarily across them). That
ranking says which tool outputs carry signal beyond length, which is what
step 3 would put in front of the LLM.

Usage:
  python3 silk_tool_model.py                              # synthetic self-test
  python3 silk_tool_model.py --data-path d5ma00154d1_suppl.csv
  python3 silk_tool_model.py --data-path d5ma00154d2_suppl.csv --labels fiber \
      --out silk_tool_model_results_fiber
"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

import bio_tools
from silk_regressor import (TARGETS, f_biotools, f_comp, f_length, kmer_clusters, load_dataset,
                            metrics, oof_predict, partial_rho, synthetic_dataset)

MOTIFS = sorted(bio_tools._MOTIF_PATTERNS)
TERMINAL_FRACTION = 0.15
MIN_REGION = 20  # residues; shorter termini fall back to whole-sequence values


# ---------------------------------------------------------------------------
# Fiber-level labels (d5ma00154d2_suppl.csv)
# ---------------------------------------------------------------------------

FIBER_TARGETS = ["fiber_strength", "fiber_toughness", "fiber_E", "fiber_strain"]


def load_fiber_dataset(path):
    """One row per unique sequence with fiber-level labels from the second
    supplementary file: its `pre_*` columns (strength GPa, toughness, Young's
    modulus E GPa, strain %), which repeat identically across every protein of
    a species (449 distinct vectors over 2,177 rows), i.e. one measured fiber
    per species, not a per-chain simulation. `species` is that vector, used as
    the CV group so no species sits on both sides of a split. The few
    sequences listed under more than one species are dropped (ambiguous label,
    and they would bridge folds)."""
    df = pd.read_csv(path, usecols=["seq", "Pred_Prop", "pre_strength", "pre_toughness", "pre_E", "pre_strain"])
    df["seq"] = df["seq"].astype(str).str.upper().map(bio_tools._clean)
    df = df[df.seq.str.len() > 0]
    multi = df.groupby("seq").Pred_Prop.nunique()
    df = df[~df.seq.isin(multi[multi > 1].index)]
    out = df.groupby("seq", as_index=False).agg(species=("Pred_Prop", "first"), fiber_strength=("pre_strength", "mean"),
                                                fiber_toughness=("pre_toughness", "mean"), fiber_E=("pre_E", "mean"),
                                                fiber_strain=("pre_strain", "mean"))
    out["species"] = out.species.astype("category").cat.codes
    return out


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def _region_tools(s):
    """Intensive tool outputs for one region of a sequence."""
    n = len(s)
    mot = bio_tools.motif_detector(s)
    hyd = bio_tools.hydropathy_profile(s)
    chg = bio_tools.charge_profile(s)
    beta = bio_tools.beta_sheet_propensity(s)
    dis = bio_tools.disorder_prediction_chplot(s)

    f = {}
    for m in MOTIFS:
        runs = [b - a + 1 for a, b in mot["spans"].get(m, [])]
        f[f"{m}_coverage"] = sum(runs) / n
        f[f"{m}_per100"] = 100 * len(runs) / n
        f[f"{m}_mean_run"] = float(np.mean(runs)) if runs else 0.0
        f[f"{m}_max_run"] = float(max(runs)) if runs else 0.0
    spans = [b - a + 1 for a, b in beta["beta_rich_spans"]]
    f["beta_span_coverage"] = min(sum(spans) / n, 1.0)
    f["beta_span_per100"] = 100 * len(spans) / n
    f["beta_span_mean_len"] = float(np.mean(spans)) if spans else 0.0
    f["mean_alpha_propensity"] = beta["mean_alpha_propensity"]
    f["mean_beta_propensity"] = beta["mean_beta_propensity"]
    f["mean_turn_propensity"] = beta["mean_turn_propensity"]

    w = hyd["window_size"]
    kd = np.array([bio_tools.KYTE_DOOLITTLE.get(a, 0.0) for a in s])
    windowed = np.convolve(kd, np.ones(w) / w, mode="valid") if n >= w else kd
    f["mean_hydropathy"] = hyd["mean_hydropathy"]
    f["max_window_hydropathy"] = hyd["max_window_value"] or 0.0
    f["min_window_hydropathy"] = hyd["min_window_value"] or 0.0
    f["std_window_hydropathy"] = float(windowed.std())

    f["frac_positive"] = chg["positive_residues"] / n
    f["frac_negative"] = chg["negative_residues"] / n
    f["net_charge_per_residue"] = chg["mean_net_charge_per_residue"]
    f["disorder_margin"] = dis["mean_hydropathy_normalized"] - dis["boundary_value"]
    return f


def _repeat_scores(s, top=3, min_period=2, max_period=50):
    """Same autocorrelation scan as bio_tools.repeat_pattern_analyzer, but
    keeping the best `top` periods and their scores instead of one."""
    n = len(s)
    if n < 2 * min_period:
        return {f"repeat_score_{i}": 0.0 for i in range(1, top + 1)} | \
               {f"repeat_period_{i}": 0.0 for i in range(1, top + 1)}
    a = np.frombuffer(s.encode(), dtype=np.uint8)
    scores = []
    for p in range(min_period, min(max_period, n // 2) + 1):
        scores.append((float((a[:-p] == a[p:]).mean()), p))
    scores.sort(reverse=True)
    scores += [(0.0, 0)] * top
    f = {}
    for i, (sc, p) in enumerate(scores[:top], 1):
        f[f"repeat_score_{i}"] = sc
        f[f"repeat_period_{i}"] = float(p)
    return f


def tools_rich(s):
    """Feature dict: whole-sequence tools, repeat spectrum, and terminal-vs-core
    tool outputs. Every value is intensive (does not grow with length)."""
    f = {f"all_{k}": v for k, v in _region_tools(s).items()}
    f.update(_repeat_scores(s))
    n = len(s)
    t = max(int(round(TERMINAL_FRACTION * n)), MIN_REGION)
    if n >= 3 * t:
        regions = {"nterm": s[:t], "core": s[t:n - t], "cterm": s[n - t:]}
    else:
        regions = {"nterm": s, "core": s, "cterm": s}
    keep = ["mean_hydropathy", "frac_positive", "frac_negative", "disorder_margin",
            "mean_alpha_propensity", "mean_beta_propensity", "beta_span_coverage",
            "poly_alanine_coverage", "GGX_repeat_coverage", "GPGXX_repeat_coverage"]
    for name, r in regions.items():
        rf = _region_tools(r)
        for k in keep:
            f[f"{name}_{k}"] = rf[k]
    return f


# ---------------------------------------------------------------------------
# Models and evaluation
# ---------------------------------------------------------------------------

def oof_predict_gbm(X, y, groups, folds=5, seed=0):
    pred = np.zeros_like(y, dtype=float)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=seed)
        pred[te] = m.fit(X[tr], y[tr]).predict(X[te])
    return pred


def paired_delta_ci(p_a, p_b, y, length, reps=1000, seed=0):
    """Bootstrap CI on partial_rho(a) - partial_rho(b), same resample for both."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        d.append(partial_rho(p_a[i], y[i], length[i]) - partial_rho(p_b[i], y[i], length[i]))
    point = partial_rho(p_a, y, length) - partial_rho(p_b, y, length)
    return {"delta": point, "ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]}


def run(df, out_stem, cluster_threshold=0.9, folds=5, targets=TARGETS, groups=None):
    """groups: CV groups (e.g. species for fiber labels); default is 3-mer
    similarity clusters, as in silk_regressor.py."""
    seqs = df.seq.tolist()
    length = np.array([len(s) for s in seqs], dtype=float)
    if groups is None:
        groups = kmer_clusters(seqs, threshold=cluster_threshold)
    groups = np.asarray(groups)
    n_clusters = len(set(groups))
    print(f"{len(seqs)} unique sequences, {n_clusters} CV groups, {folds}-fold grouped CV")
    if n_clusters < folds:
        raise ValueError(f"only {n_clusters} clusters for {folds} folds; raise --cluster-threshold")

    rich = pd.DataFrame([tools_rich(s) for s in seqs])
    rich = rich.loc[:, rich.std() > 0]  # drop features constant on this dataset
    names = list(rich.columns)
    T = rich.to_numpy()
    loglen = np.log10(length)[:, None]
    X = {"length": loglen,
         "comp": np.array([f_comp(s) for s in seqs]),
         "biotools": np.array([f_biotools(s) for s in seqs]),
         "tools": T,
         "tools+len": np.hstack([T, loglen]),
         "tools+len_gbm": np.hstack([T, loglen])}
    print(f"tools_rich: {len(names)} non-constant intensive features")

    oof = pd.DataFrame({"seq": seqs, "cluster": groups, "length": length})
    results, preds, decision, coefs = {}, {}, {}, {}
    print(f"\n{'features':<15}{'target':<17}{'rho [95% CI]':>22}{'partial|len [95% CI]':>26}")
    for t in targets:
        y = df[t].to_numpy()
        oof[t] = y
        preds[t] = {}
        for name, Xf in X.items():
            p = oof_predict_gbm(Xf, y, groups, folds) if name.endswith("_gbm") else oof_predict(Xf, y, groups, folds)
            preds[t][name] = p
            oof[f"pred_{t}__{name}"] = p
            m = results.setdefault(name, {})[t] = metrics(p, y, length)
            print(f"{name:<15}{t:<17}{m['rho']:+.2f} [{m['rho_ci95'][0]:+.2f},{m['rho_ci95'][1]:+.2f}]"
                  f"{m['partial_rho_given_length']:>+12.2f} [{m['partial_ci95'][0]:+.2f},{m['partial_ci95'][1]:+.2f}]")
        best_tools = max(["tools+len", "tools+len_gbm"],
                         key=lambda k: results[k][t]["partial_rho_given_length"])
        decision[t] = {"best_tool_model": best_tools,
                       "vs_length": paired_delta_ci(preds[t][best_tools], preds[t]["length"], y, length),
                       "vs_comp": paired_delta_ci(preds[t][best_tools], preds[t]["comp"], y, length),
                       "vs_old_biotools": paired_delta_ci(preds[t][best_tools], preds[t]["biotools"], y, length)}
        coefs[t] = sorted(((k, partial_rho(T[:, j], y, length)) for j, k in enumerate(names)),
                          key=lambda kv: -abs(kv[1]))

    print("\nstep-2 gate: paired bootstrap of partial rho differences (best tool model minus reference)")
    for t, d in decision.items():
        for ref in ("vs_length", "vs_comp", "vs_old_biotools"):
            v = d[ref]
            print(f"  {t:<17}{d['best_tool_model']:<15}{ref:<16}{v['delta']:+.2f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]")
    for t, c in coefs.items():
        print(f"\ntop single tool features by |partial rho given length|, {t}:")
        for k, v in c[:8]:
            print(f"  {v:+.2f}  {k}")

    oof.to_csv(f"{out_stem}_oof.csv", index=False)
    json.dump({"n_sequences": len(seqs), "n_clusters": n_clusters, "folds": folds,
               "cluster_threshold": cluster_threshold, "n_tool_features": len(names),
               "results": results, "decision": decision,
               "feature_partial_rho_given_length": {t: c[:25] for t, c in coefs.items()}},
              open(f"{out_stem}.json", "w"), indent=2)
    print(f"\nwrote {out_stem}_oof.csv, {out_stem}.json")
    return results, decision, coefs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-path", help="silkome CSV (seq, strength, toughness); omit for synthetic self-test")
    ap.add_argument("--out", default="silk_tool_model_results")
    ap.add_argument("--cluster-threshold", type=float, default=0.9)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--labels", choices=["chain", "fiber"], default="chain",
                    help="chain: per-chain strength/toughness (d5ma00154d1); "
                         "fiber: per-species fiber properties, species-grouped CV (d5ma00154d2)")
    args = ap.parse_args()

    if args.data_path and args.labels == "fiber":
        df = load_fiber_dataset(args.data_path)
        run(df, args.out, folds=args.folds, targets=FIBER_TARGETS, groups=df.species.to_numpy())
        return
    if args.data_path:
        run(load_dataset(args.data_path), args.out, args.cluster_threshold, args.folds)
        return

    print("No --data-path: synthetic self-test (strength = poly-Ala signal, toughness = length)\n")
    res, dec, coefs = run(synthetic_dataset(), os.path.join(tempfile.gettempdir(), "silk_tool_model_selftest"))
    top_strength = [k for k, _ in coefs["strength"][:5]]
    checks = [
        ("tool model finds the poly-Ala strength signal beyond length",
         res["tools+len"]["strength"]["partial_rho_given_length"] > 0.5),
        ("a poly-Ala tool feature is among the top-5 single features for strength",
         any("poly_alanine" in k for k in top_strength)),
        ("tools without length carry ~no toughness signal beyond length",
         abs(res["tools"]["log10_toughness"]["partial_rho_given_length"]) < 0.3),
        ("gate: tool model beats length on strength (CI excludes 0)",
         dec["strength"]["vs_length"]["ci95"][0] > 0),
    ]
    print()
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
