"""Score per-chain LLM trace predictions against measured dragline fiber
properties, per individual, with the family-grouped evaluation of
species_model.py.

The traces (e.g. orpo_pairs_n500_backfilled.json) predict strength and
toughness for ~125-residue fragments from d5ma00154d1. Those fragments are
substrings of the full silkome sequences in lamm-mit/silkome-full-idv-grouped,
so each fragment is mapped to every measured individual whose sequences
contain it, and an individual's LLM prediction is the mean over its mapped
fragments (and over completions), separately per trace kind
(grounded_prompt = tools shown, shortcut_prompt = tools withheld).

Metrics, all on the individuals the traces cover:
  rho_family_folds  within-fold Spearman using species_model's family folds
                    (5 folds x 5 repeats, same seeds), so the numbers sit next
                    to the README's family-CV table. Bootstrap CI over
                    individuals.
  partial           the same, partialling out log n_seqs (the clade shortcut).
  within_family     mean Spearman inside each family with >= 8 covered
                    individuals (no between-family signal at all).
  pooled            plain Spearman over all covered individuals (leaky:
                    between-family differences count).
Comparators on the same individuals: n_seqs; the mean d1 per-chain label of
the mapped fragments (what a perfect per-chain predictor would score); and,
if --oof is given, species_model out-of-fold predictions (family CV).

Usage:
  python3 llm_species_eval.py                       # synthetic self-test
  python3 llm_species_eval.py --traces orpo_pairs_n500_backfilled.json \\
      --data-path silkome-full-idv-grouped.parquet --chain-labels d5ma00154d1_suppl.csv \\
      --oof species_model_results_family_esm35M_oof.csv
"""

import argparse
import ast
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from silk_regressor import partial_rho
from species_model import boot_ci, group_folds, load_idv_grouped, within_fold

LLM_TARGETS = ["strength", "toughness"]  # what the traces predict
FIBER_TARGETS = ["strength", "toughness", "E", "strain"]


def load_traces(path):
    """One row per completion: seq, kind, predicted strength/toughness."""
    J = json.load(open(path))
    rows = []
    for t in J["scored_traces"]:
        md = t["metadata"] if isinstance(t["metadata"], dict) else ast.literal_eval(t["metadata"])
        p = md.get("predicted") or {}
        rows.append(dict(seq=md["sequence"], kind=md["trace_kind"],
                         strength=p.get("strength"), toughness=p.get("toughness")))
    return pd.DataFrame(rows)


def fragment_map(fragments, df):
    """fragment -> list of individual row indices whose sequences contain it."""
    joined = ["\n".join(s for s in ss if s) for ss in df.seqs]
    return {f: [i for i, j in enumerate(joined) if f in j] for f in fragments}


def per_individual(values, fmap, n):
    """values: dict fragment -> value. Mean over each individual's mapped fragments (NaN if none)."""
    acc = [[] for _ in range(n)]
    for f, v in values.items():
        if v is None or not np.isfinite(v):
            continue
        for i in fmap.get(f, []):
            acc[i].append(v)
    return np.array([np.mean(a) if a else np.nan for a in acc])


def family_folds(df, folds=5, repeats=5, seed=0):
    """species_model.cv_predict's fold assignment on the full dataset."""
    return np.stack([group_folds(df.family.values, folds, seed + r) for r in range(repeats)])


def score(pred, y, z, fold_id, family, min_family=8, reps=300):
    idx = np.where(np.isfinite(pred) & np.isfinite(y))[0]
    P = np.tile(pred, (fold_id.shape[0], 1))
    rf = lambda ii: within_fold(P, fold_id, y, idx=ii)
    pf = lambda ii: within_fold(P, fold_id, y, z, idx=ii)
    fams = [f for f in np.unique(family[idx]) if (family[idx] == f).sum() >= min_family]
    wf = {f: spearmanr(pred[idx][family[idx] == f], y[idx][family[idx] == f])[0] for f in fams}
    return dict(
        n=int(len(idx)),
        rho_family_folds=rf(idx), rho_ci95=boot_ci(lambda b: rf(idx[b]), len(idx), reps),
        partial_given_n_seqs=pf(idx), partial_ci95=boot_ci(lambda b: pf(idx[b]), len(idx), reps),
        within_family=float(np.nanmean(list(wf.values()))) if wf else None,
        within_family_by_family={f: float(v) for f, v in wf.items()},
        pooled=float(spearmanr(pred[idx], y[idx])[0]),
    )


def evaluate(df, traces, chain_labels=None, oof=None, out=None, reps=300):
    fmap = fragment_map(traces.seq.unique(), df)
    unmatched = sum(not v for v in fmap.values())
    n = len(df)
    n_seqs = np.array([np.log(sum(1 for s in ss if s)) for ss in df.seqs])
    fold_id = family_folds(df)
    family = df.family.values

    preds = {}
    for kind, g in traces.groupby("kind"):
        m = g.groupby("seq")[LLM_TARGETS].mean()
        for t in LLM_TARGETS:
            preds[f"llm_{kind}:{t}"] = per_individual(m[t].to_dict(), fmap, n)
    covered = np.isfinite(next(iter(preds.values())))
    preds["n_seqs"] = np.where(covered, n_seqs, np.nan)
    if chain_labels is not None:
        c = chain_labels.groupby("seq")[LLM_TARGETS].mean()
        for t in LLM_TARGETS:
            preds[f"chain_label:{t}"] = np.where(covered, per_individual(c[t].to_dict(), fmap, n), np.nan)
    if oof is not None:
        o = oof.assign(idv=oof.idv.astype(str)).set_index("idv").reindex(df.idv.astype(str))
        for col in o.columns:
            if col.startswith("pred_"):
                t, model = col[len("pred_"):].split("__", 1)
                preds[f"species_model[{model}]:{t}"] = np.where(covered, o[col].values, np.nan)

    print(f"{len(fmap)} trace fragments, {unmatched} not found in any individual; "
          f"{covered.sum()} individuals covered, {len(np.unique(family[covered]))} families "
          f"({pd.Series(family[covered]).value_counts().head(3).to_dict()})")
    results = {}
    print(f"\n{'predictor':40} {'target':10} {'rho (family folds)':>22} {'partial | n_seqs':>22} "
          f"{'within-family':>14} {'pooled':>7}")
    for name, p in preds.items():
        pt = name.split(":")[1] if ":" in name else None
        for t in FIBER_TARGETS:
            # LLM / chain-label strength vs fiber strength etc.; n_seqs and species_model on their own target
            if pt is not None and pt != t:
                continue
            r = score(p, df[t].values.astype(float), n_seqs, fold_id, family, reps=reps)
            results[f"{name.split(':')[0]}|{t}"] = r
            wf = f"{r['within_family']:+.2f}" if r["within_family"] is not None else "   n/a"
            print(f"{name.split(':')[0]:40} {t:10} {r['rho_family_folds']:+.2f} "
                  f"[{r['rho_ci95'][0]:+.2f},{r['rho_ci95'][1]:+.2f}]   "
                  f"{r['partial_given_n_seqs']:+.2f} [{r['partial_ci95'][0]:+.2f},{r['partial_ci95'][1]:+.2f}]"
                  f"   {wf:>12} {r['pooled']:+.2f}")
    if out:
        json.dump(dict(n_covered=int(covered.sum()), unmatched_fragments=unmatched, results=results),
                  open(out, "w"), indent=2)
        print(f"\nwrote {out}")
    return results


def synthetic(seed=0):
    """Individuals in 4 families; fragments are substrings; LLM 'good' tracks
    strength within families, LLM 'bad' is noise."""
    rng = np.random.default_rng(seed)
    AA = "ACDEFGHIKLMNPQRSTVWY"
    rows, frags = [], {}
    for i in range(120):
        fam = f"F{i % 4}"
        strength = rng.normal() + (i % 4)
        seqs = ["".join(rng.choice(list(AA), 200)) for _ in range(rng.integers(1, 4))]
        rows.append(dict(idv=i, seqs=seqs, cats=["MaSp1"] * len(seqs), family=fam, genus=fam, species=fam,
                         strength=strength, toughness=rng.normal(), E=rng.normal(), strain=rng.normal()))
        for s in seqs:
            frags[s[50:150]] = strength
    df = pd.DataFrame(rows)
    tr = []
    for f, s in frags.items():
        for kind, v in [("grounded_prompt", s + rng.normal(0, 0.5)), ("shortcut_prompt", rng.normal())]:
            tr.append(dict(seq=f, kind=kind, strength=v, toughness=rng.normal()))
    tr.append(dict(seq="Z" * 100, kind="grounded_prompt", strength=1.0, toughness=1.0))  # unmatched
    return df, pd.DataFrame(tr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", help="scored-trace JSON (scored_traces[].metadata.predicted); omit for self-test")
    ap.add_argument("--data-path", default="silkome-full-idv-grouped.parquet")
    ap.add_argument("--chain-labels", help="d5ma00154d1_suppl.csv, for the per-chain label comparator")
    ap.add_argument("--oof", help="species_model *_oof.csv (family CV) to compare on the same individuals")
    ap.add_argument("--out", default="llm_species_eval_results.json")
    ap.add_argument("--bootstrap", type=int, default=300)
    args = ap.parse_args()

    if args.traces:
        chain = None
        if args.chain_labels:
            chain = pd.read_csv(args.chain_labels, usecols=lambda c: c != "force_vector")
        oof = pd.read_csv(args.oof) if args.oof else None
        evaluate(load_idv_grouped(args.data_path), load_traces(args.traces), chain, oof, args.out,
                 args.bootstrap)
        return

    print("No --traces: synthetic self-test.\n")
    df, tr = synthetic()
    r = evaluate(df, tr, reps=50)
    g, s = r["llm_grounded_prompt|strength"], r["llm_shortcut_prompt|strength"]
    checks = [
        ("all 120 individuals covered; the unmatched fragment is dropped", g["n"] == 120),
        ("tracking LLM scores well within families", g["within_family"] > 0.6),
        ("... and under family folds", g["rho_family_folds"] > 0.6),
        ("noise LLM scores ~0", abs(s["rho_family_folds"]) < 0.2 and abs(s["within_family"]) < 0.2),
    ]
    print()
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
