"""How much fiber-level signal is even there? Two diagnostics for the
measured-fiber benchmark (species_model.py), both API-free.

Motivation: every method tops out around partial Spearman +0.2-0.3, and
strength / Young's modulus sit at ~0 for all of them. Before tuning models,
ask whether that is a model ceiling or a data ceiling.

1. noise_floor(records)  -- from Spider Silkome Database records (one per
   measured individual, with per-individual fiber-replicate SDs and several
   individuals per species):
     - fiber-replicate measurement noise (reported SD / mean);
     - the leave-one-out GROUP-mean oracle: predict each individual by the
       mean of the OTHER individuals sharing its species (or genus). Its
       sequences are ~constant within a species, so this is the ceiling on
       what any sequence-based predictor can reach at the individual level;
     - the between-group share of (rank) variance at species / genus /
       family level, i.e. how much signal survives holding a clade out.

2. known_biology(df)  -- from lamm-mit/silkome-full-idv-grouped: hand-built
   mechanistic features over each individual's MaSp pool (MaSp2 fraction,
   proline / GPGXX density, poly-alanine run lengths), scored within families
   and pooled. Tests whether known silk biology carries within-family signal
   that the generic feature sets miss, or only the between-clade signal that
   family-held-out CV removes.

Usage:
  python3 benchmark_ceiling.py                                   # synthetic self-test
  python3 benchmark_ceiling.py --ssdb ssdb_mechanical_properties.json \\
      --data-path silkome-full-idv-grouped.parquet
"""

import argparse
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from species_model import MASP, load_idv_grouped

TARGETS = ["strength", "toughness", "E", "strain"]
# SSDB JSON field -> our name (value field, sd field)
SSDB_FIELDS = {
    "strength": ("tensile_strength", "tensile_strength_sd"),
    "toughness": ("toughness", "toughness_sd"),
    "E": ("youngs_modulus", "youngs_modulus_sd"),
    "strain": ("strain_at_break", "strain_at_break_sd"),
}


# ---------------------------------------------------------------------------
# Diagnostic 1: measurement-noise floor and the group-mean oracle ceiling
# ---------------------------------------------------------------------------

def _num(x):
    if x in (None, "ND", ""):
        return np.nan
    try:
        return float(str(x).replace("\u00b1", "").replace("+/-", ""))
    except ValueError:
        return np.nan


def load_ssdb(path):
    """Parse the SSDB mechanical-properties JSON (a list of per-individual records)."""
    return _parse_ssdb_records(json.load(open(path)))


def loo_group_oracle(df, key):
    """Predict each individual by the leave-one-out mean of its `key`-mates;
    pooled Spearman vs actual, over individuals whose group has >= 2 members."""
    out = {}
    for t in TARGETS:
        g = df.groupby(key)[t]
        pred = (g.transform("sum") - df[t]) / (g.transform("count") - 1)
        m = (g.transform("count") >= 2).values & np.isfinite(pred.values)
        out[t] = (float(spearmanr(pred[m], df[t][m])[0]) if m.sum() > 2 else float("nan"), int(m.sum()))
    return out


def between_group_share(df, key):
    """Share of total (rank) variance that lies between groups at `key` level."""
    out = {}
    for t in TARGETS:
        r = df[t].rank()
        out[t] = float(r.groupby(df[key]).transform("mean").var() / r.var())
    return out


def species_mean_labels(df):
    """Replace each row's targets by the mean over all rows of its species.

    The benchmark's recommended target is the species mean (ssdb_labels.py), so
    the ceiling and the variance decomposition have to be available on that
    target too -- on the raw per-individual labels they understate how much
    structure the denoised benchmark actually has between families."""
    out = df.copy()
    for t in TARGETS:
        out[t] = df.groupby("species")[t].transform("mean")
    return out


def noise_floor(df, verbose=True):
    res = {"n": len(df), "measurement_cv": {}, "oracle": {}, "between_group_share": {}}
    for t in TARGETS:
        cv = (df[t + "_sd"] / df[t]).replace([np.inf, -np.inf], np.nan).dropna()
        res["measurement_cv"][t] = float(cv.median()) if len(cv) else None
    for key in ["species", "genus"]:
        res["oracle"][key] = loo_group_oracle(df, key)
    for key in ["species", "genus", "family"]:
        res["between_group_share"][key] = between_group_share(df, key)
    if verbose:
        print(f"[1] noise floor & ceiling  ({len(df)} individuals, {df.species.nunique()} species, "
              f"{df.genus.nunique()} genera, {df.family.nunique()} families)\n")
        print("  fiber-replicate measurement noise (median SD/mean per individual):")
        print("   " + "  ".join(f"{t} {res['measurement_cv'][t]:.2f}" for t in TARGETS))
        print("\n  CEILING -- Spearman(leave-one-out group mean, individual): the most a predictor")
        print("  that is constant within the group can score at the individual level:")
        for key in ["species", "genus"]:
            o = res["oracle"][key]
            print(f"   {key:8} mean oracle: " + "  ".join(f"{t} {o[t][0]:+.2f}" for t in TARGETS))
        print("\n  between-group share of rank variance (what survives holding a clade out):")
        for key in ["species", "genus", "family"]:
            s = res["between_group_share"][key]
            print(f"   {key:8}: " + "  ".join(f"{t} {s[t]:.2f}" for t in TARGETS))
    return res


# ---------------------------------------------------------------------------
# Diagnostic 2: known-biology features, within families vs pooled
# ---------------------------------------------------------------------------

BIO_FEATURES = ["masp2_frac", "pro_frac", "gpgxx_per100", "polyA_mean", "polyA_max", "ala_frac", "gly_frac"]


def bio_features(seqs, cats):
    pairs = [(s, c) for s, c in zip(seqs, cats) if s]
    masp = [(s, c) for s, c in pairs if c in MASP] or pairs
    pool = "".join(s for s, _ in masp)
    L = len(pool) or 1
    runs = [len(m) for s, _ in masp for m in re.findall(r"A{2,}", s)]
    is2 = [("2" in c) for _, c in masp]  # MaSp2-type: proline-bearing, extensibility
    return {
        "masp2_frac": float(np.mean(is2)) if is2 else 0.0,
        "pro_frac": pool.count("P") / L,
        "gpgxx_per100": len(re.findall(r"GPG..", pool)) / L * 100,
        "polyA_mean": float(np.mean(runs)) if runs else 0.0,
        "polyA_max": float(max(runs)) if runs else 0.0,
        "ala_frac": pool.count("A") / L,
        "gly_frac": pool.count("G") / L,
    }


def _within_family(F, col, t, families):
    vals = [spearmanr(g[col], g[t])[0] for fam in families
            for g in [F[F.family == fam]] if g[col].nunique() > 1]
    return float(np.nanmean(vals)) if vals else float("nan")


def known_biology(df, min_family=8, verbose=True):
    F = pd.DataFrame([bio_features(s, c) for s, c in zip(df.seqs, df.cats)])
    F["family"] = df.family.values
    for t in TARGETS:
        F[t] = df[t].values
    fams = F.family.value_counts()
    big = fams[fams >= min_family].index
    res = {"n_families": int(len(big)), "n_individuals": int(F.family.isin(big).sum()),
           "within_family": {}, "pooled": {}}
    for col in BIO_FEATURES:
        res["within_family"][col] = {t: _within_family(F, col, t, big) for t in TARGETS}
        res["pooled"][col] = {t: float(spearmanr(F[col], F[t])[0]) for t in TARGETS}
    if verbose:
        print(f"[2] known-biology features  (within {len(big)} families with >= {min_family} "
              f"individuals, {res['n_individuals']} individuals)\n")
        for label, key in [("within-family mean", "within_family"), ("pooled (all individuals)", "pooled")]:
            print(f"  {label}:")
            print("    " + f"{'feature':13}" + "".join(f"{t:>11}" for t in TARGETS))
            for col in BIO_FEATURES:
                print("    " + f"{col:13}" + "".join(f"{res[key][col][t]:+11.2f}" for t in TARGETS))
            print()
    return res


# ---------------------------------------------------------------------------
# Self-test (synthetic, no files)
# ---------------------------------------------------------------------------

def _parse_ssdb_records(recs):
    """Same parse as load_ssdb, from an in-memory list of SSDB-shaped records."""
    rows = []
    for r in recs:
        row = dict(idv=r.get("individual_id"), family=r.get("family"), genus=r.get("genus"),
                   species=r.get("species"))
        for t, (v, sd) in SSDB_FIELDS.items():
            row[t], row[t + "_sd"] = _num(r.get(v)), _num(r.get(sd))
        rows.append(row)
    return pd.DataFrame(rows).dropna(subset=TARGETS).reset_index(drop=True)


def _synthetic_ssdb(seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    for sp in range(80):
        fam, genus = f"F{sp % 8}", f"G{sp % 20}"
        mean = {t: rng.normal() for t in TARGETS}
        for _ in range(rng.integers(1, 6)):  # several individuals per species
            rec = dict(individual_id=len(recs), family=fam, genus=genus, species=f"S{sp}")
            for t, (v, sd) in SSDB_FIELDS.items():
                rec[v] = 10 + mean[t] + rng.normal(0, 0.3)  # species mean + within-species noise
                rec[sd] = 1.5
            recs.append(rec)
    return _parse_ssdb_records(recs)


def _test_species_mean():
    df = pd.DataFrame({"species": ["a", "a", "b"], "genus": ["g", "g", "h"],
                       "family": ["f", "f", "f"],
                       **{t: [1.0, 3.0, 10.0] for t in TARGETS},
                       **{t + "_sd": [0.1, 0.1, 0.1] for t in TARGETS}})
    sm = species_mean_labels(df)
    for t in TARGETS:
        assert list(sm[t]) == [2.0, 2.0, 10.0], (t, list(sm[t]))
    assert list(df[TARGETS[0]]) == [1.0, 3.0, 10.0], "input must not be mutated"
    # within-species variance is gone, so the species share is exactly 1
    assert abs(between_group_share(sm, "species")[TARGETS[0]] - 1.0) < 1e-9
    return True


def self_test():
    from species_model import synthetic_dataset
    print("Synthetic self-test (no files).\n")
    ssdb = _synthetic_ssdb()
    assert _test_species_mean()
    print("  [PASS] species-mean relabelling collapses within-species variance")
    nf = noise_floor(ssdb)
    df = synthetic_dataset(n_genera=40)
    kb = known_biology(df, min_family=5)
    checks = [
        ("species oracle beats genus oracle (within-species signal exists)",
         np.nanmean([nf["oracle"]["species"][t][0] for t in TARGETS])
         > np.nanmean([nf["oracle"]["genus"][t][0] for t in TARGETS])),
        ("between-group share falls species > genus > family",
         all(nf["between_group_share"]["species"][t] > nf["between_group_share"]["genus"][t]
             > nf["between_group_share"]["family"][t] for t in TARGETS)),
        ("measurement CV computed for all targets",
         all(nf["measurement_cv"][t] is not None for t in TARGETS)),
        ("known-biology features score finite within-family values",
         all(np.isfinite(kb["within_family"]["pro_frac"][t]) for t in TARGETS)),
        ("poly-alanine tracks synthetic strength (which is built from it) pooled",
         kb["pooled"]["polyA_mean"]["strength"] > 0.2),
    ]
    print()
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    return all(ok for _, ok in checks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ssdb", help="SSDB mechanical_properties JSON (diagnostic 1)")
    ap.add_argument("--data-path", help="silkome-full-idv-grouped parquet (diagnostic 2)")
    ap.add_argument("--out", help="write results JSON")
    ap.add_argument("--labels", choices=["raw", "species_mean", "both"], default="both",
                    help="target for the ceiling/variance tables. 'raw' is the "
                         "per-individual measurement; 'species_mean' is the "
                         "benchmark's recommended denoised target.")
    args = ap.parse_args()

    if not args.ssdb and not args.data_path:
        sys.exit(0 if self_test() else 1)
    res = {}
    if args.ssdb:
        df = load_ssdb(args.ssdb)
        want = ["raw", "species_mean"] if args.labels == "both" else [args.labels]
        for lab in want:
            if len(want) > 1:
                print(f"--- labels: {lab} ---")
            d = df if lab == "raw" else species_mean_labels(df)
            r = noise_floor(d)
            res["noise_floor" if lab == "raw" else "noise_floor_species_mean"] = r
            print()
    if args.data_path:
        res["known_biology"] = known_biology(load_idv_grouped(args.data_path))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
