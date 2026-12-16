"""Lower-noise fiber labels by pooling Spider Silkome Database measurements.

The benchmark (species_model.py) has one measured individual per row, and
benchmark_ceiling.py showed the individual-level label is noisy: the
leave-one-out species-mean oracle caps at ~+0.25, because most variance is
within-species (measurement + biological) and unpredictable from sequence.

SSDB has more dragline measurements (446 samples, 393 with all four
properties) than the 270 that carry assembled sequences on Hugging Face.
The extra samples have no sequences we can use, but many share a species (or
genus) with a sequenced individual. This module averages ALL SSDB
measurements of a sequenced individual's species (or genus) into a
lower-noise label, and writes an enriched parquet that species_model.py can
read unchanged (same columns; only the four target columns are replaced).
It adds no families -- there are still 26 -- but denoises the target for the
66 of 224 species that have >= 2 SSDB measurements (104 extra records).

The HF `idv` equals the SSDB "IDV number" in each record's SEM image URL
(IDV<number>), so every sequenced individual is first matched to its own
SSDB record to confirm the labels line up; aggregation is then by taxon
name. Family-grouped CV stays valid: species and genus are nested within
family, so pooling within them never crosses a fold boundary.

Usage:
  python3 ssdb_labels.py                                   # synthetic self-test
  python3 ssdb_labels.py --hf silkome-full-idv-grouped.parquet \\
      --ssdb ssdb_mechanical_properties.json --level species --out silkome-species-labels.parquet
"""

import argparse
import json
import re
import sys

import numpy as np
import pandas as pd

TARGETS = ["strength", "toughness", "E", "strain"]
SSDB_VALUE_FIELD = {"strength": "tensile_strength", "toughness": "toughness",
                    "E": "youngs_modulus", "strain": "strain_at_break"}


def _num(x):
    if x in (None, "ND", ""):
        return np.nan
    try:
        return float(str(x).replace("\u00b1", "").replace("+/-", ""))
    except ValueError:
        return np.nan


def _taxon(s):
    return str(s).strip().lower()


def load_ssdb_measurements(path):
    """SSDB records -> DataFrame with idvnum (from the SEM image URL), taxon, four properties."""
    rows = []
    for r in json.load(open(path)):
        m = re.search(r"IDV(\d+)", str(r.get("semx2000_picture_url", "")))
        rows.append(dict(
            idvnum=int(m.group(1)) if m else None,
            family=r.get("family"), genus=_taxon(r.get("genus")), species=_taxon(r.get("species")),
            **{t: _num(r.get(f)) for t, f in SSDB_VALUE_FIELD.items()}))
    return pd.DataFrame(rows).dropna(subset=TARGETS).reset_index(drop=True)


def build_enriched(hf_path, ssdb_path, level="species"):
    """Return (hf dataframe with targets replaced by `level`-mean SSDB labels,
    stats dict). `level` is 'species' or 'genus'. Rows whose taxon has no SSDB
    measurement keep their original HF label."""
    if level not in ("species", "genus"):
        raise ValueError("level must be 'species' or 'genus'")
    hf = pd.read_parquet(hf_path)
    ss = load_ssdb_measurements(ssdb_path)
    key = (lambda g, s: (_taxon(g), _taxon(s))) if level == "species" else (lambda g, s: _taxon(g))
    groups = {}
    for r in ss.itertuples():
        groups.setdefault(key(r.genus, r.species), []).append([getattr(r, t) for t in TARGETS])
    agg = {k: np.mean(v, axis=0) for k, v in groups.items()}
    ncount = {k: len(v) for k, v in groups.items()}

    out = hf.copy()
    matched_self = len(set(hf["idv"].astype(int)) & set(ss.idvnum.dropna().astype(int)))
    new = {t: [] for t in TARGETS}
    nrec, n_enriched, n_fallback = [], 0, 0
    for r in hf.itertuples():
        k = key(r.genus, r.species)
        if k in agg:
            for j, t in enumerate(TARGETS):
                new[t].append(float(agg[k][j]))
            nrec.append(ncount[k])
            n_enriched += (ncount[k] > 1)
        else:  # taxon not in SSDB (shouldn't happen for the 270): keep HF label
            for t in TARGETS:
                new[t].append(float(getattr(r, t)))
            nrec.append(0)
            n_fallback += 1
    for t in TARGETS:
        out[t] = new[t]
    out[f"n_label_records_{level}"] = nrec
    stats = dict(level=level, n_rows=len(out), matched_self=matched_self,
                 n_taxa_with_replicates=n_enriched, n_fallback=n_fallback,
                 median_records_per_row=float(np.median(nrec)), max_records=int(max(nrec)))
    return out, stats


def _synthetic(tmp):
    """Write a tiny HF-shaped parquet and SSDB JSON; species B has a noisy
    extra measurement whose mean differs from its single sequenced individual."""
    import os
    hf = pd.DataFrame({
        "idv": [10, 20, 30], "sequences": [["AAAA"], ["GGGG"], ["PPPP"]],
        "sequence_categories": [["MaSp1"], ["MaSp2"], ["MaSp1"]],
        "family": ["F1", "F1", "F2"], "genus": ["Ga", "Gb", "Gc"], "species": ["sa", "sb", "sc"],
        "strength": [1.0, 2.0, 3.0], "toughness": [0.1, 0.2, 0.3], "E": [5.0, 6.0, 7.0],
        "strain": [10.0, 20.0, 30.0]})
    hf_path = os.path.join(tmp, "hf.parquet")
    hf.to_parquet(hf_path)
    recs = [
        dict(semx2000_picture_url="IDV10.jpg", family="F1", genus="Ga", species="sa",
             tensile_strength="1.0", toughness="0.1", youngs_modulus="5.0", strain_at_break="10.0"),
        dict(semx2000_picture_url="IDV20.jpg", family="F1", genus="Gb", species="sb",
             tensile_strength="2.0", toughness="0.2", youngs_modulus="6.0", strain_at_break="20.0"),
        dict(semx2000_picture_url="IDV99.jpg", family="F1", genus="Gb", species="sb",  # extra, unsequenced
             tensile_strength="4.0", toughness="0.4", youngs_modulus="8.0", strain_at_break="40.0"),
        dict(semx2000_picture_url="IDV30.jpg", family="F2", genus="Gc", species="sc",
             tensile_strength="3.0", toughness="0.3", youngs_modulus="7.0", strain_at_break="30.0"),
    ]
    ssdb_path = os.path.join(tmp, "ssdb.json")
    json.dump(recs, open(ssdb_path, "w"))
    return hf_path, ssdb_path


def self_test():
    import tempfile
    print("Synthetic self-test.\n")
    tmp = tempfile.mkdtemp()
    hf_path, ssdb_path = _synthetic(tmp)
    sp, st = build_enriched(hf_path, ssdb_path, "species")
    ge, gt = build_enriched(hf_path, ssdb_path, "genus")
    print("species-level stats:", st)
    row_b = sp[sp.species == "sb"].iloc[0]
    checks = [
        ("all 3 individuals matched to their own SSDB record", st["matched_self"] == 3),
        ("species sb label averaged over its 2 SSDB records (strength 2.0,4.0 -> 3.0)",
         abs(row_b.strength - 3.0) < 1e-9 and row_b.n_label_records_species == 2),
        ("species sa (one record) unchanged", abs(sp[sp.species == "sa"].iloc[0].strength - 1.0) < 1e-9),
        ("exactly one taxon had replicates", st["n_taxa_with_replicates"] == 1),
        ("sequences and taxonomy columns preserved", list(sp["sequences"].iloc[0]) == ["AAAA"]
         and "family" in sp and len(sp) == 3),
        ("genus level aggregates the same way for Gb", abs(ge[ge.genus == "Gb"].iloc[0].strength - 3.0) < 1e-9),
        ("no fallback rows (every taxon present in SSDB)", st["n_fallback"] == 0),
    ]
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    return all(ok for _, ok in checks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", help="silkome-full-idv-grouped parquet")
    ap.add_argument("--ssdb", help="SSDB mechanical_properties JSON")
    ap.add_argument("--level", choices=["species", "genus"], default="species")
    ap.add_argument("--out", help="output enriched parquet path")
    args = ap.parse_args()

    if not (args.hf and args.ssdb):
        sys.exit(0 if self_test() else 1)
    df, stats = build_enriched(args.hf, args.ssdb, args.level)
    print(json.dumps(stats, indent=2))
    if args.out:
        df.to_parquet(args.out)
        print(f"wrote {args.out} ({len(df)} rows, {args.level}-mean labels)")


if __name__ == "__main__":
    main()
