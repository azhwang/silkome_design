#!/usr/bin/env python3
"""Does the toughness signal live in the terminal domain or in the repeat flank?

The benchmark's headline result is MaSp sequence -> dragline toughness at
family-held-out rho +0.33 (ESM-2 35M, species-mean labels). `extended_benchmark`
established that every SSDB record is a spidroin N- or C-terminal domain WITH
whatever flanking repeat the assembly caught -- never a full-length spidroin.
That leaves the headline number ambiguous, because the two parts of a record
have opposite expected roles:

* terminal domains (NTD/CTD) are the standard markers for spidroin phylogeny,
  so a signal carried there is a clade label in disguise -- the same thing the
  n_seqs shortcut was;
* the repeat flank is where poly-alanine crystallites and GPGXX elastic turns
  live, i.e. the textbook structural basis of dragline mechanics, so a signal
  carried there is mechanistic.

This module splits every benchmark sequence into those two parts and scores
them separately through the published protocol, so the question is answered
with the data already in hand.

The split needs no alignment or HMM. The FASTA header's 8th field labels each
record NTD or CTD, which fixes WHICH end the conserved domain sits at, and the
domains have canonical lengths (NTD ~130 aa, CTD ~100 aa). The cut is therefore
a fixed offset from the labelled end, with no fitting and no labels involved --
and it is self-validating: repeat motifs should be absent from the domain side
and dense on the flank side. On the real data that check comes out at 0.000 vs
0.182 motif coverage, so the cut lands where it should. `--sensitivity` re-runs
the whole comparison at several domain lengths to show the answer does not hang
on the exact offset.

Two analyses, each scored by `species_model.run` so the CV, the partial-rho
control and the family-wise permutation null are identical to the published
numbers:

  A. all 270 individuals x {whole record, domain only, flank only}
     -- the phylogeny-vs-mechanics test.
  B. the 216 individuals that have BOTH an NTD and a CTD record,
     x {whole, NTD only, CTD only} -- which terminus, on a common row set.

Every variant shares ONE base block (log n_seqs and the length summaries built
from the FULL MaSp pool), so the only thing that differs between cells is the
sequence content being represented, not the shortcut features beside it.

    python3 domain_split.py                     # self-test, no data needed
    python3 domain_split.py --fasta prot.fasta --data-path sp_labels.parquet \
        --esm-model esm2_t12_35M_UR50D --cv family
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import bio_tools as bt

# Canonical spidroin terminal-domain lengths (residues). The NTD is the longer
# and more strongly conserved of the two.
DOMAIN_LEN = {"NTD": 130, "CTD": 100}
# A record must keep at least this much flank to contribute a flank sequence;
# below it the "flank" would be a fragment too short to represent.
MIN_FLANK = 50
# Repeat motifs that define the amorphous/crystalline repeat region. Taken from
# bio_tools so this module and the tool features speak the same vocabulary.
REPEAT_MOTIFS = ("poly_alanine", "GPGXX_repeat")

AA = "ACDEFGHIKLMNPQRSTVWY"


def region_map(fasta):
    """seq -> 'NTD'/'CTD'. Sequences whose copies disagree are dropped rather
    than guessed; on the real FASTA none do."""
    seen = {}
    for s, r in zip(fasta.seq, fasta.region):
        if r in DOMAIN_LEN:
            seen.setdefault(s, set()).add(r)
    return {s: next(iter(v)) for s, v in seen.items() if len(v) == 1}


def repeat_density(seq, motifs=REPEAT_MOTIFS):
    """Fraction of residues covered by a repeat motif. Used to validate the cut,
    never as a feature."""
    if not seq:
        return float("nan")
    cov = np.zeros(len(seq), bool)
    for name in motifs:
        for m in bt._MOTIF_PATTERNS[name].finditer(seq):
            cov[m.start():m.end()] = True
    return float(cov.mean())


def split_record(seq, region, domain_len=None):
    """(domain, flank). The domain is a fixed offset from the labelled terminus;
    the flank is the remainder, or '' when the record is too short to spare one.

    A record shorter than the domain length is all domain and no flank -- it is
    a bare terminal domain the assembly caught without repeat."""
    dl = (domain_len or DOMAIN_LEN)[region] if isinstance(domain_len or DOMAIN_LEN, dict) \
        else domain_len
    if len(seq) < dl + MIN_FLANK:
        return seq, ""
    return (seq[:dl], seq[dl:]) if region == "NTD" else (seq[-dl:], seq[:-dl])


def masp_pool(row):
    """One individual's MaSp sequences, or all of them if it has no MaSp --
    exactly species_model.masp_sequences' per-row rule."""
    from species_model import MASP
    pairs = [(s, c) for s, c in zip(row["seqs"], row["cats"]) if s]
    return [s for s, c in pairs if c in MASP] or [s for s, _ in pairs]


def build_variants(df, reg, domain_len=None):
    """Per-row sequence lists for each variant, plus the shared base block.

    Returns (pools, base, n_seqs, report). `pools[variant][i]` is the list of
    sequences representing row i under that variant; a row with no sequence for
    a variant gets an empty list, which `esm_block`/`comp_block` render as a
    zero vector (and which `rows_with` can filter out)."""
    dl = domain_len or DOMAIN_LEN
    pools = {k: [] for k in ("whole", "domain", "flank", "ntd", "ctd")}
    base, unknown = [], 0
    for _, row in df.iterrows():
        pool = masp_pool(row)
        dom, flk, ntd, ctd = [], [], [], []
        for s in pool:
            r = reg.get(s)
            if r is None:
                unknown += 1
                continue
            d, f = split_record(s, r, dl)
            dom.append(d)
            if f:
                flk.append(f)
            (ntd if r == "NTD" else ctd).append(s)
        pools["whole"].append(pool)
        pools["domain"].append(dom)
        pools["flank"].append(flk)
        pools["ntd"].append(ntd)
        pools["ctd"].append(ctd)
        L = np.array([len(s) for s in pool], float)
        base.append([np.log(len(pool)), np.log10(L).mean(), np.log10(L).max()])
    base = np.array(base)
    report = {"rows": len(df), "unmatched_sequences": unknown,
              **{f"rows_with_{k}": int(sum(1 for p in v if p)) for k, v in pools.items()}}
    return pools, base, base[:, 0], report


def rows_with(pools, variants):
    """Index of rows that have at least one sequence under every named variant."""
    n = len(pools[variants[0]])
    return np.array([i for i in range(n) if all(pools[v][i] for v in variants)])


def esm_block(pool_lists, emb):
    """Length-weighted mean embedding per row -- the pooling `embed_pooling`
    found best. An empty list yields zeros."""
    dim = len(next(iter(emb.values())))
    out = []
    for seqs in pool_lists:
        if not seqs:
            out.append(np.zeros(dim))
            continue
        L = np.array([len(s) for s in seqs], float)
        out.append(np.average(np.stack([emb[s] for s in seqs]), axis=0, weights=L))
    return np.array(out)


def comp_block(pool_lists):
    """Residue composition of the pooled sequence, the non-ESM corroboration."""
    out = []
    for seqs in pool_lists:
        if not seqs:
            out.append(np.zeros(len(AA)))
            continue
        joined = "".join(seqs)
        out.append(np.array([joined.count(a) for a in AA], float) / max(len(joined), 1))
    return np.array(out)


def validate_split(pools, reg):
    """Repeat-motif coverage on each side of the cut. The domain side should be
    near zero and the flank side clearly positive; if that is not so, the cut is
    in the wrong place and the comparison downstream is meaningless."""
    dom = [s for p in pools["domain"] for s in p]
    flk = [s for p in pools["flank"] for s in p]
    d = float(np.mean([repeat_density(s) for s in dom])) if dom else float("nan")
    f = float(np.mean([repeat_density(s) for s in flk])) if flk else float("nan")
    return {"domain_motif_density": d, "flank_motif_density": f,
            "n_domain": len(set(dom)), "n_flank": len(set(flk)),
            "median_domain_len": int(np.median([len(s) for s in dom])) if dom else 0,
            "median_flank_len": int(np.median([len(s) for s in flk])) if flk else 0}


def all_sequences(pools):
    return sorted({s for v in pools.values() for p in v for s in p})


def ensure_embeddings(need, cache, model):
    """Embed only what the cache lacks and merge it back in.

    `silk_regressor.esm_embeddings` is all-or-nothing: hand it a list with one
    missing sequence and it re-embeds every one. The sensitivity sweep changes
    both the domain and the flank string at each cut length, so going through
    that path once per length would re-embed the whole growing set each time.
    Embedding the difference and merging keeps the sweep to a single pass."""
    have = {}
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        have = dict(zip(z["seqs"], z["emb"]))
    missing = sorted(set(need) - set(have))
    if missing:
        from silk_regressor import esm_embeddings
        print(f"embedding {len(missing)} new sequences (cache holds {len(have)}) "
              f"-> {cache}", file=sys.stderr, flush=True)
        E = esm_embeddings(missing, model)  # no cache_path: embed exactly these
        have.update(zip(missing, E))
        keys = list(have)
        np.savez(cache, seqs=np.array(keys, dtype=object),
                 emb=np.stack([have[k] for k in keys]))
    return have


# ---------------------------------------------------------------------------


def self_test():
    """Synthetic records with a known layout: a repeat-free 'domain' at the
    labelled end and a poly-A/GPGXX repeat block on the other side."""
    dom_n = "M" + "KLWSTVLCA" * 14 + "QRT"            # 130 aa, no repeat motifs
    dom_c = "DSWNTVKLMC" * 10                          # 100 aa, no repeat motifs
    rep = ("AAAAAA" + "GPGQQGPGGY") * 12
    ntd_rec, ctd_rec = dom_n[:130] + rep, rep + dom_c[:100]

    d, f = split_record(ntd_rec, "NTD")
    checks = [("NTD split recovers the domain at the N-terminus", d == ntd_rec[:130]),
              ("NTD split recovers the repeat flank", f == rep)]
    d2, f2 = split_record(ctd_rec, "CTD")
    checks += [("CTD split recovers the domain at the C-terminus", d2 == ctd_rec[-100:]),
               ("CTD split recovers the repeat flank", f2 == rep)]
    short = "AAAAAGPGQQ"
    checks.append(("a record too short to spare a flank yields no flank",
                   split_record(short, "NTD") == (short, "")))
    checks.append(("repeat motifs are absent from the domain side",
                   repeat_density(d) == 0.0 and repeat_density(d2) == 0.0))
    checks.append(("repeat motifs are dense on the flank side", repeat_density(f) > 0.5))

    df = pd.DataFrame({"seqs": [[ntd_rec, ctd_rec], [ntd_rec]],
                       "cats": [["MaSp1", "MaSp2"], ["MaSp1"]]})
    reg = {ntd_rec: "NTD", ctd_rec: "CTD"}
    pools, base, ns, rep_ = build_variants(df, reg)
    checks += [("every row keeps its whole-record pool", rep_["rows_with_whole"] == 2),
               ("the NTD-only pool drops the CTD record", pools["ntd"][0] == [ntd_rec]),
               ("rows_with finds the row that has both termini",
                list(rows_with(pools, ["ntd", "ctd"])) == [0]),
               ("the base block is shared, not per-variant", base.shape == (2, 3))]
    emb = {s: np.random.default_rng(0).normal(size=8) for s in all_sequences(pools)}
    E = esm_block(pools["flank"], emb)
    checks.append(("an empty pool embeds as zeros, not an error",
                   E.shape == (2, 8) and np.isfinite(E).all()))
    C = comp_block(pools["domain"])
    checks.append(("composition rows sum to 1 where a pool exists",
                   abs(C[0].sum() - 1) < 1e-9))

    print("domain_split self-test\n")
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    v = validate_split(pools, reg)
    print(f"\n  synthetic motif density: domain {v['domain_motif_density']:.3f} "
          f"flank {v['flank_motif_density']:.3f}")
    return all(ok for _, ok in checks)


def run_analyses(df, pools, base, n_seqs, emb, out_stem, cv, folds, repeats, n_perm):
    """Analysis A (whole/domain/flank, all rows) and B (whole/NTD/CTD, rows that
    have both termini). Each is one `species_model.run`, so its permutation null
    is family-wise over exactly the cells it contains."""
    from species_model import run as sm_run
    results = {}

    def block(variant, idx):
        return {f"esm_{variant}": np.hstack([esm_block([pools[variant][i] for i in idx], emb),
                                             base[idx]]),
                f"comp_{variant}": np.hstack([comp_block([pools[variant][i] for i in idx]),
                                              base[idx]])}

    for name, variants, need in [("A_domain_vs_flank", ["whole", "domain", "flank"],
                                  ["whole", "domain", "flank"]),
                                 ("B_ntd_vs_ctd", ["whole", "ntd", "ctd"], ["ntd", "ctd"])]:
        idx = rows_with(pools, need)
        sub = df.iloc[idx].reset_index(drop=True)
        X = {}
        for v in variants:
            X.update(block(v, idx))
        print(f"\n=== {name}: {len(sub)} rows, {sub.family.nunique()} families, "
              f"{len(X)} cells ===", flush=True)
        res, null = sm_run(sub, f"{out_stem}_{name}_{cv}", cv=cv, folds=folds,
                           repeats=repeats, n_perm=n_perm, X=X, n_seqs=n_seqs[idx])
        results[name] = {"n": int(len(sub)), "families": int(sub.family.nunique()),
                         "null95": float(np.percentile(null, 95)) if len(null) else None,
                         "cells": {m: {t: {k: v for k, v in r.items()
                                           if not isinstance(v, list)}
                                       for t, r in tt.items()} for m, tt in res.items()}}
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", help="SSDB spider-silkome-database.v1.prot.fasta")
    ap.add_argument("--data-path", help="sp_labels.parquet (species-mean labels)")
    ap.add_argument("--embeddings", help="npz cache covering every variant sequence")
    ap.add_argument("--esm-model", default="esm2_t12_35M_UR50D")
    ap.add_argument("--cv", choices=["genus", "family"], default="family")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--permutations", type=int, default=50)
    ap.add_argument("--sensitivity", default="",
                    help="comma-separated NTD domain lengths to re-run analysis A at "
                         "(CTD scales by the same ratio), e.g. 100,130,160")
    ap.add_argument("--out", default="domain_split_results")
    a = ap.parse_args()

    if not (a.fasta and a.data_path):
        sys.exit(0 if self_test() else 1)

    from extended_benchmark import parse_fasta
    from species_model import load_idv_grouped

    fasta = parse_fasta(a.fasta)
    reg = region_map(fasta)
    df = load_idv_grouped(a.data_path)
    pools, base, n_seqs, report = build_variants(df, reg)
    val = validate_split(pools, reg)
    print(json.dumps({**report, **val}, indent=1), flush=True)
    if not (val["domain_motif_density"] < 0.02 <= val["flank_motif_density"]):
        sys.exit("cut rejected: repeat motifs are not separated by it")

    # Build every cut length up front so the whole sweep needs ONE embedding
    # pass over the union of sequences it will ever ask for.
    sens_lens = [int(x) for x in a.sensitivity.split(",") if x.strip()] if a.sensitivity else []
    sens = {}
    for ntd_len in sens_lens:
        dl = {"NTD": ntd_len,
              "CTD": int(round(ntd_len * DOMAIN_LEN["CTD"] / DOMAIN_LEN["NTD"]))}
        sens[ntd_len] = (dl,) + build_variants(df, reg, dl)

    need = set(all_sequences(pools))
    for _, p2, _, _, _ in sens.values():
        need |= set(all_sequences(p2))
    cache = a.embeddings or f"esm_domsplit_{a.esm_model}.npz"
    emb = ensure_embeddings(sorted(need), cache, a.esm_model)

    out = {"model": a.esm_model, "cv": a.cv, "split": {**report, **val},
           "domain_len": DOMAIN_LEN,
           "analyses": run_analyses(df, pools, base, n_seqs, emb, a.out, a.cv,
                                    a.folds, a.repeats, a.permutations)}

    if sens:
        # Does the answer hang on the exact offset? Same rows, same base block,
        # same protocol -- only where the cut falls changes. No permutation null
        # here: these are a robustness sweep around analysis A, not new claims.
        from species_model import run as sm_run
        out["sensitivity"] = {}
        for ntd_len, (dl, p2, b2, ns2, rep2) in sorted(sens.items()):
            val2 = validate_split(p2, reg)
            idx = rows_with(p2, ["whole", "domain", "flank"])
            X = {f"esm_{v}": np.hstack([esm_block([p2[v][i] for i in idx], emb), b2[idx]])
                 for v in ("whole", "domain", "flank")}
            print(f"\n=== sensitivity NTD={dl['NTD']} CTD={dl['CTD']}: {len(idx)} rows, "
                  f"domain motif {val2['domain_motif_density']:.3f} / flank "
                  f"{val2['flank_motif_density']:.3f} ===", flush=True)
            res, _ = sm_run(df.iloc[idx].reset_index(drop=True),
                            f"{a.out}_sens{ntd_len}_{a.cv}", cv=a.cv, folds=a.folds,
                            repeats=a.repeats, n_perm=0, X=X, n_seqs=ns2[idx])
            out["sensitivity"][f"NTD{dl['NTD']}_CTD{dl['CTD']}"] = {
                "rows": int(len(idx)),
                "domain_motif_density": val2["domain_motif_density"],
                "flank_motif_density": val2["flank_motif_density"],
                "median_domain_len": val2["median_domain_len"],
                "median_flank_len": val2["median_flank_len"],
                "cells": {m: {t: round(r["rho"], 3) for t, r in tt.items()}
                          for m, tt in res.items()}}

    with open(f"{a.out}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {a.out}.json")


if __name__ == "__main__":
    main()
