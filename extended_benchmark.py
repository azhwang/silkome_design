#!/usr/bin/env python3
"""Extend the measured-fiber benchmark with SSDB's public spidroin FASTA.

The benchmark covers 270 individuals that have BOTH a measured dragline and
per-individual silkome sequences (the HF packaging). SSDB measured 391
individuals in total, so 121 were unusable for want of sequence. This module
recovers most of them from SSDB's bulk FASTA download, which the About page
publishes and which the API does not expose:

    https://spider-silkome-db-bucket.s3.ap-northeast-1.amazonaws.com/fasta/
        spider-silkome-database.v1.prot.fasta

Facts established before writing this (each is asserted or reported by the
code, not assumed):

* The FASTA holds 11,155 spidroin records over 74 families, headers
  `id|internal_id|family|genus|species|gene|protein|region`.
* The second header field is NOT an NCBI taxid -- it does not intersect either
  SSDB's own organism taxids or the HF `ncbi` column. Join on genus+species.
* Every record is an NTD or a CTD: the FASTA carries terminal domains (with
  whatever flanking repeat the assembly caught), never a full spidroin.
* All 1,192 MaSp sequences the benchmark uses appear VERBATIM in this FASTA,
  and every individual's HF set is identical to (75) or a strict subset of
  (158) its species' FASTA pool -- never a superset. So the FASTA is the
  species-level pool and the HF data is a per-individual subset of it.

Consequence for the extension: for the added individuals there is no
per-individual sequence, only the species pool. Mixing granularities would
confound "new rows" with "pooled sequence", so `--pool species` puts EVERY row
on the species pool, old and new alike, and the 270-only run is the control
that says whether pooling alone changed the published number.

    python3 extended_benchmark.py                      # self-test, no data
    python3 extended_benchmark.py --fasta prot.fasta --ssdb ssdb_mech.json \\
        --data-path sp_labels.parquet --embeddings <npz> --cv family
"""
import argparse
import json

import numpy as np
import pandas as pd

TARGETS = ["strength", "toughness", "E", "strain"]


def parse_fasta(path):
    """SSDB's protein FASTA -> DataFrame. Header is pipe-delimited; the trailing
    fields (gene/protein/region) are absent on a few records."""
    recs, hdr, buf = [], None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if hdr is not None:
                    recs.append((hdr, "".join(buf)))
                hdr, buf = line[1:], []
            elif hdr is not None:
                buf.append(line)
    if hdr is not None:
        recs.append((hdr, "".join(buf)))
    rows = []
    for h, s in recs:
        p = (h.split("|") + [""] * 8)[:8]
        rows.append(dict(rec_id=p[0], internal_id=p[1], family=p[2], genus=p[3],
                         species=p[4], gene=p[5], protein=p[6], region=p[7], seq=s))
    d = pd.DataFrame(rows)
    d["key"] = _key(d.genus, d.species)
    return d


def _key(genus, species):
    return (genus.astype(str).str.lower().str.strip() + " "
            + species.astype(str).str.lower().str.strip())


def species_pools(fasta, gene_prefix="MaSp"):
    """species key -> (sequences, gene names) for one spidroin class."""
    sel = fasta[fasta.gene.str.startswith(gene_prefix, na=False)]
    return {k: (list(g.seq), list(g.gene)) for k, g in sel.groupby("key")}


def build_extended(hf, measurements, fasta, gene_prefix="MaSp", fallback=True):
    """One row per measured individual that has a species MaSp pool.

    hf: the 270-row benchmark frame (for `source` bookkeeping only -- the
    sequences come from the FASTA for every row so granularity is uniform).
    measurements: SSDB records with all four properties (ssdb_labels).
    Labels are species means over ALL of that species' SSDB measurements, the
    same denoising ssdb_labels.build_enriched applies to the 270.

    `fallback` mirrors species_model.masp_sequences: a species with no MaSp
    record falls back to its whole spidroin pool. This matters a lot -- MaSp
    alone covers 330 of the 391 measured individuals but only 18 families,
    while the fallback reaches 372 individuals across all 27 measured
    families, so without it the extension would LOSE 9 families relative to
    the published benchmark."""
    pools = species_pools(fasta, gene_prefix)
    pools_all = ({k: (list(g.seq), list(g.gene)) for k, g in fasta.groupby("key")}
                 if fallback else {})
    meas = measurements.copy()
    meas["key"] = _key(meas.genus, meas.species)
    sp_mean = meas.groupby("key")[TARGETS].mean()
    sp_n = meas.groupby("key").size()
    known = set(hf["idv"].astype(int))

    rows = []
    for r in meas.itertuples():
        pool = pools.get(r.key) or pools_all.get(r.key)
        if pool is None:
            continue
        seqs, genes = pool
        rows.append(dict(idv=int(r.idvnum) if pd.notna(r.idvnum) else -1,
                         family=r.family, genus=r.genus, species=r.species,
                         key=r.key, seqs=seqs, cats=genes,
                         n_label_records=int(sp_n[r.key]),
                         masp=r.key in pools,
                         source="hf" if (pd.notna(r.idvnum)
                                         and int(r.idvnum) in known) else "new",
                         **{t: float(sp_mean.loc[r.key, t]) for t in TARGETS}))
    out = pd.DataFrame(rows)
    return out.dropna(subset=TARGETS).reset_index(drop=True)


def features(df, embeddings):
    """Length-weighted mean ESM over the species pool, plus the pool-size /
    length base block species_model uses. n_seqs is the POOL size here, so the
    shortcut control is 'how many MaSp records does this species have'."""
    z = np.load(embeddings, allow_pickle=True)
    emb = dict(zip(z["seqs"], z["emb"]))
    missing = {s for seqs in df.seqs for s in seqs if s not in emb}
    if missing:
        raise ValueError(f"{len(missing)} sequences missing from {embeddings}")
    E, base = [], []
    for seqs in df.seqs:
        L = np.array([len(s) for s in seqs], float)
        M = np.stack([emb[s] for s in seqs])
        E.append(np.average(M, axis=0, weights=L))
        base.append([np.log(len(seqs)), np.log10(L).mean(), np.log10(L).max()])
    E, base = np.array(E), np.array(base)
    return {"esm": np.hstack([E, base])}, base[:, 0]


def self_test():
    fa = ("/tmp/_ext_test.fasta")
    with open(fa, "w") as fh:
        fh.write(">1|999|Araneidae|Araneus|ventricosus|MaSp1|MaSp1|NTD\nAAAAGGGG\n"
                 ">2|999|Araneidae|Araneus|ventricosus|MaSp2|MaSp2|CTD\nGPGQQGPGQQ\n"
                 ">3|998|Araneidae|Argiope|bruennichi|MaSp1|MaSp1|NTD\nAAAAAA\n"
                 ">4|997|Theridiidae|Latrodectus|hesperus|MiSp|MiSp|CTD\nSSSSSS\n")
    f = parse_fasta(fa)
    assert len(f) == 4 and set(f.region) == {"NTD", "CTD"}
    pools = species_pools(f)
    assert set(pools) == {"araneus ventricosus", "argiope bruennichi"}, pools.keys()
    assert len(pools["araneus ventricosus"][0]) == 2            # MiSp excluded

    meas = pd.DataFrame({"idvnum": [1, 2, 3], "family": ["Araneidae"] * 3,
                         "genus": ["Araneus", "Araneus", "Argiope"],
                         "species": ["ventricosus", "ventricosus", "bruennichi"],
                         "strength": [1.0, 2.0, 3.0], "toughness": [.1, .3, .5],
                         "E": [10., 12., 14.], "strain": [.2, .4, .6]})
    hf = pd.DataFrame({"idv": [1]})
    ext = build_extended(hf, meas, f)
    assert len(ext) == 3, len(ext)
    assert list(ext.source) == ["hf", "new", "new"]
    # species-mean labels: the two A. ventricosus rows share the mean of both
    av = ext[ext.key == "araneus ventricosus"]
    assert np.allclose(av.strength, 1.5) and np.allclose(av.toughness, 0.2)
    assert av.n_label_records.iloc[0] == 2
    assert list(ext.masp) == [True, True, True]

    # fallback: a measured species whose pool holds no MaSp still gets a row,
    # built from its other spidroins, and is flagged masp=False.
    meas_fb = pd.concat([meas, pd.DataFrame({
        "idvnum": [4], "family": ["Theridiidae"], "genus": ["Latrodectus"],
        "species": ["hesperus"], "strength": [9.0], "toughness": [.9],
        "E": [19.], "strain": [.9]})], ignore_index=True)
    ext_fb = build_extended(hf, meas_fb, f)
    lat = ext_fb[ext_fb.key == "latrodectus hesperus"]
    assert len(lat) == 1 and lat.masp.iloc[0] is np.False_ or not bool(lat.masp.iloc[0])
    assert lat.seqs.iloc[0] == ["SSSSSS"], lat.seqs.iloc[0]
    assert len(build_extended(hf, meas_fb, f, fallback=False)) == 3

    dim = 5
    rng = np.random.default_rng(0)
    seqs = list(dict.fromkeys(s for p in pools.values() for s in p[0]))
    np.savez("/tmp/_ext_emb.npz", seqs=np.array(seqs),
             emb=rng.normal(size=(len(seqs), dim)))
    X, ns = features(ext, "/tmp/_ext_emb.npz")
    assert X["esm"].shape == (3, dim + 3)
    assert np.allclose(ns, [np.log(2), np.log(2), np.log(1)])
    print(f"extended_benchmark self-test PASS ({len(ext)} rows, {X['esm'].shape[1]} cols)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta")
    ap.add_argument("--ssdb", help="cached api/mechanical_properties JSON")
    ap.add_argument("--data-path", help="sp_labels.parquet (the 270)")
    ap.add_argument("--embeddings")
    ap.add_argument("--cv", choices=["genus", "family"], default="family")
    ap.add_argument("--subset", choices=["all", "hf"], default="all",
                    help="'hf': the original 270 only, as the pooling control")
    ap.add_argument("--pool", choices=["species", "individual"], default="species",
                    help="'individual' uses the HF per-individual sequences on the "
                         "SAME rows, isolating the pooling change from the new rows")
    ap.add_argument("--dedup", action="store_true",
                    help="one row per species. With species pools, individuals of "
                         "one species are IDENTICAL rows, so this removes the "
                         "weighting-by-sampling-effort that duplication creates.")
    ap.add_argument("--permutations", type=int, default=50)
    ap.add_argument("--out", default="extended_benchmark_results")
    a = ap.parse_args()
    if not (a.fasta and a.ssdb and a.data_path and a.embeddings):
        self_test()
        return
    from species_model import load_idv_grouped, run
    from ssdb_labels import load_ssdb_measurements
    fasta = parse_fasta(a.fasta)
    hf = load_idv_grouped(a.data_path)
    ext = build_extended(hf, load_ssdb_measurements(a.ssdb), fasta)
    if a.subset == "hf":
        ext = ext[ext.source == "hf"].reset_index(drop=True)
    if a.dedup:
        ext = (ext.sort_values("n_label_records", ascending=False)
                  .drop_duplicates("key").reset_index(drop=True))
    if a.pool == "individual":
        # Same rows, but each individual's OWN sequences instead of the species
        # pool. Only defined where HF has them, so this forces --subset hf.
        ext = ext[ext.source == "hf"].reset_index(drop=True)
        keep = set(ext.idv.astype(int))
        hf_rows = hf[hf.idv.astype(int).isin(keep)].reset_index(drop=True)
        print(f"pooling control: {len(hf_rows)} HF rows with per-individual sequences",
              flush=True)
        from species_model import masp_sequences
        # Same single ESM model and base block as features(), so the only thing
        # that differs from the --pool species run is per-individual vs pooled
        # sequence. (species_model.pooled_features would also work but builds
        # every feature family, which is far slower and not what is compared.)
        hf_rows = hf_rows.assign(
            seqs=[[s for s in ss if s] for ss in hf_rows.seqs])
        sub = hf_rows.copy()
        sub["seqs"] = [masp_sequences(hf_rows.iloc[[i]]) for i in range(len(hf_rows))]
        X, ns = features(sub, a.embeddings)
        ext = hf_rows
    else:
        print(f"{len(ext)} rows ({(ext.source=='new').sum()} new) | "
              f"{ext.family.nunique()} families, {ext.genus.nunique()} genera, "
              f"{ext.key.nunique()} species", flush=True)
        X, ns = features(ext, a.embeddings)
    run(ext, f"{a.out}_{a.cv}_{a.subset}_{a.pool}{'_dedup' if a.dedup else ''}", cv=a.cv, folds=5, repeats=5,
        n_perm=a.permutations, X=X, n_seqs=ns)


if __name__ == "__main__":
    main()
