"""Larger-n measured unfolding-force benchmark (cluster-ready).

Question: does a model trained only on *simulated* unfolding forces (BSDB)
rank *measured* single-molecule forces, beyond the protein-size shortcut?

The earlier checks used one measured source at a time (Sikora 2009 table:
16 proteins; MechanoProDB: 20). This module pools both into one
deduplicated measured set, recovers domains whose coordinates use author
(native) numbering via RCSB mmCIF, and scores every baseline plus several
ESM-2 sizes. Run it where a GPU and open internet are available:

    python3 measured_force_benchmark.py fetch --data-dir D       # needs internet
    python3 measured_force_benchmark.py build --data-dir D
    python3 measured_force_benchmark.py embed --data-dir D --models esm2_t33_650M_UR50D
    python3 measured_force_benchmark.py score --data-dir D --models esm2_t33_650M_UR50D --out results
    python3 measured_force_benchmark.py all   --data-dir D --models <comma list> --out results
    python3 measured_force_benchmark.py                          # offline self-test

`cluster/run_measured_force.sbatch` wraps `all` for SLURM.

Measured set (written to D/measured_set.csv, every choice recorded per row):
- MechanoProDB (GitLab mirror of mechanoprodb.ibdm.univ-amu.fr): keep
  wild-type entries measured by AFM / HS-AFM / SFM / optical tweezers; drop
  all-atom SMD simulations and mutants (the CSV flags mutants without saying
  which mutation). Several pulling conditions on one PDB -> median force.
  Each chain is sliced to its pulled domain (`domain_coords`): first by
  author numbering from the mmCIF `_pdbx_poly_seq_scheme`, then by local
  numbering, else the whole chain (flagged).
- Sikora, Sulkowska & Cieplak 2009 (PLoS Comput Biol 5:e1000547) last
  table: whole-domain N-to-C pulls, whole chain.
- One PDB in both sources -> forces pooled (median). Test sequences that
  are near-identical (3-mer cosine >= 0.9; e.g. several PDB entries of
  protein G) collapse into one group, so n counts distinct proteins, not
  PDB entries.

Scoring: ridge models trained on BSDB with every BSDB sequence in the same
3-mer cluster as any test sequence removed (thresholds 0.5 and 0.3).
Reported per predictor: Spearman rho with a bootstrap CI over groups,
partial rho given domain length, partial rho given length and
log10(pulling speed) (force rises with loading rate), and the
leave-one-group-out range of rho (does one protein carry it?).
"""

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import silk_regressor as sr
import unfolding_force_benchmark as ufb

PRESTO_URL = ("https://huggingface.co/datasets/lamm-mit/PRESTO-protein-force/"
              "resolve/main/data/{split}-00000-of-00001.parquet")
MPDB_URL = ("https://gitlab.com/api/v4/projects/51710333/repository/files/"
            "MPDB_Proteins.csv/raw?ref=master")
RCSB_FASTA = "https://www.rcsb.org/fasta/entry/{pdb}"
RCSB_CIF = "https://files.rcsb.org/download/{pdb}.cif"

DEFAULT_MODELS = "esm2_t12_35M_UR50D,esm2_t30_150M_UR50D,esm2_t33_650M_UR50D,esm2_t36_3B_UR50D"

MEASURED_TECHNIQUES = {"AFM", "High Speed AFM", "Scanning Force Microscope (SFM)",
                       "Optical Tweezers", "Optizal Tweezers"}

# Sikora et al. 2009, last table: (pdb, measured force pN, pulling speed nm/s,
# protein). Whole-domain N-to-C pulls only; fragment constructs (GFP
# sub-domains) and the K48-linked ubiquitin geometry are dropped. Sikora
# gives one force per protein and repeats it for every PDB entry of that
# protein, so entries sharing a protein name are one measurement (see build).
SIKORA2009 = [
    ("1TIT", 204, 600, "I27"), ("1NCT", 210, 500, "I54-59"), ("1G1C", 127, 600, "I5 titin"),
    ("1B6I", 64, 1000, "T4 lysozyme"), ("1AJ3", 68, 3000, "spectrin R16"),
    ("1DQV", 60, 600, "C2A"), ("1RSY", 60, 600, "C2A"), ("1BYN", 60, 600, "C2A"),
    ("1BNI", 70, 300, "barnase"), ("1BNR", 70, 300, "barnase"), ("1BNY", 70, 300, "barnase"),
    ("1HZ6", 152, 700, "protein L"), ("1HZ5", 152, 700, "protein L"), ("2PTL", 152, 700, "protein L"),
    ("1UBQ", 230, 1000, "ubiquitin"), ("1EMB", 104, 3600, "GFP"),
    # 1FNF (FNIII 7-10 construct) dropped: the pulled FNIII-10 is 1TTF/1TTG.
    ("1TTF", 75, 600, "FNIII-10"), ("1TTG", 75, 600, "FNIII-10"),
    ("1OWW", 220, 600, "FNIII-1"), ("1TEN", 135, 500, "TNfn3"),
    ("1PGA", 190, 400, "protein G"), ("1GB1", 190, 400, "protein G"),
    ("1AOH", 480, 400, "cohesin c7A"), ("1G1K", 425, 400, "cohesin c1C"),
    ("1ANU", 214, 400, "cohesin c2A"), ("1QJO", 15, 600, "E2lip3"),
]

# MechanoProDB rows whose PDB id does not match the protein they describe.
MPDB_EXCLUDE = {
    "1U4Q": "labelled native ubiquitin, but PDB 1U4Q is alpha-spectrin repeats 15-17",
}

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y", "CSO": "C", "HYP": "P", "MLY": "K",
}


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------

def _download(url, path, tries=4):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            head = data[:300].lower()
            if b"<html" in head or b"<!doctype html" in head:
                raise IOError("got an HTML error page")
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            return True
        except Exception as e:  # transient: back off and retry
            err = e
            time.sleep(2 ** k)
    print(f"  could not fetch {url}: {err}", file=sys.stderr)
    return False


def fetch(data_dir):
    for sub in ("presto", "mpdb", "rcsb"):
        os.makedirs(os.path.join(data_dir, sub), exist_ok=True)
    for split in ("train", "test"):
        _download(PRESTO_URL.format(split=split), os.path.join(data_dir, "presto", f"{split}.parquet"))
    _download(MPDB_URL, os.path.join(data_dir, "mpdb", "MPDB_Proteins.csv"))
    needed = [os.path.join(data_dir, "presto", "train.parquet"), os.path.join(data_dir, "mpdb", "MPDB_Proteins.csv")]
    if not all(os.path.exists(f) for f in needed):
        sys.exit("fetch: could not download PRESTO/MechanoProDB. No internet on this node? "
                 "Run `fetch` on a login node, then submit with FETCH=0.")
    pdbs = sorted({r["pdb_id"].strip().upper() for r in _mpdb_rows(data_dir) if r["pdb_id"].strip()}
                  | {p for p, *_ in SIKORA2009})
    ok_fa = ok_cif = 0
    for p in pdbs:
        ok_fa += _download(RCSB_FASTA.format(pdb=p), os.path.join(data_dir, "rcsb", f"{p}.fasta"))
        ok_cif += _download(RCSB_CIF.format(pdb=p), os.path.join(data_dir, "rcsb", f"{p}.cif"))
        time.sleep(0.2)
    print(f"fetched PRESTO, MechanoProDB, and {ok_fa}/{len(pdbs)} FASTA + {ok_cif}/{len(pdbs)} mmCIF")


# ---------------------------------------------------------------------------
# sequences: FASTA, mmCIF author numbering, domain slicing
# ---------------------------------------------------------------------------

def read_fasta(path):
    out, cur = [], ""
    for ln in open(path):
        if ln.startswith(">"):
            if cur:
                out.append(cur)
            cur = ""
        else:
            cur += ln.strip()
    if cur:
        out.append(cur)
    return out


def strip_tag(s):
    """Drop an N-terminal His-tag plus short linker left by expression constructs."""
    m = re.match(r"(M?[A-Z]{0,3}?H{5,}\w{0,4}?)(?=[A-GI-Z])", s)
    return s[m.end():] if m and m.end() < 30 else s


def poly_seq_scheme(cif_text):
    """Rows of the mmCIF `_pdbx_poly_seq_scheme` loop as dicts.

    Only this loop is parsed; its values never contain spaces.
    """
    lines = cif_text.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip() == "loop_" and i + 1 < len(lines) and lines[i + 1].startswith("_pdbx_poly_seq_scheme."):
            cols, j = [], i + 1
            while j < len(lines) and lines[j].startswith("_pdbx_poly_seq_scheme."):
                cols.append(lines[j].split(".", 1)[1].strip())
                j += 1
            rows = []
            while j < len(lines) and lines[j].strip() and not lines[j].startswith(("#", "loop_", "_")):
                vals = lines[j].split()
                if len(vals) == len(cols):
                    rows.append(dict(zip(cols, vals)))
                j += 1
            return rows
    return []


def slice_by_author_numbering(rows, a, b, min_coverage=0.8):
    """Residues numbered a..b (author numbering, `pdb_seq_num`) on the best chain."""
    best, best_cov = None, 0.0
    for strand in dict.fromkeys(r["pdb_strand_id"] for r in rows):
        seq = []
        for r in rows:
            if r["pdb_strand_id"] != strand:
                continue
            m = re.match(r"-?\d+", r["pdb_seq_num"])
            if m and a <= int(m.group(0)) <= b:
                seq.append(THREE_TO_ONE.get(r["mon_id"], "X"))
        cov = len(seq) / (b - a + 1)
        if cov > best_cov:
            best, best_cov = "".join(seq), cov
    return (best, best_cov) if best and best_cov >= min_coverage else (None, best_cov)


def domain_sequence(data_dir, pdb, coords):
    """(sequence, domain length, method). Method records how it was found."""
    fa_path = os.path.join(data_dir, "rcsb", f"{pdb}.fasta")
    chains = [strip_tag(c) for c in read_fasta(fa_path)] if os.path.exists(fa_path) else []
    m = re.search(r"(\d+)\s*-\s*(\d+)", coords or "")
    if not m:
        seq = max(chains, key=len) if chains else None
        return seq, (len(seq) if seq else None), "whole_chain"
    a, b = int(m.group(1)), int(m.group(2))
    dl = b - a + 1
    cif_path = os.path.join(data_dir, "rcsb", f"{pdb}.cif")
    if os.path.exists(cif_path):
        seq, _ = slice_by_author_numbering(poly_seq_scheme(open(cif_path).read()), a, b)
        if seq:
            return strip_tag(seq), dl, "author_numbering"
    for c in chains:
        if b <= len(c):
            return c[a - 1:b], dl, "local_numbering"
    return (max(chains, key=len) if chains else None), dl, "whole_chain_fallback"


# ---------------------------------------------------------------------------
# build the measured set
# ---------------------------------------------------------------------------

def _num(x):
    try:
        return float(str(x).strip())
    except ValueError:
        return None


def _mpdb_rows(data_dir):
    path = os.path.join(data_dir, "mpdb", "MPDB_Proteins.csv")
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def build(data_dir, length_tolerance=8):
    """Write <data_dir>/measured_set.csv: one row per (source, PDB) record.

    Records are not merged by PDB id, because the two sources can describe
    different domains of one structure. Instead, records are grouped into
    proteins when their sequences are near-identical (3-mer cosine >= 0.9)
    or when Sikora lists them under one protein name (one measurement
    repeated across PDB entries). n in the scores counts these groups.
    """
    recs, mp = [], {}
    for r in _mpdb_rows(data_dir):
        if r["technique"] not in MEASURED_TECHNIQUES or r["mutations"].strip() != "No":
            continue
        f = _num(r["unfolding_force"])
        if f is None or f <= 0:  # 0 = no detectable peak: censored, not a force
            continue
        p = r["pdb_id"].strip().upper()
        d = mp.setdefault(p, {"source": "mpdb", "pdb": p, "name": r["name"].strip(), "forces": [],
                              "speeds": [], "coords": r["domain_coords"], "sikora_name": ""})
        d["forces"].append(f)
        if _num(r["velocity"]):
            d["speeds"].append(_num(r["velocity"]))
    recs += list(mp.values())
    for p, f, v, name in SIKORA2009:
        recs.append({"source": "sikora2009", "pdb": p, "name": name, "forces": [float(f)],
                     "speeds": [float(v)], "coords": "", "sikora_name": name})

    rows = []
    for d in recs:
        seq, dl, method = domain_sequence(data_dir, d["pdb"], d["coords"])
        if not seq:
            print(f"  {d['source']} {d['pdb']}: no sequence (fetch its FASTA/mmCIF); skipped", file=sys.stderr)
            continue
        reliable = method in ("author_numbering", "local_numbering", "whole_chain") or \
            abs(len(seq) - dl) <= length_tolerance
        reason = "" if reliable else "domain not located in the chain"
        if d["source"] == "mpdb" and d["pdb"] in MPDB_EXCLUDE:
            reliable, reason = False, MPDB_EXCLUDE[d["pdb"]]
        rows.append({"source": d["source"], "pdb": d["pdb"], "name": d["name"], "excluded_reason": reason,
                     "sikora_name": d["sikora_name"], "F_exp": statistics.median(d["forces"]),
                     "n_conditions": len(d["forces"]),
                     "speed_nm_s": statistics.median(d["speeds"]) if d["speeds"] else np.nan,
                     "slice_method": method, "domain_len": dl, "seq_len": len(seq),
                     "reliable": reliable, "seq": seq})
    df = pd.DataFrame(rows)
    df["record"] = range(len(df))
    keep = df[df.reliable].reset_index(drop=True)

    parent = list(range(len(keep)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seq_cluster = sr.kmer_clusters(keep.seq.tolist(), threshold=0.9) if len(keep) > 1 else [0] * len(keep)
    for labels in (seq_cluster, keep.sikora_name.tolist()):
        first = {}
        for i, k in enumerate(labels):
            if k == "" or k is None:
                continue
            if k in first:
                parent[find(i)] = find(first[k])
            else:
                first[k] = i
    roots = [find(i) for i in range(len(keep))]
    remap = {r: g for g, r in enumerate(dict.fromkeys(roots))}
    keep["group"] = [remap[r] for r in roots]
    # A record far longer than the rest of its protein group is a multi-domain
    # construct (e.g. a whole-chain C2A-C2B tandem joined to C2A domains).
    outlier = keep.seq_len > 1.5 * keep.groupby("group").seq_len.transform("median")
    for rec in keep.record[outlier]:
        df.loc[df.record == rec, ["reliable", "excluded_reason"]] = \
            [False, "multi-domain construct: >1.5x its protein group's median length"]
    keep = keep[~outlier]
    keep["group"] = keep.group.map({g: i for i, g in enumerate(dict.fromkeys(keep.group))})

    out = os.path.join(data_dir, "measured_set.csv")
    df.merge(keep[["record", "group"]], on="record", how="left").to_csv(out, index=False)
    print(f"measured set: {len(df)} records ({(df.source == 'mpdb').sum()} MechanoProDB, "
          f"{(df.source == 'sikora2009').sum()} Sikora 2009), {len(keep)} with a reliable domain "
          f"sequence, {keep.group.nunique()} distinct proteins")
    print(df.slice_method.value_counts().to_string())
    print("wrote", out)
    return df


# ---------------------------------------------------------------------------
# embed
# ---------------------------------------------------------------------------

def _measured(data_dir):
    m = pd.read_csv(os.path.join(data_dir, "measured_set.csv"))
    return m[m.reliable & m.group.notna()].assign(group=lambda x: x.group.astype(int))


def embed(data_dir, models, cache_dir, max_tokens=8000):
    bsdb, _ = ufb.load_presto(os.path.join(data_dir, "presto"))
    seqs = list(dict.fromkeys(bsdb.seq.tolist() + _measured(data_dir).seq.tolist()))
    os.makedirs(cache_dir, exist_ok=True)
    for model in models:
        t = time.time()
        sr.esm_embeddings(seqs, model, cache_path=os.path.join(cache_dir, f"{model}.npz"),
                          max_tokens=max_tokens)
        print(f"{model}: {len(seqs)} sequences embedded/cached in {time.time() - t:.0f}s")


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

def partial_rho_multi(x, y, Z):
    """Spearman of x,y after regressing both (ranked) on the ranked columns of Z."""
    Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z[:, None]
    Z = np.column_stack([rankdata(Z[:, j]) for j in range(Z.shape[1])])
    A = np.column_stack([np.ones(len(x)), Z])
    res = lambda r: r - A @ np.linalg.lstsq(A, r, rcond=None)[0]
    return float(np.corrcoef(res(rankdata(x)), res(rankdata(y)))[0, 1])


def _metrics(pred, y, L, logv, reps=2000):
    ok = ~np.isnan(pred)
    p, yy, LL, vv = pred[ok], y[ok], L[ok], logv[ok]
    n = len(p)
    out = {"n": int(n), "rho": float(spearmanr(p, yy)[0])}
    out["rho_ci95"] = sr.bootstrap_ci(lambda i: spearmanr(p[i], yy[i])[0], n, reps=reps)
    out["partial_len"] = partial_rho_multi(p, yy, LL)
    hv = ~np.isnan(vv)
    out["n_speed"] = int(hv.sum())
    out["partial_len_logspeed"] = (partial_rho_multi(p[hv], yy[hv], np.column_stack([LL[hv], vv[hv]]))
                                   if hv.sum() >= 8 else None)
    loo = [spearmanr(np.delete(p, i), np.delete(yy, i))[0] for i in range(n)]
    out["leave_one_out_range"] = [float(min(loo)), float(max(loo))]
    return out


def score(data_dir, models, cache_dir, out_dir, thresholds=(0.5, 0.3)):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    bsdb, _ = ufb.load_presto(os.path.join(data_dir, "presto"))
    raw = pd.concat([pd.read_parquet(os.path.join(data_dir, "presto", f"{s}.parquet"))
                     for s in ("train", "test")])
    sim_by_pdb = raw.assign(pdb=raw.PDB_ID.str.upper()).groupby("pdb")[ufb.TARGET].mean()
    m = _measured(data_dir)
    groups = m.groupby("group")
    y = groups.F_exp.median().to_numpy(float)
    L = groups.domain_len.median().to_numpy(float)
    logv = np.log10(groups.speed_nm_s.median().to_numpy(float))
    names = np.array(["/".join(f"{p}({s[0]})" for p, s in zip(g.pdb, g.source)) for _, g in groups])
    print(f"{len(m)} measured entries in {len(y)} distinct proteins; BSDB training pool {len(bsdb)}")

    emb = {}
    for model in models:
        path = os.path.join(cache_dir, f"{model}.npz")
        if os.path.exists(path):
            z = np.load(path, allow_pickle=True)
            emb[model] = dict(zip(z["seqs"], z["emb"]))
        else:
            print(f"  no embeddings for {model} at {path}; run `embed` first. Skipping it.", file=sys.stderr)

    def feats(name, seqs):
        if name in emb:
            return np.array([np.r_[emb[name][s], np.log10(len(s))] for s in seqs])
        return np.array([sr.HANDCRAFTED[name](s) for s in seqs])

    os.makedirs(out_dir, exist_ok=True)
    report, table = {"n_proteins": int(len(y)), "n_entries": int(len(m)), "by_threshold": {}}, []
    per_group = pd.DataFrame({"proteins": names, "F_exp": y, "domain_len": L, "log10_speed": logv})
    sim = groups.pdb.agg(lambda ps: np.nanmean([sim_by_pdb.get(p, np.nan) for p in ps])
                           if any(p in sim_by_pdb for p in ps) else np.nan).to_numpy(float)
    per_group["BSDB simulation"] = sim

    for th in thresholds:
        allseq = list(dict.fromkeys(bsdb.seq.tolist() + m.seq.tolist()))
        cl = dict(zip(allseq, sr.kmer_clusters(allseq, threshold=th)))
        held = {cl[s] for s in m.seq}
        keep = bsdb[[cl[s] not in held for s in bsdb.seq]]
        res = {"training_sequences": int(len(keep)), "held_out_clusters": len(held), "predictors": {}}
        preds = {"domain length": L, "BSDB simulation": sim}
        for name in ["comp", "dipep", "biotools"] + list(emb):
            k = keep[keep.seq.isin(set(emb[name]))] if name in emb else keep
            Xtr = feats(name, k.seq)
            sc = StandardScaler().fit(Xtr)
            mdl = RidgeCV(alphas=sr.ALPHAS).fit(sc.transform(Xtr), k[ufb.TARGET].to_numpy())
            m_pred = pd.Series(mdl.predict(sc.transform(feats(name, m.seq))), index=m.index)
            label = f"{name}+len" if name in emb else name
            preds[label] = m_pred.groupby(m.group).mean().to_numpy(float)
        for label, p in preds.items():
            res["predictors"][label] = _metrics(np.asarray(p, float), y, L, logv)
            per_group[f"pred_{label}__c{th}"] = p
            r = res["predictors"][label]
            table.append((th, label, r))
        report["by_threshold"][str(th)] = res

    with open(os.path.join(out_dir, "measured_force_results.json"), "w") as f:
        json.dump(report, f, indent=2)
    per_group.to_csv(os.path.join(out_dir, "measured_force_per_protein.csv"), index=False)
    md = ["| clusters | predictor | n | rho [95% CI] | partial given length | "
          "given length + log speed (n) | leave-one-out rho range |", "|---|---|---|---|---|---|---|"]
    for th, label, r in table:
        lsp = f"{r['partial_len_logspeed']:+.2f} ({r['n_speed']})" if r["partial_len_logspeed"] is not None else "-"
        md.append(f"| {th} | {label} | {r['n']} | {r['rho']:+.2f} [{r['rho_ci95'][0]:+.2f}, {r['rho_ci95'][1]:+.2f}] | "
                  f"{r['partial_len']:+.2f} | {lsp} | {r['leave_one_out_range'][0]:+.2f} to {r['leave_one_out_range'][1]:+.2f} |")
    with open(os.path.join(out_dir, "measured_force_table.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out_dir}/measured_force_results.json, measured_force_per_protein.csv, measured_force_table.md")
    return report


# ---------------------------------------------------------------------------
# offline self-test
# ---------------------------------------------------------------------------

_CIF_DEMO = """data_DEMO
#
loop_
_pdbx_poly_seq_scheme.asym_id
_pdbx_poly_seq_scheme.entity_id
_pdbx_poly_seq_scheme.seq_id
_pdbx_poly_seq_scheme.mon_id
_pdbx_poly_seq_scheme.ndb_seq_num
_pdbx_poly_seq_scheme.pdb_seq_num
_pdbx_poly_seq_scheme.auth_seq_num
_pdbx_poly_seq_scheme.pdb_mon_id
_pdbx_poly_seq_scheme.auth_mon_id
_pdbx_poly_seq_scheme.pdb_strand_id
_pdbx_poly_seq_scheme.pdb_ins_code
_pdbx_poly_seq_scheme.hetero
A 1 1 MET 1 1140 ? . . A . n
A 1 2 GLY 2 1141 1141 GLY GLY A . n
A 1 3 VAL 3 1142 1142 VAL VAL A . n
A 1 4 SER 4 1143 1143 SER SER A . n
A 1 5 ASP 5 1144 1144 ASP ASP A . n
A 1 6 VAL 6 1145 1145 VAL VAL A . n
A 1 7 PRO 7 1146 1146 PRO PRO A . n
A 1 8 ARG 8 1147 1147 ARG ARG A . n
#
"""


def self_test():
    rows = poly_seq_scheme(_CIF_DEMO)
    seq, cov = slice_by_author_numbering(rows, 1142, 1145)
    seq_full, _ = slice_by_author_numbering(rows, 1140, 1147)
    off, cov_off = slice_by_author_numbering(rows, 400, 410)
    x = np.arange(40, dtype=float)
    rng = np.random.default_rng(0)
    z = x + rng.normal(0, 1, 40)
    checks = [
        ("mmCIF loop parsed (8 residues)", len(rows) == 8),
        ("author numbering slices 1142-1145 -> VSDV", seq == "VSDV" and cov == 1.0),
        ("unobserved residues kept from pdb_seq_num", seq_full == "MGVSDVPR"),
        ("numbering outside the chain is refused", off is None and cov_off == 0.0),
        ("His-tags stripped", strip_tag("MHHHHHHSSLIEVEKPL") == "SSLIEVEKPL"
         and strip_tag("MGSSHHHHHHSSGLVPRGS") == "SSGLVPRGS"),
        ("untagged sequence untouched", strip_tag("MKLIEVEKPLHH") == "MKLIEVEKPLHH"),
        ("partial rho removes a shared driver", abs(partial_rho_multi(z, x + rng.normal(0, 1, 40), x)) < 0.4),
        ("partial rho keeps an independent signal",
         partial_rho_multi(z + 5 * np.sin(x), 5 * np.sin(x) + rng.normal(0, .5, 40), x) > 0.6),
    ]
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return all(ok for _, ok in checks)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", nargs="?", choices=["fetch", "build", "embed", "score", "all"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--models", default=DEFAULT_MODELS, help="comma-separated fair-esm model names")
    ap.add_argument("--cache-dir", help="embedding caches (default: <data-dir>/emb)")
    ap.add_argument("--out", default="measured_force_results")
    ap.add_argument("--max-tokens", type=int, default=8000,
                    help="residues per ESM forward pass; lower it if the GPU runs out of memory")
    ap.add_argument("--thresholds", default="0.5,0.3", help="3-mer cosine cluster thresholds for hold-out")
    args = ap.parse_args()
    if not args.step:
        print("No step given: offline self-test.")
        sys.exit(0 if self_test() else 1)
    models = [m for m in args.models.split(",") if m]
    cache = args.cache_dir or os.path.join(args.data_dir, "emb")
    ths = tuple(float(t) for t in args.thresholds.split(","))
    if args.step in ("fetch", "all"):
        fetch(args.data_dir)
    if args.step in ("build", "all"):
        build(args.data_dir)
    if args.step in ("embed", "all"):
        embed(args.data_dir, models, cache, args.max_tokens)
    if args.step in ("score", "all"):
        score(args.data_dir, models, cache, args.out, ths)


if __name__ == "__main__":
    main()
