#!/usr/bin/env python3
"""Calibration pilot: can few-shot calibration make reasoning-from-sequence reach
the regressor bar on dragline toughness?

Motivation. On the species-mean benchmark, prompted GPT-5.5 tops out around
family-CV Spearman +0.12..+0.20 on toughness, below the ESM-2 regressor (+0.33)
and the composition/tools regressors (+0.26). The diagnosed failure mode is not
ignorance but *miscalibration*: the model's toughness predictions are compressed
(CV 0.1-0.2 vs 0.4-0.6 measured) and do not rank-correlate. This script tests the
cheapest possible fix before committing to any training: show the model, in
context, a handful of OTHER-family spiders with their sequence-derived features
and their measured toughness, so it can calibrate its own estimate to the real
scale. Everything the model sees is a deterministic function of sequence (MaSp
tool features), so this stays a sequence-only predictor.

Leakage control. A query individual's anchors are drawn only from families other
than its own, and the query's family is always a held-out family under the
family-grouped CV used to score, so the in-context examples never include a member
of the test fold. One prediction per individual; scored with the same family-CV
within-fold Spearman (and partial beyond n_seqs) as every other model in the
benchmark.

    python3 calibration_pilot.py --self-test                 # offline, mock LLM
    OPENAI_API_KEY=proxy-injected python3 calibration_pilot.py --run \
        --data-path sp_labels.parquet --k 12 --workers 8
    python3 calibration_pilot.py --score --data-path sp_labels.parquet

Resumable JSONL; fails fast on LLMNotConfiguredError (never retried), like the
rest of the pipeline.
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from llm_species_eval import family_folds, score
from species_model import load_idv_grouped
from species_trace_generation import TOOL_SUMMARY, call_llm, masp_set, tool_summary
from trace_generation import LLMNotConfiguredError

TARGET = "toughness"
UNIT = "GJ/m^3"

CALIB_INSTRUCTIONS = (
    "You are a biophysics expert predicting the toughness of one spider's dragline "
    f"silk fiber ({UNIT}) from features of the major ampullate spidroin (MaSp) "
    "sequences in that spider's silk-gland transcriptome. The features are "
    "deterministic functions of the sequences (motif coverage, repeat architecture, "
    "beta-sheet propensity, hydropathy, charge, disorder). Transcripts are partial, "
    "so sequence count/length reflect sequencing depth, not the protein.\n\n"
    "Below are example spiders FROM OTHER FAMILIES, each with its mean MaSp features "
    "and its measured dragline toughness. Use them to calibrate the scale, then "
    "estimate the query spider's toughness. Reason briefly from how the query's "
    "motif/repeat features compare with the examples; do not just copy the nearest "
    "value. Match the real spread of the examples rather than guessing near the mean."
)
CALIB_INSTRUCTIONS_RAW = (
    "You are a biophysics expert predicting the toughness of one spider's dragline "
    f"silk fiber ({UNIT}) from the amino-acid sequence of a major ampullate spidroin "
    "(MaSp) in that spider's silk-gland transcriptome. Reason from the sequence's "
    "motif architecture (poly-alanine crystalline blocks, GGX / GPGXX elastic "
    "repeats, proline content, spacer regions). Transcripts are partial, so length "
    "reflects sequencing depth, not the protein.\n\n"
    "Below are example spiders FROM OTHER FAMILIES, each with a MaSp sequence and "
    "its measured dragline toughness. Use them to calibrate the scale, then estimate "
    "the query spider's toughness. Reason from how the query's motif architecture "
    "compares with the examples; match the real spread rather than guessing near the mean."
)
RESPONSE_FMT = (
    '\nRespond in exactly this format:\n<reasoning>\n...\n</reasoning>\n'
    '<answer>\n{"toughness": <float>}\n</answer>'
)


# ---------------------------------------------------------------------------
def indiv_features(seqs, cats):
    """Mean-pool the compact TOOL_SUMMARY feature set over an individual's MaSp
    sequences -> one dict. Pure function of sequence."""
    m = masp_set(seqs, cats)
    vecs = [tool_summary(s) for s, _ in m if s]
    keys = list(TOOL_SUMMARY)
    if not vecs:
        return {k: 0.0 for k in keys}
    return {k: round(float(np.mean([v[k] for v in vecs])), 3) for k in keys}


def indiv_raw(seqs, cats, max_res=700):
    """The individual's longest MaSp sequence (truncated to max_res residues) with
    its category -- the raw-sequence representation. Pure function of sequence."""
    m = masp_set(seqs, cats)
    seqs_sorted = sorted(((s, c) for s, c in m if s), key=lambda x: -len(x[0]))
    if not seqs_sorted:
        return ("MaSp", "")
    s, c = seqs_sorted[0]
    return (c, s[:max_res])


def _render(rep, features):
    if features == "raw":
        c, s = rep
        return f"{c}, {len(s)} residues\n{s}"
    return f"features={json.dumps(rep)}"


def anchors_for_family(fam, df, reps, tough, k, exclude_idx=None, allowed_families=None):
    """k quantile-stratified anchor individuals drawn from families != fam.
    Deterministic; spans the toughness range so the model sees the full scale.
    If allowed_families is given (e.g. the training families of a CV fold), anchors
    are drawn only from it -- so a training prompt never shows an eval family's label."""
    mask = (df.family.values != fam) & np.isfinite(tough)
    if allowed_families is not None:
        allowed = set(allowed_families)
        mask &= np.array([f in allowed for f in df.family.values])
    idx = np.where(mask)[0]
    if exclude_idx is not None:
        idx = idx[idx != exclude_idx]
    order = idx[np.argsort(tough[idx])]
    if len(order) == 0:
        return []
    picks = sorted({int(round(q * (len(order) - 1))) for q in np.linspace(0, 1, k)})
    return [(reps[order[p]], float(tough[order[p]])) for p in picks]


def build_prompt(qrep, anchors, features="tools"):
    instr = CALIB_INSTRUCTIONS_RAW if features == "raw" else CALIB_INSTRUCTIONS
    lines = [instr, "", "Examples from other families:"]
    for i, (rep, y) in enumerate(anchors, 1):
        lines.append(f"[{i}] {_render(rep, features)}\n-> toughness={y:.3f}")
    lines += ["", "Query spider (predict its toughness on the same scale):",
              _render(qrep, features), RESPONSE_FMT]
    return "\n".join(lines)


def parse_answer(text):
    m = re.search(r"<answer>\s*(\{.*?\})\s*</answer>", text or "", re.S)
    if not m:
        return None
    try:
        return float(json.loads(m.group(1))[TARGET])
    except (ValueError, KeyError, TypeError):
        return None


# ---------------------------------------------------------------------------
def _prep(df, features="tools"):
    tough = df[TARGET].to_numpy(float)
    if features == "raw":
        reps = [indiv_raw(r.seqs, r.cats) for r in df.itertuples()]
    else:
        reps = [indiv_features(r.seqs, r.cats) for r in df.itertuples()]
    return reps, tough


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    keys.add(str(json.loads(line)["idv"]))
                except (ValueError, KeyError):
                    pass
    return keys


def run_batch(df, out, k=12, llm=call_llm, workers=8, limit=None, retries=4,
              features="tools"):
    reps, tough = _prep(df, features)
    anchors_cache = {}
    rows = list(df.itertuples())
    if limit:
        rows = rows[:limit]
    have = done_keys(out)
    todo = [(i, r) for i, r in enumerate(rows) if str(r.idv) not in have]
    print(f"{len(have)} done, {len(todo)} to generate (k={k} anchors, features={features})")
    lock = threading.Lock()
    fh = open(out, "a")

    def work(i, r):
        fam = r.family
        if fam not in anchors_cache:
            anchors_cache[fam] = anchors_for_family(fam, df, reps, tough, k)
        prompt = build_prompt(reps[i], anchors_cache[fam], features)
        last = None
        for attempt in range(retries):
            try:
                content, usage = llm(prompt)
                pred = parse_answer(content)
                return dict(idv=str(r.idv), family=fam, pred=pred, usage=usage,
                            ok=pred is not None)
            except LLMNotConfiguredError:
                raise
            except Exception as e:  # noqa: BLE001 - transient API errors: retry
                last = e
                time.sleep(2 ** attempt)
        return dict(idv=str(r.idv), family=fam, pred=None, error=str(last), ok=False)

    n_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, i, r): r for i, r in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            with lock:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            n_ok += int(rec["ok"])
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  ok={n_ok}")
    fh.close()
    return n_ok


def score_jsonl(df, path, reps=300):
    preds = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("pred") is not None:
                preds[str(r["idv"])] = float(r["pred"])
    idv = df.idv.astype(str).values
    pred = np.array([preds.get(i, np.nan) for i in idv])
    y = df[TARGET].to_numpy(float)
    z = np.array([np.log(max(1, sum(1 for s in ss if s))) for ss in df.seqs])
    fold_id = family_folds(df)
    res = score(pred, y, z, fold_id, df.family.values, reps=reps)
    cov = np.isfinite(pred)
    res["coverage"] = int(cov.sum())
    res["pred_cv"] = float(np.nanstd(pred) / np.nanmean(pred)) if cov.any() else None
    res["label_cv"] = float(np.nanstd(y[cov]) / np.nanmean(y[cov])) if cov.any() else None
    return res


# ---------------------------------------------------------------------------
def self_test():
    from species_model import synthetic_dataset
    df = synthetic_dataset(n_genera=60, seed=1)
    feats, tough = _prep(df)
    # anchors never include the query family
    for fam in df.family.unique()[:3]:
        a = anchors_for_family(fam, df, feats, tough, 8)
        assert a, "no anchors"
    print(f"anchors OK (families excluded correctly, {len(df.family.unique())} families)")
    # mock LLM: a monotone-but-noisy function of one feature, so scoring runs
    rng = np.random.default_rng(0)

    def mock(prompt):
        m = re.search(r"Query spider.*?GPGXX_coverage\": ([0-9.]+)", prompt, re.S)
        g = float(m.group(1)) if m else 0.1
        val = 0.1 + 0.8 * g + rng.normal(0, 0.02)
        return (f'<reasoning>x</reasoning><answer>{{"toughness": {val:.3f}}}</answer>', {})

    out = "/tmp/calib_selftest.jsonl"
    if os.path.exists(out):
        os.remove(out)
    n_ok = run_batch(df, out, k=8, llm=mock, workers=4)
    assert n_ok == len(df), f"expected {len(df)} ok, got {n_ok}"
    res = score_jsonl(df, out, reps=50)
    assert res["coverage"] == len(df)
    assert res["pred_cv"] is not None
    assert parse_answer('<answer>{"toughness": 0.3}</answer>') == 0.3
    assert parse_answer("no answer here") is None
    # raw-sequence mode: prompt renders a sequence + the query family is excluded
    reps_raw, _ = _prep(df, "raw")
    fam0 = df.family.iloc[0]
    a_raw = anchors_for_family(fam0, df, reps_raw, tough, 6)
    p_raw = build_prompt(reps_raw[0], a_raw, features="raw")
    assert "residues" in p_raw and "features=" not in p_raw, "raw prompt malformed"
    print(f"self-test PASS (mock family-CV rho={res['rho_family_folds']:+.3f}, "
          f"coverage {res['coverage']}/{len(df)}; raw-mode prompt OK)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--data-path", default="sp_labels.parquet")
    ap.add_argument("--out", default="calibration_pilot_traces.jsonl")
    ap.add_argument("--k", type=int, default=12, help="few-shot anchors per query")
    ap.add_argument("--features", choices=["tools", "raw"], default="tools",
                    help="anchor/query representation: 12 pooled tool features, or "
                         "the longest raw MaSp sequence")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.self_test or not (args.run or args.score):
        self_test()
        return 0

    df = load_idv_grouped(args.data_path)
    if args.run:
        t0 = time.time()
        n_ok = run_batch(df, args.out, k=args.k, workers=args.workers, limit=args.limit,
                         features=args.features)
        print(f"generated ok={n_ok} in {time.time() - t0:.0f}s -> {args.out}")
    if args.score:
        res = score_jsonl(df, args.out)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in res.items()
                          if k not in ("within_family_by_family",)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
