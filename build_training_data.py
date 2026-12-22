#!/usr/bin/env python3
"""Materialize the sequence->toughness training data for the external-GPU student run.

This is the data half of the training package (see TRAINING.md). It runs here --
no GPU, no API -- and emits one JSONL row per measured individual with everything a
GRPO/SFT trainer needs:

  idv, family, species            identity
  fold                            canonical 5-fold FAMILY-held-out assignment
                                  (species_model's family_folds, repeat 0), so a
                                  trainer does proper phylogeny-controlled CV
  toughness                       species-mean label (GJ/m^3)
  toughness_norm                  label min-max normalized to [0,1] on the GLOBAL
                                  range (see caveat below) for outcome_accuracy_reward
  n_seqs                          log sequence count (the shortcut covariate)
  seq, seq_category               longest MaSp transcript (<= max_res), raw
  features                        the 12 pooled bio_tools features (calibration_pilot)

The calibrated prompt itself is NOT materialized here: the trainer builds it per
step with calibration_pilot.build_prompt(), drawing few-shot anchors ONLY from the
fold's TRAINING families (anchors_for_family already enforces "exclude the query's
family"), so there is no leakage from eval families into any prompt. Keeping prompt
construction in one place means the SFT/GRPO student learns exactly the task the
calibration pilot validated.

Normalization caveat: toughness_norm uses the global label range for simplicity. For
a strictly leakage-free reward, renormalize per fold on the training families only --
TRAINING.md spells this out; the raw `toughness` is included so you can.

    python3 build_training_data.py --self-test
    python3 build_training_data.py --data-path sp_labels.parquet --out training_data.jsonl
"""
import argparse
import json
import sys

import numpy as np

from calibration_pilot import indiv_features, indiv_raw
from llm_species_eval import family_folds
from species_model import load_idv_grouped

TARGET = "toughness"


def build(df, max_res=700):
    tough = df[TARGET].to_numpy(float)
    lo, hi = float(np.nanmin(tough)), float(np.nanmax(tough))
    fold0 = family_folds(df)[0]  # repeat 0 of the canonical family-grouped folds
    rows = []
    for i, r in enumerate(df.itertuples()):
        cat, seq = indiv_raw(r.seqs, r.cats, max_res=max_res)
        y = float(tough[i])
        rows.append(dict(
            idv=str(r.idv), family=r.family, species=getattr(r, "species", ""),
            fold=int(fold0[i]),
            toughness=y,
            toughness_norm=float(np.clip((y - lo) / (hi - lo), 0, 1)) if hi > lo else 0.5,
            n_seqs=float(np.log(max(1, sum(1 for s in r.seqs if s)))),
            seq=seq, seq_category=cat,
            features=indiv_features(r.seqs, r.cats),
        ))
    return rows, (lo, hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--data-path", default="sp_labels.parquet")
    ap.add_argument("--out", default="training_data.jsonl")
    ap.add_argument("--max-res", type=int, default=700)
    args = ap.parse_args()

    if args.self_test or len(sys.argv) == 1:  # bare invocation == self-test (convention)
        from species_model import synthetic_dataset
        df = synthetic_dataset(n_genera=40, seed=2)
        rows, (lo, hi) = build(df, max_res=args.max_res)
        assert len(rows) == len(df)
        assert {r["fold"] for r in rows} <= set(range(5))
        # every family sits in exactly one fold (family-grouped, no family split across folds)
        fam_folds = {}
        for r in rows:
            fam_folds.setdefault(r["family"], set()).add(r["fold"])
        assert all(len(v) == 1 for v in fam_folds.values()), "a family spans >1 fold"
        assert all(0.0 <= r["toughness_norm"] <= 1.0 for r in rows)
        assert all(isinstance(r["features"], dict) and r["seq"] is not None for r in rows)
        print(f"self-test PASS ({len(rows)} rows, {len(fam_folds)} families, "
              f"5 family-grouped folds, norm range [{lo:.3f},{hi:.3f}])")
        return 0

    df = load_idv_grouped(args.data_path)
    rows, (lo, hi) = build(df, max_res=args.max_res)
    with open(args.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    folds = {}
    for r in rows:
        folds.setdefault(r["fold"], []).append(r["family"])
    print(f"wrote {len(rows)} rows -> {args.out}  (toughness norm range [{lo:.3f},{hi:.3f}])")
    for f in sorted(folds):
        fams = sorted(set(folds[f]))
        print(f"  fold {f}: {len(folds[f])} individuals, {len(fams)} families "
              f"(eval when held out): {', '.join(fams[:6])}{'...' if len(fams) > 6 else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
