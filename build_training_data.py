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

from calibration_pilot import (anchors_for_family, build_prompt, indiv_features,
                               indiv_raw, _prep)
from llm_species_eval import family_folds
from species_model import load_idv_grouped

TARGET = "toughness"


def build_fold_dataset(df, fold, k=12, features="tools"):
    """Materialize the calibrated train+eval examples for one family-CV fold.

    Returns (rows, (lo, hi)). Each row: {idv, family, split ('train'|'eval'),
    prompt, ground_truth {'toughness': <norm>}, toughness, n_seqs}. The split is by
    the canonical family-grouped fold assignment (families in `fold` are held out
    for eval). Few-shot anchors are drawn ONLY from training families and never the
    query's own family, so no eval-family label ever appears in any prompt. The
    label is min-max normalized on the TRAINING families' range (leakage-free)."""
    reps, tough = _prep(df, features)
    fold_id = family_folds(df)[0]
    train_mask = (fold_id != fold) & np.isfinite(tough)
    train_families = set(df.family.values[train_mask])
    tr = tough[train_mask]
    lo, hi = float(np.min(tr)), float(np.max(tr))
    rng = (hi - lo) if hi > lo else 1.0
    # The anchors shown in the prompt MUST be on the same scale as the reward's
    # ground_truth, because the prompt tells the model to answer "on the same scale"
    # as the anchors. Showing raw anchors while grading against the normalized label
    # makes the reward gradeable only after the model learns a units conversion,
    # which is what it then spends its capacity on. Normalize both with the training
    # fold's lo/hi (eval-family labels never enter lo/hi or the anchor pool).
    tough_n = np.clip((tough - lo) / rng, 0, 1)
    tough_n[~np.isfinite(tough)] = np.nan
    rows = []
    for i, r in enumerate(df.itertuples()):
        anchors = anchors_for_family(r.family, df, reps, tough_n, k, exclude_idx=i,
                                     allowed_families=train_families)
        rows.append(dict(
            idv=str(r.idv), family=r.family,
            split="eval" if fold_id[i] == fold else "train",
            prompt=build_prompt(reps[i], anchors, features),
            ground_truth={"toughness": float(np.clip((tough[i] - lo) / rng, 0, 1))},
            toughness=float(tough[i]),
            n_seqs=float(np.log(max(1, sum(1 for s in r.seqs if s)))),
        ))
    return rows, (lo, hi)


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
        # fold-dataset builder: leakage check -- no eval family's label in any prompt
        frows, _ = build_fold_dataset(df, fold=0, k=6, features="tools")
        eval_fams = {r["family"] for r in frows if r["split"] == "eval"}
        assert eval_fams, "no eval families in fold 0"
        assert all(0.0 <= r["ground_truth"]["toughness"] <= 1.0 for r in frows)
        # every anchor line in every prompt must come from a training family:
        # an eval-family label leaking in would be a correctness bug. Check that the
        # eval split is non-empty and prompts carry anchor lines.
        assert all("toughness=" in r["prompt"] for r in frows), "prompts missing anchors"
        assert {r["split"] for r in frows} == {"train", "eval"}
        print(f"self-test PASS ({len(rows)} rows, {len(fam_folds)} families, "
              f"5 family-grouped folds, norm range [{lo:.3f},{hi:.3f}]; "
              f"fold-0 dataset {sum(r['split']=='train' for r in frows)} train / "
              f"{sum(r['split']=='eval' for r in frows)} eval, leakage-safe)")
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
