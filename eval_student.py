#!/usr/bin/env python3
"""Evaluate the trained sequence->toughness student with the benchmark's own metric.

Two steps (see TRAINING.md):
  --generate : for one fold, run the fold's trained adapter on its HELD-OUT families'
               individuals (calibrated prompt, anchors from training families only) and
               write per-individual predictions to a JSONL.
  --score    : combine the 5 folds' prediction JSONLs into a full out-of-fold vector and
               score it exactly like every other model in the benchmark -- family-CV
               within-fold Spearman + partial beyond n_seqs (llm_species_eval.score) --
               so the student's number is directly comparable to ESM-2 +0.33.

Heavy stack (torch/transformers) is imported only for --generate; --score and --dry-run
run on CPU with nothing installed.

    python3 eval_student.py --dry-run --data-path sp_labels.parquet --fold 0
    python3 eval_student.py --generate --data-path sp_labels.parquet --fold 0 \
        --model Qwen/Qwen2.5-7B-Instruct --adapter runs/fold0 --out preds/fold0.jsonl
    python3 eval_student.py --score --data-path sp_labels.parquet --preds 'preds/fold*.jsonl'
"""
import argparse
import glob
import json
import time
import sys

import numpy as np

from build_training_data import build_fold_dataset
from calibration_pilot import parse_answer
from llm_species_eval import family_folds, score as cv_score
from species_model import load_idv_grouped

TARGET = "toughness"


def _eval_rows(df, fold, k, features):
    rows, _ = build_fold_dataset(df, fold, k=k, features=features)
    return [r for r in rows if r["split"] == "eval"]


def generate(df, fold, model_name, adapter, k, features, out, max_new=640,
             dtype="fp16", load_4bit=False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from train_student import disable_hub_kernels
    disable_hub_kernels()  # same Hub-kernel trust failure hits model init here

    td = torch.float16 if dtype == "fp16" else torch.bfloat16  # V100S (sm_70): fp16 only
    tok = AutoTokenizer.from_pretrained(model_name)
    load_kw = dict(device_map="auto")
    if load_4bit:             # for a base model too large for one card at fp16
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=td)
    try:                      # transformers >=5 renamed torch_dtype -> dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=td, **load_kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=td, **load_kw)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    rows = _eval_rows(df, fold, k, features)
    t0, parsed = time.time(), 0
    with open(out, "w") as fh:
        for n, r in enumerate(rows, 1):
            msgs = [{"role": "user", "content": r["prompt"]}]
            # Newer transformers return a BatchEncoding here (return_dict defaults to
            # True), older ones a bare tensor; handle both and always pass the
            # attention mask through to generate().
            try:
                enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True)
            except TypeError:
                enc = {"input_ids": tok.apply_chat_template(
                    msgs, add_generation_prompt=True, return_tensors="pt")}
            if hasattr(enc, "to"):
                enc = enc.to(model.device)
            else:
                enc = {k: v.to(model.device) for k, v in enc.items()}
            plen = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
            text = tok.decode(gen[0, plen:], skip_special_tokens=True)
            _pred = parse_answer(text)
            parsed += _pred is not None
            fh.write(json.dumps(dict(idv=r["idv"], family=r["family"], fold=fold,
                                     pred=_pred)) + "\n")
            fh.flush()
            if n == 1 or n % 5 == 0:
                el = time.time() - t0
                eta = el / n * (len(rows) - n) / 60
                print(f"  fold {fold}: {n}/{len(rows)}  "
                      f"{el/n:.1f}s/item  ETA {eta:.0f} min  "
                      f"parsed={parsed}/{n}")
    print(f"wrote {len(rows)} predictions -> {out}")


def score(df, pred_globs):
    preds = {}
    files = []
    for g in pred_globs:
        files += glob.glob(g)
    for path in files:
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("pred") is not None:
                    preds[str(r["idv"])] = float(r["pred"])
    idv = df.idv.astype(str).values
    pred = np.array([preds.get(i, np.nan) for i in idv])
    y = df[TARGET].to_numpy(float)
    z = np.array([np.log(max(1, sum(1 for s in ss if s))) for ss in df.seqs])
    res = cv_score(pred, y, z, family_folds(df), df.family.values, reps=500)
    cov = int(np.isfinite(pred).sum())
    print(json.dumps(dict(
        files=len(files), coverage=cov, n=len(idv),
        rho_family_folds=round(res["rho_family_folds"], 4),
        rho_ci95=[round(x, 4) for x in res["rho_ci95"]],
        partial_given_n_seqs=round(res["partial_given_n_seqs"], 4),
        pred_cv=round(float(np.nanstd(pred) / np.nanmean(pred)), 3) if cov else None,
        bar_esm_35M=0.328, bar_comp_tools=0.26, family_null95=0.23,
    ), indent=1))
    return res


def dry_run(df, fold, k, features):
    rows = _eval_rows(df, fold, k, features)
    assert rows, "no eval rows"
    assert all("toughness=" in r["prompt"] for r in rows)
    # oracle sanity: feed the true labels as 'predictions' and confirm scoring is wired
    # (should give a high rho on the eval families).
    tmp = "/tmp/eval_dry.jsonl"
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(json.dumps(dict(idv=r["idv"], fold=fold, pred=r["toughness"])) + "\n")
    print(f"dry-run: fold {fold} has {len(rows)} eval individuals; "
          f"scoring with true labels as preds (oracle sanity):")
    score(df, [tmp])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data-path", default="sp_labels.parquet")
    ap.add_argument("--fold", type=int, default=0, choices=range(5))
    ap.add_argument("--features", choices=["tools", "raw"], default="tools")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16",
                    help="V100S (sm_70): fp16; Ampere+: bf16")
    ap.add_argument("--load-4bit", action="store_true",
                    help="NF4 quantization, for a base model too large for one card "
                         "at fp16 (e.g. 32B on a 32 GB V100S). Untested on sm_70.")
    ap.add_argument("--out", default="preds/fold0.jsonl")
    ap.add_argument("--preds", nargs="+", default=["preds/fold*.jsonl"])
    args = ap.parse_args()

    if len(sys.argv) == 1:  # bare invocation == synthetic dry-run (regression-loop smoke test)
        from species_model import synthetic_dataset
        dry_run(synthetic_dataset(n_genera=40, seed=3), 0, 8, "tools")
        return 0

    df = load_idv_grouped(args.data_path)
    if args.dry_run or not (args.generate or args.score):
        dry_run(df, args.fold, args.k, args.features)
    elif args.generate:
        import os
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        generate(df, args.fold, args.model, args.adapter, args.k, args.features,
                 args.out, dtype=args.dtype,
                 load_4bit=args.load_4bit)
    elif args.score:
        score(df, args.preds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
