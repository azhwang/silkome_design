"""Per-individual LLM traces on the measured-fiber benchmark (silk plan step 3).

One prompt per measured individual in lamm-mit/silkome-full-idv-grouped: its
MaSp sequences (all sequences if it has no MaSp), asking for the dragline
fiber's strength, toughness, Young's modulus and strain. Four conditions:

  seq_only     sequences only
  tools        + a compact per-sequence bio_tools summary
  tools_model  + tools, + the species_model predictions for this individual
               from family-grouped CV (models never trained on its family),
               given as percentiles among the 270 individuals
  taxonomy     sequences + family / genus / species. A probe, not a method:
               it measures how much the LLM gets from the clade (the shortcut
               that n_seqs exposes) or from remembering published values.

No condition sees a label. Completions are appended to a JSONL file one per
(individual, condition), so a run can be stopped and resumed. `--score`
evaluates a JSONL with llm_species_eval's family folds, partial beyond
n_seqs, within-family and pooled rho, next to species_model's family-CV
predictions on the same individuals.

Usage:
  python3 species_trace_generation.py                     # mock self-test, no API
  OPENAI_API_KEY=... python3 species_trace_generation.py --run --limit 8     # pilot
  OPENAI_API_KEY=... python3 species_trace_generation.py --run               # all 270 x 4
  OPENAI_API_KEY=... python3 species_trace_generation.py --run --sample 1 --conditions seq_only tools  # replicate
  python3 species_trace_generation.py --score species_traces.jsonl
"""

import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from llm_species_eval import family_folds, score
from silk_tool_model import tools_rich
from species_model import MASP, load_idv_grouped
from trace_generation import LLMNotConfiguredError

MODEL_NAME = "gpt-5.5"
CONDITIONS = ["seq_only", "tools", "tools_model", "taxonomy"]
TARGETS = ["strength", "toughness", "E", "strain"]
MODEL_HINTS = ["esm_masp", "tools_masp", "comp_masp"]  # species_model rows shown in tools_model

# A compact, readable subset of the 66 intensive tool features, per sequence.
TOOL_SUMMARY = {
    "poly_alanine_coverage": "all_poly_alanine_coverage",
    "poly_alanine_max_run": "all_poly_alanine_max_run",
    "GGX_coverage": "all_GGX_repeat_coverage",
    "GPGXX_coverage": "all_GPGXX_repeat_coverage",
    "proline_rich_turn_coverage": "all_proline_rich_turn_coverage",
    "beta_span_coverage": "all_beta_span_coverage",
    "mean_beta_propensity": "all_mean_beta_propensity",
    "mean_hydropathy": "all_mean_hydropathy",
    "net_charge_per_residue": "all_net_charge_per_residue",
    "disorder_margin": "all_disorder_margin",
    "top_repeat_period": "repeat_period_1",
    "top_repeat_score": "repeat_score_1",
}

INSTRUCTIONS = """You are a biophysics expert predicting the tensile mechanical properties of one \
spider's dragline silk fiber from the major ampullate spidroin (MaSp) sequences found in that \
spider's silk-gland transcriptome. The sequences are partial (assembled transcripts), so their \
lengths and number say more about sequencing depth than about the protein.

Predict the dragline fiber's properties in these units:
  strength: tensile strength, GPa
  toughness: toughness modulus, GJ/m^3 (i.e. 0.1 = 100 MJ/m^3)
  E: Young's modulus, GPa
  strain: strain at break, %

Reason step by step from the sequence features (motif content, repeat architecture, composition, \
and anything else you can justify), then give your best numeric estimate for this individual. \
Only state specific numbers about the sequences that you can see in the sequences or in the data \
given to you.

Respond in exactly this format:
<reasoning>
...
</reasoning>
<answer>
{"strength": <float>, "toughness": <float>, "E": <float>, "strain": <float>}
</answer>
"""


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def masp_set(seqs, cats):
    pairs = [(s, c) for s, c in zip(seqs, cats) if s]
    m = [(s, c) for s, c in pairs if c in MASP]
    return m or pairs


def tool_summary(seq):
    t = tools_rich(seq)
    return {k: round(float(t[v]), 3) for k, v in TOOL_SUMMARY.items()}


def model_hints(oof):
    """idv -> {target: {model: percentile}} from a species_model family-CV OOF csv."""
    o = oof.assign(idv=oof.idv.astype(str)).set_index("idv")
    hints = {}
    for t in TARGETS:
        for m in MODEL_HINTS:
            col = f"pred_{t}__{m}"
            if col not in o:
                continue
            pct = o[col].rank(pct=True) * 100
            for idv, v in pct.items():
                hints.setdefault(idv, {}).setdefault(t, {})[m] = int(round(v))
    return hints


def build_prompt(row, condition, hints=None):
    seqs = masp_set(row.seqs, row.cats)
    parts = [INSTRUCTIONS]
    if condition == "taxonomy":
        parts.append(f"Taxonomy: family {row.family}, genus {row.genus}, species {row.species}\n")
    parts.append(f"{len(seqs)} sequence(s):\n")
    for i, (s, c) in enumerate(seqs, 1):
        block = f"[{i}] {c}, {len(s)} residues\n{s}\n"
        if condition in ("tools", "tools_model"):
            block += f"tools: {json.dumps(tool_summary(s))}\n"
        parts.append(block)
    if condition == "tools_model":
        h = (hints or {}).get(str(row.idv))
        if h is None:
            raise KeyError(f"no species_model predictions for individual {row.idv}")
        parts.append(
            "\nPredictions for this individual from sequence-based regression models (ridge on ESM-2 "
            "embeddings / tool features / composition of its MaSp sequences), trained on other spider "
            "families only, as percentiles among 270 measured individuals (50 = median). These models "
            "are weak (rank correlation with measurements about 0 to 0.25); weigh them accordingly:\n"
            + json.dumps(h) + "\n")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# LLM call + parsing
# ---------------------------------------------------------------------------

_client = None
_client_lock = threading.Lock()


def call_llm(prompt):
    """Same client setup as trace_generation.call_trace_generator_llm, but also
    returns token usage. Returns (content, usage_dict)."""
    global _client
    with _client_lock:
        if _client is None:
            try:
                from openai import OpenAI
            except Exception as e:
                raise LLMNotConfiguredError(f"Failed to import openai ({type(e).__name__}: {e})") from e
            if not os.environ.get("OPENAI_API_KEY"):
                raise LLMNotConfiguredError("OPENAI_API_KEY environment variable not set.")
            _client = OpenAI(default_headers={"Accept-Encoding": "identity"}, timeout=600)
    r = _client.chat.completions.create(model=MODEL_NAME, messages=[{"role": "user", "content": prompt}])
    u = r.usage
    usage = dict(prompt_tokens=u.prompt_tokens, completion_tokens=u.completion_tokens,
                 reasoning_tokens=getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None))
    return r.choices[0].message.content, usage


def parse_answer(text):
    m = re.search(r"<answer>\s*(\{.*?\})\s*</answer>", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
        return {t: float(d[t]) for t in TARGETS}
    except (ValueError, KeyError, TypeError):
        return None


def parse_reasoning(text):
    m = re.search(r"<reasoning>(.*?)</reasoning>", text or "", re.S)
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------------------
# Batch run (resumable)
# ---------------------------------------------------------------------------

def done_keys(path):
    keys = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r.get("prediction") is not None:
                keys.add((str(r["idv"]), r["condition"], r.get("sample", 0)))
    return keys


def run_batch(df, out, conditions, hints=None, llm=call_llm, workers=8, limit=None, retries=4, sample=0):
    rows = df if limit is None else df.iloc[:limit]
    done = done_keys(out)
    jobs = [(row, c) for row in rows.itertuples() for c in conditions if (str(row.idv), c, sample) not in done]
    print(f"{len(jobs)} calls to make ({len(done)} already done) -> {out}", flush=True)
    lock = threading.Lock()
    stats = dict(ok=0, parse_fail=0, error=0, prompt_tokens=0, completion_tokens=0)

    def one(row, c):
        prompt = build_prompt(row, c, hints)
        for attempt in range(retries):
            try:
                text, usage = llm(prompt)
                break
            except LLMNotConfiguredError:
                raise
            except Exception as e:  # transient API errors: back off and retry
                if attempt == retries - 1:
                    return dict(idv=str(row.idv), condition=c, sample=sample, error=f"{type(e).__name__}: {e}",
                                prediction=None)
                time.sleep(2 ** attempt * 5)
        return dict(idv=str(row.idv), condition=c, sample=sample, model=MODEL_NAME, prediction=parse_answer(text),
                    reasoning=parse_reasoning(text), completion=text, usage=usage,
                    prompt_chars=len(prompt), n_sequences=len(masp_set(row.seqs, row.cats)))

    with ThreadPoolExecutor(workers) as ex, open(out, "a") as f:
        futs = [ex.submit(one, row, c) for row, c in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()  # LLMNotConfiguredError propagates: fail the batch fast
            with lock:
                f.write(json.dumps(r) + "\n")
                f.flush()
                key = "error" if "error" in r else ("ok" if r["prediction"] else "parse_fail")
                stats[key] += 1
                for k in ("prompt_tokens", "completion_tokens"):
                    stats[k] += (r.get("usage") or {}).get(k) or 0
            if i % 20 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} {stats}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_jsonl(df, path, oof=None, out=None, reps=300):
    recs = [json.loads(l) for l in open(path)]
    P = pd.DataFrame([dict(idv=r["idv"], condition=r["condition"], **r["prediction"])
                      for r in recs if r.get("prediction")])
    print(f"{len(recs)} records, {len(P)} with a parsed prediction; "
          f"per condition: {P.condition.value_counts().to_dict()}")
    df = df.assign(idv=df.idv.astype(str)).reset_index(drop=True)
    n_seqs = np.array([np.log(sum(1 for s in ss if s)) for ss in df.seqs])
    fold_id, family = family_folds(df), df.family.values

    preds = {}
    for c, g in P.groupby("condition"):
        m = g.groupby("idv")[TARGETS].mean().reindex(df.idv)
        for t in TARGETS:
            preds[f"llm_{c}|{t}"] = m[t].values
    covered = np.isfinite(np.nanmean(np.stack([v for v in preds.values()]), axis=0))
    for t in TARGETS:
        preds[f"n_seqs|{t}"] = np.where(covered, n_seqs, np.nan)
    if oof is not None:
        o = oof.assign(idv=oof.idv.astype(str)).set_index("idv").reindex(df.idv)
        for t in TARGETS:
            for m in MODEL_HINTS:
                if f"pred_{t}__{m}" in o:
                    preds[f"species_model[{m}]|{t}"] = np.where(covered, o[f"pred_{t}__{m}"].values, np.nan)

    results = {}
    print(f"\n{'predictor':28} {'target':10} {'n':>4} {'rho (family folds)':>21} {'partial | n_seqs':>21} "
          f"{'within-family':>14} {'pooled':>7}")
    for key in sorted(preds, key=lambda k: (TARGETS.index(k.split("|")[1]), k)):
        name, t = key.split("|")
        r = score(preds[key], df[t].values.astype(float), n_seqs, fold_id, family, reps=reps)
        results[key] = r
        wf = f"{r['within_family']:+.2f}" if r["within_family"] is not None else "n/a"
        print(f"{name:28} {t:10} {r['n']:4d} {r['rho_family_folds']:+.2f} "
              f"[{r['rho_ci95'][0]:+.2f},{r['rho_ci95'][1]:+.2f}]  "
              f"{r['partial_given_n_seqs']:+.2f} [{r['partial_ci95'][0]:+.2f},{r['partial_ci95'][1]:+.2f}]"
              f"  {wf:>12} {r['pooled']:+.2f}")
    if out:
        json.dump(results, open(out, "w"), indent=2)
        print(f"\nwrote {out}")
    return results


# ---------------------------------------------------------------------------
# Self-test (no API)
# ---------------------------------------------------------------------------

def _mock_llm_factory(df):
    """Mock LLM: tools conditions track MaSp poly-Ala (which drives synthetic
    strength); seq_only is noise; taxonomy reads the genus offset off the prompt."""
    rng = np.random.default_rng(1)
    offsets = {g: o for g, o in zip(df.genus, df.strength - df.strength.mean())}

    def llm(prompt):
        if "Taxonomy:" in prompt:
            g = re.search(r"genus (\S+),", prompt).group(1)
            s = offsets[g] + rng.normal(0, 0.1)
        elif "tools:" in prompt:
            cov = [float(x) for x in re.findall(r'"poly_alanine_coverage": ([0-9.]+)', prompt)]
            s = np.mean(cov) * 10 + rng.normal(0, 0.05)
        else:
            s = rng.normal()
        ans = {"strength": s, "toughness": rng.normal(), "E": rng.normal(), "strain": rng.normal()}
        return f"<reasoning>mock</reasoning>\n<answer>\n{json.dumps(ans)}\n</answer>", \
            dict(prompt_tokens=len(prompt) // 4, completion_tokens=10)
    return llm


def self_test():
    from species_model import synthetic_dataset
    df = synthetic_dataset(n_genera=40)
    df = df.assign(idv=[str(i) for i in range(len(df))])
    oof = pd.DataFrame({"idv": df.idv, **{f"pred_{t}__{m}": np.random.default_rng(0).normal(size=len(df))
                                          for t in TARGETS for m in MODEL_HINTS}})
    hints = model_hints(oof)
    row = next(df.itertuples())
    prompts = {c: build_prompt(row, c, hints) for c in CONDITIONS}
    out = os.path.join(tempfile.mkdtemp(), "traces.jsonl")
    s1 = run_batch(df, out, CONDITIONS, hints, llm=_mock_llm_factory(df), workers=4, limit=20)
    s2 = run_batch(df, out, CONDITIONS, hints, llm=_mock_llm_factory(df), workers=4)
    n_lines = sum(1 for _ in open(out))
    res = score_jsonl(df, out, oof, reps=50)
    label_strs = [f"{getattr(row, t):.4f}" for t in TARGETS]
    checks = [
        ("no prompt contains a label value", not any(v in p for p in prompts.values() for v in label_strs)),
        ("taxonomy only in the taxonomy condition",
         all(("Taxonomy:" in p) == (c == "taxonomy") for c, p in prompts.items())),
        ("tool summaries only in tools / tools_model",
         all(("tools:" in p) == (c in ("tools", "tools_model")) for c, p in prompts.items())),
        ("model percentiles only in tools_model",
         all(("percentiles" in p) == (c == "tools_model") for c, p in prompts.items())),
        ("resume skips finished calls", s1["ok"] == 80 and s2["ok"] == len(df) * 4 - 80
         and n_lines == len(df) * 4),
        ("answers parse", parse_answer('<answer>{"strength": 1, "toughness": 0.1, "E": 9, "strain": 20}'
                                       '</answer>') is not None and parse_answer("no answer") is None),
        ("tool-tracking mock recovers strength under family folds",
         res["llm_tools|strength"]["rho_family_folds"] > 0.5),
        ("noise condition scores ~0", abs(res["llm_seq_only|strength"]["rho_family_folds"]) < 0.2),
    ]
    print()
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    return all(ok for _, ok in checks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="generate traces (calls the API)")
    ap.add_argument("--score", metavar="JSONL", help="score a trace JSONL")
    ap.add_argument("--data-path", default="silkome-full-idv-grouped.parquet")
    ap.add_argument("--oof", default="species_model_results_family_esm35M_oof.csv",
                    help="species_model family-CV OOF csv (model hints for tools_model; comparators for --score)")
    ap.add_argument("--out", default="species_traces.jsonl")
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--limit", type=int, help="first N individuals only (pilot)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample", type=int, default=0,
                    help="replicate index: a new index draws an independent completion per (individual, condition)")
    ap.add_argument("--seed", type=int, default=0, help="shuffle seed for individual order")
    args = ap.parse_args()

    if args.run:
        df = load_idv_grouped(args.data_path)
        df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)  # pilot = random individuals
        hints = model_hints(pd.read_csv(args.oof)) if "tools_model" in args.conditions else None
        stats = run_batch(df, args.out, args.conditions, hints, workers=args.workers, limit=args.limit,
                          sample=args.sample)
        print("done", stats)
    elif args.score:
        oof = pd.read_csv(args.oof) if args.oof and os.path.exists(args.oof) else None
        score_jsonl(load_idv_grouped(args.data_path), args.score, oof,
                    out=args.score.replace(".jsonl", "_scores.json"))
    else:
        print("No --run / --score: mock self-test (no API calls).\n")
        sys.exit(0 if self_test() else 1)


if __name__ == "__main__":
    main()
