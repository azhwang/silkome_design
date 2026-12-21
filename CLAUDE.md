# Silkome Reasoning Pipeline

## What this project is

A staged pipeline for training a tool-augmented reasoning model to predict
protein fiber-level mechanical properties from sequence — validated on
spider silk (the "silkome"), with the goal of a **transferable reasoning
capability**, not a silk-specific regressor. Silk is the sandbox because it
has strong domain priors and a large labeled dataset; the deliverable is a
method that should generalize to other protein families.

## Research design (current framing — Dec 2026)

This is the scientific framing the project is organized around; the
engineering roadmap below is the apparatus that serves it.

- **Question.** Starting from an LLM with no protein-specific help, how much
  directed (protein-specific) prior knowledge — ESM embeddings,
  bioinformatics-tool outputs — must it be given before it can model a
  protein class's mechanical properties *beyond the dominant shortcut*
  (chain length)?
- **Hypothesis ("critical mass").** There is a threshold of directed prior
  knowledge: below it, added knowledge buys little beyond length; past it,
  performance jumps. The threshold may vary across protein classes/systems.
- **Ordinal axis.** Rather than only the discrete rungs (LLM alone / LLM +
  tools / LLM + ESM), sweep ESM embedding size (35M → 150M → 650M → 3B) as a
  monotonic axis of "more of the same kind of prior knowledge."
- **Expected result (falsifiable).** If the hypothesis holds,
  strength-beyond-length is ~flat as knowledge increases until some point,
  then jumps. The null is a smooth curve or no gain. Toughness being
  ~entirely length is consistent with "no beyond-length signal to titrate,"
  which is why it is not a usable target (see below).
- **Property of record: strength.** It retains real residual signal beyond
  length (partial Spearman ~+0.2 to +0.3). **Toughness is dropped as a
  modeling target:** it is ~entirely chain length and the labels are likely
  simulated, so a jump could not be distinguished from a degenerate label.
  Recorded toughness results below are kept as evidence for that call, not
  as an active target.
- **Datasets.** Silk (silkome) as the complex, multi-scale testbed; a
  peptide set as the simpler-structure parallel, to test whether the
  critical mass varies by class.
- **Honest status of the core claim.** Across everything run so far, the LLM
  conditions (alone and + tools) sit *below* the length baseline and below
  ESM; ESM-alone is the strongest and barely beats composition. The
  apparatus is built but **no critical-mass jump has appeared yet** — that
  is the open measurement, not a settled result. The LLM's exact role on the
  ordinal axis (a reasoner evaluated on top of each knowledge level vs. a
  rung of its own) is still being pinned down.

Full roadmap (5 stages):
0. **Tool validation** — confirm bioinformatics tools match known biology
1. **Warm traces** — GPT-5.5 + tools generate grounded reasoning traces;
   audit hallucination rate
2. **Grounded ORPO** — preference pairs that isolate reasoning quality from
   lucky guessing
3. **Staged GRPO** — multi-component reward, brought online one signal at a
   time
4. **Transfer check** — held-out protein family confirms the method
   generalizes

## Current status (update this section as work progresses)

- **Stage 0 (tool validation): DONE.** `bio_tools.py` implements 5
  dependency-free bioinformatics analyses with a built-in validation
  harness (`python3 bio_tools.py`) checked against known biology + the real
  PySp sequence from the original handoff doc.
- **Stage 1 (grounding + trace generation): DONE — real pilot run.**
  `grounding_checker.py` cross-checks trace claims against tool outputs.
  `trace_generation.py`'s `call_trace_generator_llm` is wired to a real
  OpenAI-compatible client (GPT-5.5). A real 200-sample pilot batch against
  `d5ma00154d1_suppl.csv` (via `pilot_batch_driver.py`) succeeded 200/200
  with 0 API errors: mean grounding score 0.994, 86% of traces fully
  grounded, 5,259 claims checked. Getting there required manually reading
  failing claims (not trusting the aggregate score) and fixing several real
  grounding-checker bugs along the way — see "Bugs found and fixed" in
  README.md.
- **Stage 2/3 (grounded ORPO): VALIDATED on real data at small scale.**
  `orpo_trace_pool.py` generates real grounded + shortcut (tool-withheld)
  completions and builds preference pairs via `orpo_pair_construction.py`.
  A real n=30 run (120 LLM calls, 0 errors) produced 60 pairs across 4
  types (`same_answer`, `standard`, `anti_shortcut`, `standard_fallback`),
  with 97% of prompts showing genuine reasoning-quality diversity between
  the grounded and shortcut completions. **Not yet scaled to the full
  warm-trace set.**
- **Baseline check (`llm_vs_regressor_comparison.py`): traces do NOT predict
  well.** On 437 sequences from the n=500 run, LLM traces have Spearman
  -0.06 (strength) / -0.40 (toughness) vs. +0.57 / +0.98 for length alone;
  predict-the-mean beats them on absolute error; and a constant mean guess
  is "correct" (error <= 0.1) 93% of the time vs. 8% for tool-grounded
  traces, so the ORPO correctness label is not informative as defined.
  Labels derive from force-extension vectors (likely simulated), and
  toughness is ~entirely chain length. Details in README.md. Cause of the
  negative correlations (found later): LLM predictions are flat-to-falling
  with chain length while the per-chain labels rise with it. The traces
  reason about intensive material properties from motifs, and the
  predictions are miscalibrated toward mid-scale. Beyond length, the LLM
  keeps a small strength signal (partial rho +0.16).
- **Shortcut-controlled benchmark baselines (`silk_regressor.py`): RUN on
  real data (1,726 unique sequences).** Beyond-length partial Spearman is
  modest for every model: about +0.2 to +0.3. ESM-2 650M is best (+0.31
  strength / +0.29 toughness with length), barely ahead of 35M and close to
  dipeptide composition. Table in README.md.
  Cluster-grouped CV ridge baselines (length / composition / dipeptide /
  bio_tools / ESM-2 embeddings) reporting Spearman plus partial Spearman
  given length. Writes the `silk_regressor_results*` files that
  `llm_vs_regressor_comparison.py` reads. This is the first piece of a
  planned benchmark paper (LLM reasoning vs. embedding models vs. length
  shortcut). The earlier numbers above came from a local, uncommitted
  version of this script; reconcile if that version still exists.
- **Peptide track pilots (README "Peptide track"): RUN.**
  `unfolding_force_benchmark.py`: on BSDB simulated unfolding force, ESM-2
  35M gets partial rho +0.67 beyond length vs. +0.32 to +0.39 for
  composition, stable under stricter clustering. Trained on simulation it
  ranks 16 Sikora-2009 measured AFM forces at rho +0.63 (+0.37 without
  cohesins), and 20 MechanoProDB measured domain forces at rho +0.39
  (partial +0.49 beyond length; `--mpdb-dir`). On isolated domains length is
  flat (-0.05), so that signal is already beyond size, but n is small and
  CIs cross zero. MechanoProDB came from its GitLab mirror (fm4b_lab/
  mechanoprotein-db); the live server fails TLS here.
  `measured_force_benchmark.py` (+ `cluster/run_measured_force.sbatch`)
  pools both measured sources into one deduplicated set (n counts
  proteins, not PDB entries) and scores ESM-2 35M-3B on a GPU. Sandbox
  preview (35M, no mmCIF, n=26): rho +0.50 [+0.09, +0.80], partial +0.55;
  robust to pulling speed and to leaving any one protein out. **Awaiting
  the cluster run** (user runs it: mmCIF domain recovery + 150M/650M/3B).
  `peptide_gprime_miner.py`: rule-based G' text mining yields ~6 correct
  records from 99 papers; the 200-record gate needs a reader (LLM or
  human) that resolves peptide code names and figure values.
- **Stage 4 (staged GRPO reward): SCAFFOLDED, not runnable yet.**
  `staged_grpo_rewards.py`'s reward functions are tested on synthetic
  examples. `call_prm_judge()` is an unimplemented stub — needed for Stage
  3 of the reward schedule (not to be confused with pipeline Stage 3/ORPO;
  the staged reward schedule's own stages 1-4 are internal to that file).
- **No training has been run.** No SFT, ORPO, or GRPO training has been
  executed. Everything above is data/reward pipeline scaffolding.

**Immediate next step:** before scaling `orpo_trace_pool.py` further, make
the traces predictive and fix the correctness label (see the baseline check
above) — otherwise ORPO would reinforce faithful-but-uninformative
reasoning. Then: wire and validate `call_prm_judge()` (currently an unimplemented stub) in
`staged_grpo_rewards.py` against held-out human/independent-model labels,
then run the first real training pass (no SFT/ORPO/GRPO training has been
executed yet — everything above is a validated but untrained pipeline).

## Setup

```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # then fill in OPENAI_API_KEY
```

Every script reads `OPENAI_API_KEY` from the environment (never hardcode
it). Loading `.env` requires either `python-dotenv` (not currently a hard
dependency — add it and a `load_dotenv()` call if you want this instead of
`export`-ing the variable manually) or just `export OPENAI_API_KEY=...` in
your shell before running anything.

## Running things

```bash
# Regression-check every module (each has a __main__ demo/test)
for f in grounding_checker orpo_pair_construction staged_grpo_rewards bio_tools trace_generation silk_regressor unfolding_force_benchmark peptide_gprime_miner; do
  python3 $f.py
done

# Test the pilot batch driver without a dataset file or API key
python3 pilot_batch_driver.py --use-mock

# Real pilot batch (once OPENAI_API_KEY is set and the dataset is available)
python3 pilot_batch_driver.py --data-path <path-to-silkome-dataset> --n-samples 200
```

## Non-obvious gotchas (read before touching the LLM-calling code)

- **The model is reasoning-tier and has a narrow parameter surface.**
  `temperature` cannot be overridden (must stay at the default of 1) — the
  API rejects any other value with a 400. If a future error complains about
  an unsupported parameter (e.g. `max_tokens` vs `max_completion_tokens`),
  it's likely the same root cause: this model class supports fewer
  standard chat-completion parameters than typical.
- **Response decompression can break** depending on the local
  `openai`/`httpx`/`brotli`/`zstandard` version combination — surfaces
  misleadingly as `openai.APIConnectionError`, but the real cause is a
  `TypeError` inside the decompressor, not an actual network problem. The
  code already sends `Accept-Encoding: identity` to sidestep this by
  avoiding compressed responses entirely; if you still hit it, try
  `pip install --upgrade --force-reinstall brotli zstandard`, and if that
  fails, isolate in a clean venv rather than continuing to patch a shared
  environment — this and two other dependency conflicts (aiohttp, the
  temperature param) all surfaced in the same anaconda base environment in
  a row, which is itself a signal to isolate rather than keep patching.
- **`LLMNotConfiguredError`** (in `trace_generation.py`) is deliberately
  distinct from transient API errors — it's raised for missing
  keys/packages and deliberately *not* retried by `pilot_batch_driver.py`'s
  retry-with-backoff wrapper, and causes the whole batch to fail fast
  rather than logging a confusing per-sample error for every single item.
  Keep this distinction if you add new failure modes to the LLM call.
- **The grounding checker needed real model output to find its real bugs.**
  Five bugs were found and fixed only after running actual GPT-5.5
  completions (not the synthetic test examples): markdown list markers
  ("1.", "2.") being parsed as fake claims, numeric tolerance far too loose
  (matched wrong tool-output fields by coincidence), Python's `bool`-is-an-
  `int` subclass landmine, span claims missed unless phrased with a
  "residue"/"position" keyword, and a terminology gap where "beta-sheet" in
  prose didn't match the tool's literal `beta_propensity` field name (fixed
  with a synonym-to-field-name mapping in `_STRUCTURAL_TERM_KEY_HINTS`).
  **Takeaway: don't trust a grounding score at face value until you've
  manually read a few of its "OK"s, not just its "FAIL"s** — the checker
  can be wrong in either direction, and was, twice, before real data
  exposed it. If you extend the checker further, re-run it against a real
  completion, not just synthetic examples, before trusting new logic.

## Known gaps / things that need your input

- `pilot_batch_driver.py`'s `_COLUMN_ALIASES` (dataset column-name
  matching) is a best guess, never validated against the real silkome
  dataset schema. Spot-check `load_dataset()`'s output against a few real
  rows before a full pilot run.
- `MODEL_NAME = "gpt-5.5"` in `trace_generation.py` may not match your
  provider's actual deployment/model string — confirm against your
  provider's dashboard.
- `call_prm_judge()` in `staged_grpo_rewards.py` is unimplemented. Same
  wiring pattern as `call_trace_generator_llm` applies — validate its
  judgments against held-out human/independent-model labels before
  enabling Stage 3 of the reward schedule; an unvalidated judge steering RL
  gradients is a silent reward-hacking vector.
- `MOTIF_PATTERNS` (`bio_tools.py`), `_KNOWN_MOTIF_TERMS`, and
  `_STRUCTURAL_TERM_KEY_HINTS` (`grounding_checker.py`) are starter
  vocabularies — extend together as tooling grows, and watch for the same
  naming-convention mismatch failure mode that was already found once
  between these two files.
- No automated test suite exists yet — each module's `__main__` block is a
  worked-example smoke test, not a pytest suite. Worth converting if this
  project grows much further; ask before assuming this is wanted.

## Code conventions used so far

- No hardcoded credentials, ever — environment variables only.
- A distinct `*NotConfiguredError` (not a generic exception) for
  missing-credential/missing-package failures, so callers can fail fast
  instead of retrying something that will never succeed.
- Every module is runnable standalone (`python3 <file>.py`) with a
  demonstrative `__main__` block — keep this pattern for new modules.
- Prefer real, tested, dependency-free implementations over stubs
  wherever the logic doesn't actually require an external API
  (`bio_tools.py` is the example — real Kyte-Doolittle/Chou-Fasman/Uversky
  algorithms, not placeholders). Reserve stubs for things that genuinely
  require credentials or infrastructure you don't have.
