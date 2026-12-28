# Silkome Reasoning Pipeline

## What this project is

A staged pipeline for training a tool-augmented reasoning model to predict
protein fiber-level mechanical properties from sequence — validated on
spider silk (the "silkome"), with the goal of a **transferable reasoning
capability**, not a silk-specific regressor. Silk is the sandbox because it
has strong domain priors and a large labeled dataset; the deliverable is a
method that should generalize to other protein families.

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
- **Silk plan step 2, tool-only model (`silk_tool_model.py`): RUN.**
  Per-chain labels: GBM on 66 intensive tool features reaches partial rho
  +0.29 strength / +0.23 toughness beyond length, about ESM-2 650M; beats
  composition on strength only (+0.07 [+0.01,+0.13]).
- **`d5ma00154d2_suppl.csv` `pre_*` columns are a generative model's
  PREDICTIONS, not measured fiber labels** (run-on `Pred_Prop` vectors of
  up to 32 numbers; values are normalized outputs decoded with SSDB's
  min/max; only 117/449 match an SSDB sample). An earlier session called
  them measured per-species labels: wrong. **All results scored against
  them are retracted** (LLM-vs-fiber, `--labels fiber`, the per-species
  table). The code (`silk_tool_model.py --labels fiber`,
  `fiber_label_eval.py`, `species_model.py`) stays valid for real
  species-level labels.
- **Measured fiber labels, linked to sequences (`species_model.py`): RUN.**
  HF `lamm-mit/silkome-full-idv-grouped`: 270 measured individuals (224
  species, 111 genera, 26 families), each with all of its silkome sequences
  and the dragline's toughness / E / strength / strain. All 270 match the
  Spider Silkome Database API exactly. Findings: (1) the number of
  sequences per individual is a clade shortcut (Araneidae have ~20 and
  tougher, more extensible silk): it predicts toughness and strain at
  +0.3 under genus CV but ~0 within families. (2) Under family-grouped CV
  the best candidate is MaSp -> toughness (+0.18 to +0.23 beyond n_seqs
  for tools, ESM-2 35M and 650M), but only the 35M cell clears the
  family-wise permutation test (p = 0.02; 650M p = 0.06): not yet
  established. Composition -> strain (+0.19 beyond n_seqs) is the other
  candidate. Strength and E: nothing. Table in README.md.
- **LLM traces on the measured-fiber benchmark (`llm_species_eval.py`):
  no signal, but uninformative.** The n=500 d1 fragments map, by substring,
  onto 173 individuals (11 families, 119 Araneidae). LLM vs fiber
  property, family folds: -0.20 to +0.18, every CI spans 0; the d1
  per-chain labels and the trained ESM species model also score ~0 on this
  subset. The existing traces can't test fiber-level prediction.
- **Per-individual LLM traces (`species_trace_generation.py`): RUN, all 270
  x 4 conditions, 1,080 GPT-5.5 calls, 0 errors.** Family folds:
  sequence alone gives ~0. With tool outputs: toughness +0.18 (+0.14
  beyond n_seqs), E +0.13 (no regressor gets E). Gains over sequence-only
  are +0.08 to +0.14 with CIs touching 0. The LLM doesn't beat ESM on
  toughness (+0.26). Shown model percentiles, it copies them (rho +0.7 to
  +0.8) and adds nothing. Taxonomy adds toughness via the clade.
  Predictions are compressed (CV 0.1-0.2 vs 0.4-0.6 measured) and track
  n_seqs. Table in README.md.
- **The tools gain does NOT replicate (`trace_gain_test.py`).** A second
  independent sample of seq_only and tools (540 calls): tools scores -0.01
  to +0.07; the averaged tools - seq_only gap is not significant (p >= 0.2
  on every property). Test-retest is +0.55 to +0.76: the LLM's judgments
  are consistent but don't track the measurements. No LLM cell clears the
  family-wise null. One sample per prompt can't rank conditions (the swing
  between draws is about 0.15).
- **Benchmark ceiling (`benchmark_ceiling.py`): the low scores are a DATA
  ceiling.** Leave-one-out species-mean oracle (the most any
  sequence-constant-within-species predictor can score at the individual
  level) is only +0.21 strength / +0.26 toughness / +0.19 E / +0.26 strain
  -- ESM-2 toughness +0.26 already saturates it. Between-group variance
  share: species 0.73, genus 0.35-0.49, family 0.07-0.09 (strength, E) /
  0.20-0.26 (toughness, strain), so under family-CV there is ~nothing to
  predict for strength and E. Known-biology MaSp features (MaSp2 frac,
  proline/GPGXX, poly-A runs) carry the textbook signal POOLED (toughness
  +0.21, strain +0.28) but collapse WITHIN families (+0.1-0.17), i.e. the
  signal is between-clade (phylogeny), which family-CV removes. Raising the
  ceiling needs more families or replicate-averaged species labels, not a
  better model. Table in README.md.
- **Lower-noise species-mean labels (`ssdb_labels.py`): first solid positive
  result.** Pooling SSDB's extra same-species dragline measurements into
  species-mean labels (112/270 rows denoised) lifts every toughness/strain
  cell ~+0.07. Family-held-out CV, family-wise permutation test (null 95th
  +0.23) now passes FOUR cells: toughness from ESM-2 35M +0.33 (p=0.00),
  composition +0.26 (p=0.01), tools +0.26 (p=0.01); strain from composition
  +0.27 (p=0.01). Toughness-from-MaSp-sequence generalizes across held-out
  families, corroborated by three independent feature families; ESM-2 650M does not
  beat 35M (toughness +0.28 family / +0.36 genus), so robust to embedding
  size but not strengthened by it. Strength and
  E still ~0 (no between-family signal to recover). Genus CV agrees
  (toughness/strain partial beyond n_seqs +0.10-0.25, ESM highest). No new
  families (still 26). Table in README.md.
- **LLM traces re-scored vs species-mean labels (`species_trace_generation.py
  --score`): still below the regressor.** On the denoised benchmark, family
  folds: LLM tools toughness +0.12 (2-sample avg, partial +0.06), seq_only
  +0.15, tools_model/taxonomy +0.20-0.21 (1 sample) -- all well under ESM-2
  +0.33 (partial +0.29). Denoising lifted the regressor (+0.26->+0.33) but
  not the LLM (predictions unchanged, only the target got cleaner). No LLM
  condition reaches the regressor bar on the benchmark where real signal now
  exists, so ORPO/GRPO stay unjustified (nothing above the regressor to
  train toward). Table in README.md.
- **Fixed: `proline_rich_turn` matched poly-Ala; checker ignored
  underscore motif names.** `bio_tools.py` now requires prolines
  (`(?:A?P){3,}A?`, >= 6 residues); `grounding_checker.py` motif terms also
  match their underscore forms (`poly_alanine`, `proline_rich_turn`, ...),
  which ~1,400 mentions in the n=500 traces used and were never checked.
  Offline re-score of all 2,000 stored traces: grounded-prompt mean
  0.993 -> 0.992, fully grounded 842 -> 814; no trace crosses the 0.7
  bucket threshold, so the existing ORPO pairs stand. Stored
  `grounding_score` values in old JSON files are from the old code.
- **Calibration pilot (`calibration_pilot.py`): few-shot calibration gets
  reasoning-from-sequence to the regressor bar on toughness.** The LLM's prior
  weakness was miscalibration (predictions compressed, CV 0.1-0.2 vs 0.48
  measured), not ignorance. Showing GPT-5.5, in context, 12 OTHER-family
  spiders with their MaSp tool features and measured toughness, then asking for
  a calibrated estimate (anchors exclude the query's family -> no fold leakage),
  lifts family-CV toughness to **+0.266 [+0.14,+0.38], partial +0.237**
  (2-sample avg; samples +0.258/+0.274; 540 calls, 0 errors) -- up from the prior
  LLM best ~+0.12-0.20, and the compression is fixed (pred CV 0.43 ~ label 0.48).
  **Now reproducible: test-retest +0.95** (vs +0.55-0.76 for the uncalibrated
  traces). Clears the +0.23 family-wise null; matches the composition/tools
  regressors (+0.26). Control baselines on the SAME 12 features: in-context KNN
  +0.19-0.21 (LLM beats it, so not nearest-neighbor), ridge +0.28 (LLM ~matches,
  does not exceed). **Raw-sequence variant (`--features raw`, longest MaSp seq,
  k=8): +0.253, partial +0.215 -- no better than the 12-feature summary**, so the
  LLM extracts no extra toughness signal from raw sequence than from hand
  features; neither reaches ESM-2 (+0.33). So calibration makes the LLM a reliable
  in-context *regressor* at the hand-feature/linear bar but not past it; beating
  ESM via reasoning is the motivation for training a student (`TRAINING.md`).
  Numbers in `calibration_pilot_results.json`. **Infra:** this container has NO
  GPU (4 CPU / 15 GB), so any SFT/ORPO/GRPO student training needs external GPU +
  a trainable open-weights model (GPT-5.5 is API-only). The reward arm is mostly
  ready (`staged_grpo_rewards.py`: `outcome_accuracy_reward` +
  `calibration_reward_grouped` target exactly correctness + compression).
- **Training package for the sequence->toughness student: SCAFFOLDED +
  CPU-DRY-RUN-VALIDATED (runs on the lab GPU node).** `TRAINING.md` is the
  runbook (incl. SLURM/SSH and the access note: this sandbox can't reach
  internal lab hosts, so training runs on the node). Harness:
  `train_student.py` (TRL GRPOTrainer + PEFT LoRA, one family-CV fold,
  `--dry-run` validates data+reward on CPU with no GPU libs) and
  `eval_student.py` (`--generate` on the held-out fold then `--score` family-CV
  via `llm_species_eval.score`, directly comparable to ESM; `--dry-run`
  oracle-checks scoring). Both build leakage-safe per-fold prompts from
  `build_training_data.build_fold_dataset()` (anchors from training families
  only; label normalized on the training fold's range). `toughness_reward.py`
  wraps `outcome_accuracy_reward` (accuracy + small format bonus, monotone).
  `requirements-train.txt` pins the GPU-node deps. Bare `python3
  train_student.py` / `eval_student.py` run a synthetic dry-run (in the
  regression loop). Nothing trained yet; student = an open model
  (Qwen2.5-7B / Llama-3.1-8B).
- **Stage 4 (staged GRPO reward): SCAFFOLDED, not runnable yet.**
  `staged_grpo_rewards.py`'s reward functions are tested on synthetic
  examples. `call_prm_judge()` is an unimplemented stub — needed for Stage
  3 of the reward schedule (not to be confused with pipeline Stage 3/ORPO;
  the staged reward schedule's own stages 1-4 are internal to that file).
- **GRPO student: FULL RUN DONE -- NEGATIVE RESULT.** Five folds x 2 epochs of
  TRL GRPO + LoRA on Qwen2.5-7B-Instruct, on MIT Engaging
  (`sched_mit_buehler_gpu`, V100S-32GB), all inside the 12 h walltime (array
  34373159; ~10.5-11.5 h/fold at ~165 s/step). Out-of-fold over all 270
  individuals, scored by the same path as ESM-2: **rho +0.024
  [-0.123,+0.158], partial -0.002, pred_cv 0.317, coverage 270/270** -- CI
  spans zero, far under ESM-2 (+0.33), composition/tools (+0.26), calibrated
  GPT-5.5 (+0.27) and the +0.23 family-wise null. Numbers in
  `student_grpo_results.json`.
  **Why, and why it is not an optimization failure:** reward is
  `1 - |pred-target|` (+0.1 format), so accuracy = logged reward - 0.1. Final
  training accuracy was 0.67-0.88 against a **best-constant (median) baseline
  of 0.82-0.85** -- folds 1-3 only matched a constant prediction and folds 0/4
  came in below it, i.e. the student never learned to condition on the sequence
  even on its own training prompts (so: not overfitting either). Training health
  was fine throughout (`frac_reward_zero_std` 0 on every step, kl 0.003-0.0097
  at lr 5e-6, reward_std 0.2-0.47).
  **A rank-based reward is NOT the fix** (an earlier version of this file said
  the reward's base-rate floor was the cause -- that was wrong). A GRPO group is
  N completions of ONE prompt sharing one target, and the advantage is
  group-standardized, so a constant offset cancels exactly and a rank transform
  of a reward monotone in |pred-target| preserves the advantage ordering
  identically; `python3 toughness_reward.py` checks both. **The real constraint
  is base-model capability, now MEASURED** (`eval.sbatch ADAPTER=none`, all 270,
  100% parse): untrained Qwen2.5-7B **+0.102 [-0.052,+0.243]** and untrained
  Qwen2.5-14B **+0.072 [-0.083,+0.216]**, both CIs spanning 0, vs calibrated
  GPT-5.5 +0.27. So (a) the trained student (+0.024) does NOT beat its own
  untrained base (+0.102) -- training sharpened nothing; (b) scaling 7B -> 14B
  does not help, so the frontier gap is not parameter count in this range. (The
  earlier "+0.013 base" figure in this file was fold 0 ONLY; superseded.) A 32B
  probe is a poor bet against a flat-to-declining trend, so **no further
  ORPO/GRPO work is justified on this benchmark.** Recommend the base-model
  in-context check (~1 GPU-hour, no training) as the gate before any future RL
  run.
  **An earlier full run (array 34201999) is RETRACTED:** `build_fold_dataset`
  showed prompt anchors as RAW toughness while the reward graded a
  [0,1]-normalized target (~5x mismatch), so the policy learned a units
  conversion (step-1 reward 0.28 climbing to ~0.9, pred_cv 0.207 -> 0.321, rho
  +0.053). Fixed in 597bdee; the corrected run scores no better, so the bug was
  not what held it back. `calibration_pilot.py` was never affected (anchors and
  labels both raw, scored by rank), so its +0.27 stands.
  **Infra notes, all validated:** base Qwen follows the `<answer>` contract
  134/134 with no adapter, so **no SFT warm-start is needed**; `GENBATCH=8`
  (`--generation-batch-size`) is required or V100 SDPA OOMs in the rollout
  prefill (sm_70 has no FlashAttention, so the math backend materializes the
  full LxL matrix); `eval.sbatch` resolves the final adapter and falls back to
  the newest epoch checkpoint, with `ADAPTER_MODE=epoch1` for uniform partial
  training. Five earlier failures and their fixes are in `TRAINING.md`.
- **No SFT or ORPO training has been run.**
- **Stacking the representations gains NOTHING (`ensemble_stack.py`): RUN.**
  Unweighted rank-average ensembles (no fitted weights -> no leakage) of the
  species-mean family-CV out-of-fold predictions. Control first: this scoring
  path reproduces species_model.py's published numbers (esm +0.328 vs +0.331,
  comp_masp +0.258 vs +0.265, tools_masp +0.262 vs +0.265). No ensemble beats
  its best member on any target: toughness esm +0.328 -> esm+comp +0.329
  (+0.001), strain comp +0.257 -> esm+comp +0.253 (-0.004), strength esm +0.140
  -> +0.139, E ~0 throughout; adding tools_masp_gbm makes it worse (-0.014).
  **Reading: ESM-2 subsumes composition and tool features** -- their errors are
  correlated, so the toughness signal is low-dimensional (likely the
  MaSp2/proline/poly-A axis that tracks clade). Numbers in
  `ensemble_results.json`.
- **ESM pooling choice does NOT matter (`embed_pooling.py`): RUN.** Tested 7
  per-individual aggregations of the SAME ESM-2 35M embeddings (a different view
  of one representation, not another correlated feature family), scored through
  `species_model.run` so the RidgeCV/group-fold/permutation protocol is
  identical. Embeddings were rebuilt from scratch here
  (`esm_masp_esm2_t12_35M_UR50D.npz`, gitignored, ~8 min on 4 CPUs) and the
  control reproduces the published number exactly: `esm_lenwmean` toughness
  +0.33 [+0.19,+0.43], partial +0.29 vs committed +0.331/+0.291.

  | pooling | toughness (partial) | strain (partial) |
  |---|---|---|
  | lenwmean (baseline) | **+0.33 (+0.29)** | +0.22 (+0.20) |
  | mean | +0.32 (+0.28) | +0.22 (+0.19) |
  | longest | +0.28 (+0.25) | +0.26 (+0.23) |
  | top2 | +0.29 (+0.26) | +0.26 (+0.22) |
  | maxpool | +0.28 (+0.23) | +0.20 (+0.17) |
  | meanmax | +0.29 (+0.24) | +0.20 (+0.18) |
  | bytype (MaSp1 (+) MaSp2) | +0.10 (+0.04) | +0.08 (+0.01) |

  Family-wise null (95th of max rho over all 28 cells, 50 perms): +0.206.
  **The existing length-weighted mean is already the best pooling for
  toughness, and no variant reliably improves anything.** Two informative
  details: `longest`-only is WORSE than averaging on toughness (+0.28 vs +0.33),
  so pooling across all MaSp sequences adds signal rather than diluting the
  dominant spidroin (the hypothesis that motivated this test -- refuted); and
  `bytype` collapses, so splitting MaSp1 from MaSp2 hurts (many individuals lack
  one type -> zero block, and the dimension doubles). Strain's nominal
  `longest`/`top2` edge (+0.26 vs +0.22) has fully overlapping CIs and is the
  best of 28 cells, so it is not claimable. Numbers in
  `embed_pooling_results_family.json`.
- **Weak-label distillation from the per-chain set adds NOTHING
  (`weak_label_distill.py`): RUN.** The last lever that adds DATA rather than
  re-slicing the 270 individuals. Fit ESM-2 35M -> d1 per-chain property on the
  1,726 weakly-labelled sequences, apply those heads to every MaSp sequence of
  each measured individual, pool (length-weighted mean / max / min) and use as
  features. The weak heads learn d1 well (5-fold CV on d1: strength +0.593,
  log10_toughness **+0.959**) -- the latter itself re-confirming that d1
  per-chain toughness is ~entirely chain length.

  | features | toughness (partial) | strain (partial) | strength | E |
  |---|---|---|---|---|
  | weak_only | +0.14 (**-0.04**) | +0.18 (+0.11) | +0.05 (-0.03) | -0.05 |
  | esm (control) | +0.33 (+0.29) | +0.22 (+0.20) | +0.13 (+0.11) | +0.08 |
  | esm+weak | +0.34 (+0.30) | +0.23 (+0.20) | +0.13 (+0.10) | +0.08 |

  Family-wise null (95th of max rho, 50 perms): +0.195. **`weak_only` scores
  pooled +0.28 on toughness but within-fold +0.14 and partial -0.04**, i.e. the
  distilled feature is a sampling-effort/length proxy -- the very shortcut the
  benchmark controls for -- not transferable chemistry. esm+weak moves +0.33 ->
  +0.34 (partial +0.29 -> +0.30), inside the noise. Numbers in
  `weak_distill_results_family.json`; d1 embedding cache gitignored.
- **Open-model scale curve is FLAT (base-model in-context probe, all 270):**
  7B +0.102 [-0.052,+0.243], 14B +0.072 [-0.083,+0.216], **32B +0.099
  [-0.029,+0.226] (partial +0.052, pred_cv 0.373)** -- every CI spans 0. So 4.5x
  the parameters buys nothing and the gap to calibrated GPT-5.5 (+0.27) is a
  capability gap, not a parameter-count one. 32B's pred_cv 0.373 is the closest
  any open model gets to the 0.48 label CV: it spreads predictions better while
  ranking no better. (32B needed fp16 sharding over 3 V100S; no bitsandbytes in
  the env.) Recorded in `student_grpo_results.json`.
- **Variance decomposition now REPRODUCIBLE (`benchmark_ceiling.py --labels
  both`): the earlier hand-run table in this file was partly WRONG and the "E"
  finding it supported is RETRACTED.** The TODO is done: the module takes
  `--labels {raw,species_mean,both}` and writes both blocks to
  `benchmark_ceiling_results.json`. Between-group share of rank variance:

  | level | labels, population | strength | toughness | E | strain |
  |---|---|---|---|---|---|
  | family | raw, 391 SSDB | 0.09 | 0.20 | 0.07 | 0.26 |
  | family | species-mean, 391 SSDB | 0.11 | 0.22 | 0.08 | 0.30 |
  | family | species-mean, 270 benchmark | 0.16 | 0.28 | **0.11** | 0.33 |
  | genus | species-mean, 270 benchmark | 0.51 | 0.60 | 0.44 | 0.63 |

  Label CV on the 270 (reproduces exactly): 0.41 / 0.48 / 0.56 / 0.32.
  **Corrections to the previous note:** it gave E a family share of 0.25 and a
  genus share of 0.59; the real values on that same 270-row frame are **0.11 and
  0.44**. So the "live observation" that *E has real between-family variance yet
  every representation scores ~0, therefore E is not MaSp-encoded* **does not
  hold** -- E has the second-smallest family share of the four, so scoring ~0 on
  it is the ordinary explanation (nothing there to predict), exactly as for
  strength. Strain does still have the largest family share (0.33) without the
  largest rho, so the under-modelled-strain observation stands. Two further
  facts worth keeping: the share depends on BOTH the label definition and the
  population (391 SSDB samples vs the 270 benchmark rows), so any quoted figure
  must name both; and under species-mean labels the **species-level oracle is
  degenerate** (LOO mean of a species' members IS the label, rho = 1.00 by
  construction), so only the genus oracle is informative there (+0.41 toughness).
  A fresh SSDB pull gives 391 rows, not the 393 in the older committed JSON;
  oracle values move by <= 0.03.
- **The toughness signal is in the REPEAT FLANK, not the terminal domain
  (`domain_split.py`): RUN. First positive result that is mechanistic rather than
  phylogenetic.** Every SSDB record is a spidroin NTD or CTD plus flanking repeat, so the
  published +0.33 was ambiguous between a clade marker (terminal domains are the standard
  spidroin phylogeny markers) and sequence chemistry (poly-A and GPGXX live in the flank).
  The cut needs no alignment: the FASTA header labels each record's terminus and the domains
  have canonical lengths, so it is a fixed offset from the labelled end -- no fitting, no
  labels. It self-validates by motif coverage, **0.000 on the domain side vs 0.183 on the
  flank** (median flank 279 aa). All variants share ONE base block built from the full MaSp
  pool, so only the represented sequence differs. ESM-2 35M, family CV, species-mean labels,
  270 individuals / 26 families, family-wise null **+0.220**:

  | representation | toughness (partial) | p | strain (partial) | p |
  |---|---|---|---|---|
  | whole record (control) | +0.32 (+0.33) | 0.02 | +0.24 (+0.24) | 0.06 |
  | terminal domain only | +0.20 (+0.20) | 0.14 | +0.14 (+0.13) | 0.61 |
  | **repeat flank only** | **+0.30 (+0.31)** | **0.02** | **+0.26 (+0.25)** | **0.02** |

  Control reproduces the committed +0.331. **The flank alone clears the null on both
  properties; the domain alone clears it on neither.** Deleting the terminal domain costs
  almost nothing on toughness and IMPROVES strain (p 0.06 -> 0.02). Composition agrees:
  comp_domain scores -0.05 on strain.
  **Cut-length sweep (`--sensitivity 80,100,160,200`), toughness:** flank +0.32/+0.31/+0.30/
  +0.23/+0.24 vs domain +0.07/+0.08/+0.20/+0.17/+0.20 at NTD 80/100/130/160/200. Two things
  hold at every cut: the flank alone reproduces the whole-record result and the domain alone
  never reaches the null. At the two tightest cuts, where the domain window is provably
  motif-free, the domain carries almost nothing; as the window widens its score rises and so
  does its repeat-motif coverage (0.000 -> 0.036), i.e. apparent domain signal at the
  canonical cut is the window reaching into repeat. So the primary table is CONSERVATIVE
  toward the domain.
  **NOT claimable:** that the flank beats the domain -- CIs overlap at the primary cut (+0.30
  [+0.15,+0.40] vs +0.20 [+0.06,+0.32]) and domain length is confounded with how much
  sequence the domain side gets. The supported claim is one-sided: the terminal domain is
  dispensable, the repeat flank carries the signal.
  **Analysis B (which terminus, 216 individuals with both): UNRESOLVED.** 20 families lift
  the null to +0.269 and only the whole-record control clears it; CTD nominally ahead on
  toughness (+0.23 vs +0.12), NTD on strain (+0.20 vs +0.07).
  Numbers in `domain_split_results.json`; embedding cache and per-analysis outputs
  gitignored. **Infra:** `silk_regressor.esm_embeddings` is all-or-nothing, so
  `domain_split.ensure_embeddings` embeds only the missing sequences and merges them back --
  without it the five cut lengths re-embed the whole growing set once each (~27k embeddings
  instead of one 8,508 pass).
  **Written into the paper:** new section 7.3 (both tables), the abstract, section 2.1 (which
  now points forward instead of calling the input a likely clade marker), the section 6.2
  between-clade paragraph (variance structure vs sequence carrier), and the terminal-domain
  limitation bullet, which previously said this could not be tested here.

- **Benchmark write-up: DRAFTED.** `BENCHMARK.md` (repo root) is a working
  draft of the benchmark paper: abstract, motivation, data + SSDB
  species-mean denoising + the retracted-`pre_*` hygiene note, the
  family-held-out evaluation protocol, predictors, and results (n_seqs
  shortcut, the data ceiling, the species-mean regressor main table, and
  the LLM-reasoning negative result), plus discussion, limitations and a
  reproducibility section. Numbers are copied from the committed result
  JSONs; marked DRAFT. Three figures (`figures/fig{1,2,3}_*.png`) are
  regenerated by `python3 make_figures.py` from committed aggregate JSONs
  (`benchmark_ceiling_results.json`, `llm_species_scores_2sample.json`, the
  `species_model_results_family_spmean_*` files) with the dataviz skill's
  CVD-checked palette — no dataset or API key needed. `make_figures.py`
  needs matplotlib (optional; not a hard dep) and has a `--self-test`; it is
  a rendering utility, kept out of the standard regression loop.
  **Typeset paper: BUILT.** `./build_pdf.sh` turns `BENCHMARK.md` into
  `BENCHMARK.tex` (LaTeX source) and `BENCHMARK.pdf` (8 pp.) via pandoc +
  pdflatex (needs a texlive toolchain; no network/API key). `BENCHMARK.md`
  is the source of record; `.tex`/`.pdf` are committed build outputs — edit
  the Markdown and rerun the script to regenerate. LaTeX aux files are
  gitignored.

- **Scoping: more families via SRA/TSA assembly is NOT possible
  (`ssdb_coverage.py`, `SCOPING_more_families.md`): DONE, negative.** Pulled the
  SSDB public API (`api/{mechanical_properties,organisms,individuals}`, no key,
  25/page). A family can enter a supervised benchmark only with BOTH a sequence
  and a measured label, and **SSDB has measured dragline for exactly 27
  families**; the benchmark already has 26. So sequencing all 121
  measured-but-unsequenced individuals buys **+1 family** (Linyphiidae, 2
  individuals), +52 genera (111 -> 163), +121 individuals (270 -> 391, +45%) --
  and 71 of the 121 are Araneidae, the already-dominant clade, so it deepens the
  imbalance. **The family ceiling is set by the MEASUREMENT side, so no amount of
  assembly moves it past 27.** Conversely SSDB holds organism records for 76
  families: **49 families have sequence records and no measured silk at all**, so
  the label side is ~3x poorer than the sequence side and the binding constraint
  is fiber tensile testing, not bioinformatics -- a collaborator ask, not a
  pipeline. Caveats: `ncbi_url` is a taxonomy-browser link, NOT a sequence
  accession, so sequence availability for those 49 is unverified (and moot while
  they have no labels); and no packaged HF dataset reaches further
  (`lamm-mit/silkome-masp` is 1,033 MaSp sequences across only 17 families, a
  subset). Numbers in `ssdb_coverage.json`; options and recommendation in
  `SCOPING_more_families.md`.

- **Benchmark EXTENDED from SSDB's public FASTA (`extended_benchmark.py`): RUN.
  It works, adds no families, and exposes a duplication caveat in the headline
  number.** SSDB's API serves no sequences, but its About page publishes a bulk
  FASTA (`spider-silkome-database.v1.prot.fasta`, on the allowlisted
  `*.amazonaws.com`), so NO assembly is needed. Established before using it:
  11,155 records / 74 families; the header's second field is **NOT an NCBI
  taxid** (intersects SSDB organism taxids in 1 of 1,522 and the HF `ncbi`
  column in 0) so the join is on genus+species, which matches 189/189 HF
  species; **all 1,192 benchmark MaSp sequences appear verbatim**, and every
  individual's HF set is identical to (75) or a strict subset of (158) its
  species pool, never a superset -- the FASTA is the species pool and HF is a
  per-individual subset. **Every record is an NTD or a CTD** (5,879/5,276): the
  benchmark predicts from terminal domains plus flanking repeat (73% still hold
  poly-A, 68% GPGXX), never from full spidroins -- and terminal domains are the
  standard spidroin phylogeny markers, which independently explains why the
  signal is between-clade. Coverage: MaSp pools alone reach 330 individuals but
  only **18** families, so `masp_sequences`'s fallback to all spidroins is what
  keeps all **27** measured families (372 individuals).

  | config | n | fam | toughness (partial) | strain (partial) |
  |---|---|---|---|---|
  | per-individual (published protocol) | 270 | 26 | +0.32 (+0.33) | +0.24 (+0.24) |
  | per-individual, 1 row/species | 224 | 26 | +0.24 (+0.25) | +0.20 (+0.21) |
  | species pools | 270 | 26 | **+0.35 (+0.32)** | **+0.31 (+0.29)** |
  | species pools, 1 row/species | 224 | 26 | +0.28 (+0.25) | +0.24 (+0.21) |
  | species pools, extended | 372 | 27 | +0.18 (+0.17) | +0.12 (+0.09) |
  | species pools, extended, 1 row/species | 258 | 27 | +0.23 (+0.20) | +0.23 (+0.21) |

  Control first: per-individual on the 270 reproduces the committed +0.331 as
  +0.32 [+0.18,+0.43]. Readings: (1) the extension reaches 372 individuals / 258
  species / 27 families, but **does not improve the result** -- like-for-like
  (one row per species) toughness +0.28 -> +0.23 and strain +0.24 -> +0.23,
  lower but with overlapping CIs and both still family-wise significant; only
  Linyphiidae is added, exactly as `ssdb_coverage.py` predicted, so family-level
  power is untouched. (2) **Species pooling BEATS per-individual sequences**
  (+0.32 -> +0.35; deduped +0.24 -> +0.28), the same direction as
  `embed_pooling.py`'s averaging-beats-longest finding. (3) **CAVEAT FOR THE
  PAPER: same-species row duplication inflates within-fold rho.** Deduplicating
  to one individual per species takes the published protocol from +0.32 to
  **+0.24 [+0.09,+0.37]** (still p=0.02), so the conservative per-species
  toughness number is ~+0.25, not +0.33. Strength and E stay ~0 throughout.
  Numbers in `extended_benchmark_results.json`; caches gitignored.
  **Written into the paper (per the user's call, BOTH numbers are reported):**
  new sections 7.1 (one-row-per-species robustness, both figures side by side)
  and 7.2 (the extension and why it does not improve anything), the abstract,
  and three limitations bullets (power -- corrected, since the earlier draft
  wrongly called SRA/TSA assembly the route to more families; repeated-species
  inflation; terminal-domains-not-whole-spidroins). Also corrected in the paper:
  section 2.2 claimed the extra SSDB samples have "no sequences we can use"
  (false -- species-level sequences exist in the FASTA), the rank-reward
  limitation is now ruled out analytically rather than left open, and the
  open-model scale bullet includes 32B. `BENCHMARK.pdf` rebuilt (13 pp.).

**Immediate next step:** the benchmark's two findings now both stand, and the
LLM-reasoning side is closed off by training as well as by prompting.
(1) POSITIVE: MaSp sequence -> toughness generalizes across held-out families on
SSDB species-mean labels -- ESM-2 35M +0.33, composition/tools ~+0.26, all
family-wise significant; strain (composition +0.27) second; strength and E have
no between-family signal. This signal is carried by the REPEAT FLANK, not the
conserved terminal domain (`domain_split.py`): stripping the domain leaves
toughness +0.30 and lifts strain to +0.26 (p=0.02), while the domain alone never
reaches the null at any cut length -- so the result is not an artifact of
predicting from a phylogeny marker. (2) NEGATIVE: no LLM route reaches that bar. Prompted
GPT-5.5 traces <= ~+0.20; in-context calibration reaches +0.27 (the regressor
bar, not past it); and a GRPO-trained 7B student reaches +0.024, failing to beat
a constant predictor even on its training prompts. With a family-held-out
ceiling near +0.26 and only 26 families, the signal is too weak to RL against,
so further ORPO/GRPO work is not justified: reward redesign provably will not
help, open bases up to 14B score +0.07-0.10 in context with CIs spanning 0, and
the trained student does not beat its own untrained base (see the GRPO bullet). The deliverable is the benchmark
paper (`BENCHMARK.md`): embeddings vs tools vs composition vs LLM reasoning
(prompted, calibrated, and trained) vs the n_seqs/taxonomy shortcuts, under
family-held-out CV with the ceiling analysis and the species-mean denoising.
More families is NOT available by sequencing: SSDB has measured dragline for
exactly 27 families and the benchmark has 26, so the binding constraint is fiber
tensile testing, not bioinformatics (see the scoping and extension bullets).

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
for f in grounding_checker orpo_pair_construction staged_grpo_rewards bio_tools trace_generation silk_regressor silk_tool_model fiber_label_eval species_model llm_species_eval species_trace_generation trace_gain_test benchmark_ceiling ssdb_labels calibration_pilot toughness_reward build_training_data train_student eval_student domain_split; do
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
