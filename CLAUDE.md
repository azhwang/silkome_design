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
  toughness is ~entirely chain length. Details in README.md.
- **Stage 4 (staged GRPO reward): SCAFFOLDED, not runnable yet.**
  `staged_grpo_rewards.py`'s reward functions are tested on synthetic
  examples. `call_prm_judge()` is an unimplemented stub — needed for Stage
  3 of the reward schedule (not to be confused with pipeline Stage 3/ORPO;
  the staged reward schedule's own stages 1-4 are internal to that file).
- **Thesis Aim 2 (self-assembling peptide networks): STARTED.**
  `aim2_peptide_networks/` holds the evaluation floor and dataset
  feasibility check — see that directory's README. Three dependency-free
    modules build the floor, all self-checking: `dataset_schema.py` (canonical records with
  mandatory measurement conditions + a heterogeneity audit that returns a
  go/marginal/no-go verdict on holdout feasibility), `identity_holdout.py`
  (identity-based partition with a verified no-leakage guarantee), and
  `baselines.py` (reports that refuse a bare score, plus a
  constant-guess audit that generalises the C.6 finding).
  **Real data is now wired in for link 2 only (aggregation propensity).**
  `ap_dataset.py` + `ap_model.py` run against 62,159 peptides (length 5-10)
  with coarse-grained AP labels from
  `github.com/Zihan-Liu-00/DL_for_Peptide` (Liu et al., Brief. Bioinform.
  2023). Ridge on 29 `bio_tools` descriptors reaches Spearman 0.910 on a
  random split and 0.907 on an identity split, beating the trivial and
  single-covariate baselines on both MAE and rho, with the correctness
  criterion passing the constant-guess audit (75% vs 42%). Two structural
  findings: all 10,450 pentapeptides form a *single* identity cluster at
  threshold 0.6 (combinatorial percolation) while lengths 6-10 are
  near-singletons; and because of that the identity split holds out zero
  length-5 peptides, so the two splits are not comparable (the module
  prints this warning itself). **The AP label is simulation output, not
  measurement** - it is the chain's intermediate, not the modulus.
  **Experimental data is now wired in for the gelation + morphology nodes.**
  `xu2023_gelation.py` loads Xu et al., Nat. Commun. 14, 3880 (2023)
  Supplementary Data 7: 165 synthesised tetrapeptides with observed state
  (60.6% gel), TEM morphology and the authors' APH/APHC ranks. Results
  (identity-grouped 5-fold OOF, logistic on the same 29 descriptors):
  gelation AUC 0.703 / balanced 0.680; fibrous morphology AUC 0.568 /
  balanced 0.544; majority baseline 0.500 on both. The informative
  contrast with the AP result above: descriptors reproduce the
  *simulator's* output almost perfectly (rho 0.910) but predict the
  *experiment* only modestly, so the coarse-grained step is not redundant
  with cheap descriptors where it matters.
  **Critical data trap found: `concentration_mM` is label-determined.**
  The protocol escalates 30 -> 60 -> 90 -> 120 mM until gelation, so every
  non-gel sits at 120 mM and "concentration < 120 => gel" holds 82/82 with
  zero false positives (89.1% accuracy vs 60.6% majority). Feeding it to
  the model lifts AUC 0.703 -> 0.902 while learning nothing.
  `protocol_escalation_report()` detects this generically (tests for
  one-sided precision, not high accuracy); escalation is standard in the
  gelation literature, so expect it in any compiled corpus. This qualifies
  `dataset_schema.py`'s treatment of concentration as a covariate - right
  for an independently set concentration, wrong for an escalated one.
  The authors' APHC baseline scores higher (AUC 0.926) but is NOT a fair
  comparator: the 165 peptides were selected by that very score.
  **A third corpus is wired in: literature-mined phase data.**
  `peptideminer_phases.py` loads `lamm-mit/PeptideMiner`'s
  `phase_data_clean.csv` (Yang et al., arXiv:2411.05421): 1,017 observations
  with peptide, terminal chemistry, concentration, pH, temperature,
  incubation and phase (hydrogel 219, fiber 96, none 407, ...). It produced
  the project's sharpest leakage result: **1,017 rows but only 119 unique
  sequences**, which at identity 0.6 form 23 clusters with the largest
  holding 90 (76%). Row-level folds inflate AUC by +0.209 (hydrogel) and
  +0.357 (fiber) over identity-grouped folds - and for fiber the grouped
  AUC is exactly 0.500, i.e. the row-level 0.857 was entirely sequence
  memorisation. Contrast Finding 6 on the Xu data, where grouping cost only
  0.016 AUC: near-duplicate structure is cheap when a corpus samples
  sequence space sparsely and ruinous when it re-measures few sequences
  many times, and only the cluster count distinguishes the two.
  Also: `protocol_escalation_report()` reports precision 0.272 here and
  does NOT flag concentration, versus 1.000 on Xu - it separates a genuine
  experimental variable from a label proxy without being told which is which.
  **MODULUS DATA IS NOW IN HAND (Simpson 2025) - see the block at the end
  of this Aim 2 section.** The dead ends below are kept because they are
  still dead, with ONE correction: Simpson 2025 was reachable all along via
  Europe PMC. Excerpt-level mining remains ruled out
  (`mechanics_extraction.py`). Specific dead ends, so they are not
  re-chased:
  Simpson et al. 2025 (doi 10.1002/adma.202415031, the proposal's ref 18)
  is RESOLVED - see the Simpson block below; Wiley and PMC do block us, but
  the paper is CC-BY and Europe PMC mirrors its supplementary files on an
  allowlisted host, which is the general lesson: "the publisher blocks us"
  is not "the data is unreachable"; the Buehler group's
  arXiv:2505.08850 computes Young's modulus for all 400 dipeptides and all
  8,000 tripeptides but its cited repo `lamm-mit/PeptideModulus` 404s on
  every branch (re-checked via `add_repo` on 2026-12-18: still not found,
  so it was never made public - ask the authors rather than re-probing); Leeds 10.5518/975 and Montazeri et al. are on blocked
  hosts; Zenodo/figshare searches return only single-system studies.
  Getting MORE modulus data (beyond Simpson's 32 compounds) is the
  remaining constraint on Aim 2.
  Checked and ruled out: Zenodo record 14791268 is the *PeptideMiner*
  paper, not the modulus one - its `phase_data_clean.csv` is MD5-identical
  (3c02db78...) to the copy already in `data/`, and Zenodo carries no
  record for the modulus work. Do not re-fetch it.
  **That route was then tested, and it is CLOSED at the excerpt level.**
  That record's `trainset.jsonl` / `testset.jsonl` are the GPT fine-tuning
  corpus: 75 excerpts of real source papers whose extraction schema targets
  phase and conditions ONLY, while the text mentions "modulus" 41 times and
  "rheolog" 37. `mechanics_extraction.py` tests whether that gap is
  harvestable: a dependency-free extractor (property type, value, unit ->
  Pa, co-located conditions) plus a yield audit, where a hit counts as
  *attachable* only with a named property type, an absolute unit-bearing
  value, a single-system (not literature-range) value, and a peptide
  concentration. Result: 25 of 75 excerpts mention mechanics and **0 yield
  an attachable record** (71 hits, 6 absolute values). The binding failure
  is not the value but the conditions - these are excerpts, so the methods
  paragraph is usually not adjacent to the results prose. Widening the
  condition window 400 -> 3,000 chars moved the count 1 -> 2 only, so it is
  not a window-size problem. Full texts are needed, which is materially
  more work than widening a field list. The 16 absolute pressure tokens
  across 75 papers (8 Pa, 7 kPa, 1 mPa) calibrate the ceiling: a few
  hundred records implies a corpus of order 1,000 papers.
  **Three extraction traps, found only by hand-reading the hits.** The
  first version reported 1 attachable record and a MARGINAL verdict;
  reading all ten absolute-value hits individually reversed it to 0 and
  NO-GO - C.6 restated in a new place. (a) The single "success" read
  "30 mM Cu2+" as the peptide concentration when it is the *copper*
  concentration: it passed every structural check while describing the
  wrong variable. (b) "frequency sweeps were recorded using a controlled
  stress of 2.00 Pa" is a rheometer setting, and is the most harvestable
  false positive precisely because it sits in the methods paragraph
  surrounded by the real conditions an extractor looks for. (c) Bounds and
  time courses ("up to 29 kPa"; 697 Pa -> 146 kPa after 20 h aging) are not
  point measurements. Each now has a named value kind and a pinned
  regression test. Also: a yield stress ("gel-to-sol transition was
  observed at 50 Pa") is a different physical quantity in the same units.
  **OCR destroys the notation that carries the signal.** `G0` occurs 32
  times against 15 for a true `G'`, and `G00` 10 against 12 for `G''`; 18
  of 71 hits are reachable *only* via the zero-OCR spellings, so keying on
  the prime characters - the obvious choice - silently drops a quarter of
  the mentions. The module reports the ratio rather than rewriting the
  text, because `dG0` is a standard free energy (guarded and tested).
  Flattened superscripts are refused, not parsed: "10^3-10^6 Pa" OCRs to
  "103-106 Pa", which reads as a plausible range and is wrong by four
  orders of magnitude.
  **A FOURTH CORPUS, AND THE FIRST WITH A MODULUS: Simpson et al. 2025.**
  `simpson2025_moduli.py` loads Table S1 of Adv. Mater. 37, 2415031 (2025)
  (doi 10.1002/adma.202415031, PMC11854865): G' and G'' as **log10(Pa)** for
  35 gelators at 2.5/5/10 mg/mL, 96 measurements. Fetched from
  `www.ebi.ac.uk/europepmc/.../PMC11854865/supplementaryFiles` (CC-BY), NOT
  from Wiley or PMC. The SI is a .docx; `offline/extract_simpson_tables.py`
  pulls the tables out with the stdlib.
  **Structure assignment.** Table S1 gives SMILES, not sequences, while this
  directory is sequence-keyed. `VERIFIED_STRUCTURES` is a checked-in table
  derived ONCE offline with RDKit (`offline/derive_simpson_structures.py`,
  kept out of the regression loop; the module itself stays dependency-free
  apart from numpy). Method: walk the backbone, cut each side chain at its
  alpha carbon, match against reference amino acids cut by the SAME code,
  and require every heavy atom to be accounted for exactly once - which is
  how 3 non-peptides surfaced (compound 6 is a stilbene bolaamphiphile with
  one Phe per end; 34 and 35 are benzylidene-protected carbohydrates, 34
  with no amino acid at all). They are excluded by name AND reason, leaving
  87 measurements over 32 linear peptides.
  **The bug that nearly poisoned the corpus.** A bare side-chain fragment
  loses its attachment point, so valine's isopropyl and proline's propyl
  both canonicalise to "CCC". Every V was silently relabelled P
  (`2NapVVV` -> `2NapPPP`). Nothing in the aggregate looked wrong: 32/35
  decomposed cleanly with all atoms accounted for either way. It was caught
  only by comparing against the 8 compound names the SI's synthesis section
  happens to give. Including the alpha carbon and backbone N in the fragment
  fixes it; `verify_against_si_names()` runs that comparison in the
  self-check, and an assert fails if any proline reappears. If you touch the
  extraction, re-run that check - C.6 again, third time.
  **Finding 13: the sequence is not the variable, the cap is.** The 32
  peptides carry only 21 distinct sequences, because 8 are `FF` with
  different N-caps. Their moduli differ by up to 9x at one concentration
  (`VG` 18x, `FV` 10x). Median within-sequence G' spread is 0.43 log10 (3x)
  = **17% of the entire corpus range**, which is a measured error floor for
  any sequence-only model here.
  **Finding 14: grouped properly, 48 descriptors lose to concentration
  alone.** Out-of-fold ridge, baselines scored out-of-fold on the SAME folds
  (an in-sample baseline against an out-of-fold model is not a comparison -
  and here the unfairness ran against the model, the direction that HIDES a
  failure): row-level folds rho 0.709, by compound 0.297, by identity
  cluster (13 clusters) 0.252, against concentration-only 0.554 / 0.578 /
  0.595 and better MAE on every correct grouping. So (a) row-level folds
  inflate rho by **+0.41**, the third corpus to show this after
  peptideminer's +0.357 AUC, because 3 concentrations of one compound are
  repeated measures; and (b) **one feature beats 48** under every honest
  grouping. The silk C.6 outcome, on the one corpus that has a modulus.
  **Finding 15: the cap carries signal a one-hot cannot learn.** Adding the
  cap makes it worse (rho 0.566 -> 0.297), because there are 17 distinct
  N-caps across 32 compounds: a held-out compound's cap is usually in no
  training row, so the column is all-zero where it is fitted. The cap needs
  CHEMICAL descriptors (ring count, halogen, logP, conjugation), not an
  identity one-hot. **Finding 16 ran that experiment and corrects this one.**
  **Finding 16: cap descriptors beat the one-hot and STILL lose to
  concentration alone.** `CAP_DESCRIPTORS` adds 8 chemical descriptors per cap
  (aromatic rings, largest fused aromatic system, halogens, cLogP, TPSA, HBD,
  HBA, heavy atoms), computed once offline with RDKit
  (`offline/derive_cap_descriptors.py`) and checked in like
  `VERIFIED_STRUCTURES`. Two methodology fixes were needed first, and EACH
  CHANGED THE ANSWER - read this before trusting any number from this corpus:
  (a) the ridge penalty must be chosen inside the training folds. At fixed
  alpha=1 the cap-descriptor model scores rho 0.434; at alpha=100, 0.569.
  Quoting either is selecting a hyperparameter on the test set.
  `out_of_fold_ridge_nested()` now picks alpha by an inner grouped split of
  each outer fold's TRAINING compounds only. (b) one fold seed is not enough
  on 32 compounds. With nested alpha and seed 0 the cap one-hot and cap
  descriptors scored 0.499 vs 0.496 - indistinguishable, implying Finding 15
  was simply wrong; over 12 seeds they separate to 0.415 vs 0.501. Either
  single run gives a wrong conclusion, in OPPOSITE directions. Hence
  `cap_representation_report()` is paired over 12 seeds, not one.
  Results (12 seeds, folds by compound, nested alpha; rho, MAE, MAE wins vs
  concentration-only): concentration only +0.562+-0.020 / 0.338+-0.006
  (baseline); sequence+conc +0.561+-0.080 / 0.371, 0/12; +cap one-hot
  +0.415+-0.076 / 0.438, 0/12; +cap descriptors +0.501+-0.089 / 0.401, 0/12;
  conc+cap descriptors +0.520+-0.048 / 0.411, 0/12; cap descriptors with NO
  concentration **-0.210**+-0.078 / 0.465, 0/12.
  So: Finding 15's diagnosis HOLDS (descriptors beat the one-hot by ~0.09 rho)
  but its prescription FAILS (nothing beats concentration alone, 0/12 on every
  feature set). The cap carries no independent signal these descriptors can
  see - rho -0.210 without concentration means all the apparent cap signal was
  concentration. Concentration is also the most STABLE (rho sd 0.020 vs
  0.076-0.089), i.e. the others are fitting noise.
  The resolution limit is NOT the explanation: 17 caps collapse to 12 distinct
  descriptor vectors (whole-molecule descriptors cannot see regiochemistry,
  which this library varies), but compounds sharing both a sequence and a cap
  vector differ in G' by a median of only 0.14 log10 (1.4x) against the 0.43
  sequence-only floor. `cap_descriptor_collapse()` and `cap_isomer_spread()`
  report this. The features fail because what they measure is not what sets
  the modulus, not for want of resolution.
  Sharp statement: Finding 13 proves the cap matters physically (9-18x swings
  at fixed sequence and concentration) and NO cap representation tried here
  recovers any of it. Whether a better one exists (stacking-interface
  geometry, a learned embedding) is open; whether cheap whole-molecule
  chemistry reaches it is now answered - no.
  **Finding 17: the corpus is NOT too small - the features really are wrong.**
  `power_check.py` (new module, in the regression loop) injects a cap effect of
  known size into synthetic labels and runs the IDENTICAL protocol (real
  features, grouping, folds, nested alpha, 12 seeds), with the injected signal
  built as a linear combination of the real cap descriptors so it is by
  construction learnable from what the model is handed.
  **Its first version got the answer wrong, in the direction that would have
  excused Finding 16**: it used the concentration-only residual (sd 0.423) as
  noise, which is mostly UNEXPLAINED SIGNAL (sequence + cap), not measurement
  error - injecting the effect under test as noise. The tell was in its own
  output: at effect 0, noise alone induced a within-sequence spread of 0.53
  log10, LARGER than the 0.43 observed. A synthetic corpus noisier than the
  real one is not conservative, it is invalid.
  Simpson reports per-measurement errors (mean 0.068 log10), so
  `variance_decomposition()` separates the components - inside a (sequence,
  concentration) group only the cap varies, so within-group variance estimates
  V(cap)+V(measurement) directly: V(unexplained by conc) 0.1768 (sd 0.421),
  V(within seq&conc) 0.0968 (sd 0.311, 29 dof), V(measurement) 0.0075 (sd
  0.087) => **V(cap) 0.0893 (sd 0.299)** and **V(sequence) 0.0800 (sd 0.283)**.
  Both models in the comparison lack sequence features, so sequence variation
  is genuine noise here and the cap effect is not: correct noise =
  sqrt(V_seq+V_meas) = **0.296**, effect to detect = **sd 0.299**.
  Result: **detected 12/12 seeds (100%), false positives 0/12 at effect 0**,
  and all three scenarios agree (optimistic ceiling, decomposed, and even the
  pessimistic floor). So the corpus IS adequately powered and **Finding 16 is a
  REAL negative** - more of this same data will not rescue these features.
  Trap worth keeping: the "induced spread" axis has a NOISE FLOOR (0.37 log10
  at effect 0), so it cannot be compared against the observed 0.43 as a
  threshold - that was the first version's second mistake. Read the effect-size
  axis, which shares the decomposition's scale.
  **Finding 18: stacking-interface features resolve every cap and STILL fail.**
  `STACKING_DESCRIPTORS` (offline/derive_stacking_descriptors.py, checked in
  like the others) gives 11 descriptors defined RELATIVE TO THE ATTACHMENT
  POINT - alpha-vs-beta attachment, nearest substituent's bond distance and
  in-plane angle, its radial distance, conjugated-surface atom count, in-plane
  long axis, out-of-plane RMS, tether bonds and rotatable bonds, Gasteiger
  charge at the anchor - from one seeded ETKDG conformer (fine: every geometric
  term is a property of the rigid aromatic surface; the flexible tether is
  described topologically). **All 17 caps are now distinct, up from 12**, so
  Finding 16's resolution objection is REMOVED.
  Two bugs fixed before any model saw them, both in exactly the regiochemistry
  the features exist for: (a) **Fmoc read as a benzene-sized face** - fluorene's
  two benzenes share no atoms (biaryl bridged by an sp3 C), so a fused-only
  merge gave long_axis 2.84 A; merging rings joined by a direct ring-ring bond
  gives 12 atoms / 6.89 A, and `stack_planarity_rms` now REPORTS planarity
  (0.01) rather than assuming it. (b) **1-Nap and 2-Nap were identical** -
  neither has a substituent so the whole substituent block is zero for both,
  while alpha-vs-beta attachment is the library's most-varied regiochemical
  choice (compounds 3 and 25, same sequence); `stack_anchor_alpha` fixes it.
  `stack_peri` is CONSTANT across all 17 caps and is dropped by
  `constant_stacking_descriptors()` - the steric-crowding idea is UNTESTED
  here, not refuted.
  Results (12 seeds, folds by compound, nested alpha; vs concentration-only
  +0.562/0.338): conc+stacking +0.553+-0.039 / 0.378, **0/12**;
  sequence+conc+stacking +0.461+-0.101 / 0.417, 0/12; conc+stacking+cap
  descriptors +0.511+-0.048 / 0.402, 0/12; stacking only (no conc) -0.200 /
  0.468, 0/12.
  The power check was RE-RUN on this block (`power_check.FEATURE_BLOCKS`, now
  block-agnostic) rather than assumed to inherit Finding 17's: 11 features
  detect an effect of the actual size in **12/12** seeds (decomposed noise),
  11/12 even under the pessimistic floor. Powered, and finds nothing.
  **So this is a second REAL negative, stronger than Finding 16**: the named
  limitation was removed and the answer did not move. Two independent cap
  representations (bulk chemistry, interface geometry), both powered, both
  empty, while Finding 13 shows the cap swinging G' 9-18x at fixed sequence and
  concentration.
  Caveat not to over-read: a cap-only model predicts identically for all 3
  concentrations of a compound, so it CANNOT order rows within a compound and
  its rho is bounded below regardless of merit - which is why `stacking only`
  (-0.200) and `cap descriptors only` (-0.210) coincide. Compare the MAE column
  against the baseline, not those two rhos against each other.
  **Finding 19: full text clears the excerpt blocker, but naive extraction
  overcounts 5x.** ROUTE CORRECTION, important: the Europe PMC REST endpoints
  (`PMC<id>/fullTextXML`, `PMC<id>/supplementaryFiles`) currently return HTTP
  **500** - including the exact `PMC11854865/supplementaryFiles` call that
  fetched Simpson days earlier, so it is an OUTAGE, not a changed path (path
  variants give 404). Use the **PMC Open Access S3 dataset**,
  `pmc-oa-opendata.s3.amazonaws.com` (allowlisted via `*.amazonaws.com`), laid
  out as per-article folders `PMC<id>.<version>/` with the JATS `.xml`, a plain
  `.txt`, the PDF AND the supplementary files. Proof it is the same content:
  `PMC11854865.1/ADMA-37-2415031-s001.docx` is 12,608,943 bytes, byte-identical
  to the SI in `data/`. 59/59 full texts fetched, 59 distinct md5s.
  Result: the unmodified extractor gave **27 attachable records from 59 full
  texts vs 0 from 75 excerpts** - so Finding 10's diagnosis (the blocker is
  condition adjacency, not the value) was RIGHT and full text is the fix.
  **But hand-reading all 27 left ~3 standing - C.6 for the fourth time.**
  Six failure modes, now guarded and pinned: (a) **the +- error term parsed as
  the value** ("5.7 +- 0.55 kPa" -> 550 Pa not 5700), 5 of the 27, a TENFOLD
  error that looks perfectly plausible and is Finding 11's `30 mM Cu2+` trap in
  new clothes -> `strip_error_terms()`; (b) several values with one system each
  -> `MULTI_SYSTEM`; (c) values SHARING ONE UNIT ("577.6, 905.0, and 33.4 Pa" -
  only the last parses, so the multi-value guard never fired) ->
  `shares_one_unit_across_values()`; (d) flattened table rows / review summary
  tables in the .txt rendition -> `looks_like_table_row()`; (e) window
  pollution (sentence says 0.8 % w/v, window supplied 1.0) -> in-sentence
  conditions now win; (f) impossible conditions (0.00397 mg/mL, 29.58 % w/v) ->
  `CONCENTRATION_BOUNDS`; plus order-of-magnitude-as-point ("on the order of
  10^3 Pa [38]" -> 103 Pa) -> `_ORDER_CUES`, and one measurement counted 3x
  (abstract/results/conclusion) -> `deduplicate_hits()`.
  Two label fixes: `_classify_property()` now takes the property named EARLIEST
  in the sentence, not first in the pattern list ("a storage modulus plateau of
  294 Pa, a G'/G'' ratio of ~10:1" was labelled loss_modulus); and
  `deduplicate_hits()` keys on the VALUE ALONE, since a restated measurement
  picks up a different subset of conditions and survived a conditions-aware
  key. **One pinned test was deliberately changed** with the first fix, with the
  reason written into the test.
  **Final yield: 5 records from 4 of 59 papers**, 5x below the naive 27.
  Projection: ~0.08 records/paper, so the 843 OA hits for this query imply
  **order 70 records**, not the ~400 the unguarded count implied. More than
  double Simpson's 32 and worth harvesting, but NOT a general sequence->modulus
  corpus on its own - and at this per-paper yield **supplementary tables are
  the better target than prose**, which is how Simpson succeeded; the S3 route
  serves those files too.
  **What it licenses.** 32 compounds / 21 sequences / 13 clusters is narrow
  and deep - close to the proposal's own fallback ("narrow to one peptide
  family, state the reduced generality"), not a general sequence->modulus
  dataset. Concentration here IS a legitimate covariate (fixed 2.5/5/10 grid,
  not escalated as in Xu), and the escalation confound cannot even be tested
  because every row is a gel - there is no negative class.
- **No training has been run.** No SFT, ORPO, or GRPO training has been
  executed. Everything above is data/reward pipeline scaffolding.

**Relation to the thesis proposal.** The three aims are: Aim 1 (FGF-receptor
binding, complete, manuscript under internal review), Aim 2 (peptide network
mechanics — `aim2_peptide_networks/`), and Aim 3 (silk molecule-to-fiber,
which the original pipeline in this repo serves). The agent/tooling layer
(`bio_tools.py`, `grounding_checker.py`, `trace_generation.py`) is shared
across Aims 2 and 3 — extend it in place rather than forking it per aim.

**Immediate next step (Aim 2):** BOTH cap-feature experiments are done and
both are real negatives, each with its own power check (Findings 16/17 for bulk
chemistry, Finding 18 for stacking geometry). Both resolve the caps, both are
powered to find an effect of the size that is present, both find nothing. So do
NOT build a third hand-built descriptor set: the remaining candidates
(co-facial overlap from a packing calculation, or a learned embedding that 32
compounds cannot fit) are materially more expensive, and the cheap-descriptor
route is now closed by evidence rather than by guess. Keep the two data
arguments separate: more Simpson-like data will NOT fix cap features, but more
data IS still needed for generality. On that second front: Simpson is
only 32 compounds / 21 sequences / 13 clusters. Excerpt mining is ruled out
(`mechanics_extraction.py`); full-text extraction reusing its four
attachability requirements is the transferable route. Still worth asking the
Buehler group directly for `lamm-mit/PeptideModulus`. Apply the open-access-mirror
lesson first: for any CC-BY paper, try the mirrors before recording a dead end.
Network note, corrected by use: `static-content.springer.com`, `zenodo.org` and
`www.ebi.ac.uk` ARE reachable, BUT the Europe PMC `fullTextXML` and
`supplementaryFiles` REST endpoints are currently 500-ing (see Finding 19) -
use `pmc-oa-opendata.s3.amazonaws.com` instead, which serves full text AND
supplementary files per article. PMC (`pmc.ncbi.nlm.nih.gov`) CAPTCHAs
automated requests, and the Wiley and Leeds hosts are off-allowlist.

**Immediate next step (Aim 3 / silk pipeline):** before scaling `orpo_trace_pool.py` further, make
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
for f in grounding_checker orpo_pair_construction staged_grpo_rewards bio_tools trace_generation; do
  python3 $f.py
done

# Same for Aim 2. These read third-party data files (gitignored); each module
# prints the exact curl command if its corpus is missing. Run with -I because
# the data lives in data/ and an interpreter would otherwise import from the
# current directory.
cd aim2_peptide_networks
for f in dataset_schema identity_holdout baselines ap_dataset ap_model \
         xu2023_gelation peptideminer_phases mechanics_extraction \
         simpson2025_moduli power_check; do
  python3 -I $f.py
done
# aim2_peptide_networks/offline/ is deliberately NOT in this loop: those
# scripts need RDKit and are run once by hand. See that directory's README.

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
