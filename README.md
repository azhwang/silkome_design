# Reasoning Pipeline Scaffold

Seven modules implementing the staged roadmap discussed for the silk
reasoning project (tool validation → warm traces → grounded-vs-shortcut
ORPO → staged multi-component GRPO):

## Real dataset

The real silkome dataset is `d5ma00154d1_suppl.csv` (2,177 MaSp sequences
with mechanical labels — sequence, force_vector, strength, toughness, and
normalized `strength_norm`/`toughness_norm` in `[0, 1]`),
supplementary data from the RSC paper at
https://pubs.rsc.org/ma/article/6/13/4267/896018. `d5ma00154d2_suppl.csv`
is the same 2,177 rows plus `Pred_Prop` and `pre_*` columns, which are
**a generative model's predicted fiber properties**, not measurements (an
earlier version of this README said the opposite; see "Fiber-level labels"
below). `ALL_SILK_SEQ.csv` (10,449
sequences, no mechanical properties) is the raw sequence pool from
[SilkomeGPT](https://github.com/lamm-mit/SilkomeGPT). All three are
gitignored (large, externally sourced — not ours to redistribute here);
place them in the repo root to run against real data.

**Label provenance.** `strength` tracks the peak of each row's
`force_vector` (r = 0.96) and `toughness` its area under the curve
(r = 0.996), so the labels are derived from force–extension curves —
consistent with simulated pulling rather than lab fiber tests (confirm
against the paper's methods before describing them as experimental).
Toughness is also almost entirely chain length (Spearman 0.97 with
length), which matters for any model that doesn't account for length.

## Baseline check: do the traces predict?

**Baselines: `silk_regressor.py`.** Ridge regressors on length,
composition, dipeptide, `bio_tools` and (optionally) mean-pooled ESM-2
features, evaluated out-of-fold with GroupKFold over 3-mer-similarity
clusters. It reports Spearman ρ and **partial ρ given length**, which asks
whether a predictor carries signal beyond chain length.
`python3 silk_regressor.py` with no arguments runs a synthetic self-test.
Real runs:

```bash
python3 silk_regressor.py --data-path d5ma00154d1_suppl.csv
python3 silk_regressor.py --data-path d5ma00154d1_suppl.csv --features "" \
    --esm-model esm2_t12_35M_UR50D --out silk_regressor_results_esm35M
python3 silk_regressor.py --data-path d5ma00154d1_suppl.csv --features "" \
    --esm-model esm2_t33_650M_UR50D --out silk_regressor_results_esm650M
```

ESM needs `torch` and `fair-esm`, plus network access to the weights. Two
design notes:
- Clustering is greedy (CD-HIT style), not single linkage. Spidroins share
  repeat blocks, so single linkage chained every synthetic sequence into a
  single cluster.
- The "best" feature set is chosen by partial ρ, not by raw ρ. Raw ρ would
  just pick whatever tracks length best.

With few clusters, grouped CV has a mean-shift artifact. A held-out
cluster's mean is missing from its training fold, which pushes predictions
away from the truth. On the 10-cluster synthetic set this gives length-only
a spurious −0.62 on strength. Check `n_clusters` in the output JSON before
reading small effects.

**Real results** (`d5ma00154d1_suppl.csv`: 1,726 unique sequences, length
10–614, 1,006 clusters at 3-mer cosine ≥ 0.9, 5-fold grouped CV). Spearman ρ
with partial ρ given length in parentheses; toughness is log10. Brackets
are 95% bootstrap CIs on the partial ρ.

| features | strength ρ (beyond length) | toughness ρ (beyond length) |
|---|---|---|
| length only | +0.51 (−0.10) | +0.98 (−0.06) |
| composition | +0.55 (+0.22 [+0.17,+0.28]) | +0.98 (+0.22 [+0.14,+0.29]) |
| dipeptide | +0.51 (+0.25 [+0.19,+0.30]) | +0.96 (+0.23 [+0.16,+0.29]) |
| bio_tools | +0.53 (+0.16 [+0.10,+0.22]) | +0.98 (+0.22 [+0.15,+0.29]) |
| ESM-2 35M | +0.56 (+0.29 [+0.24,+0.34]) | +0.95 (+0.20 [+0.15,+0.26]) |
| ESM-2 35M + length | +0.57 (+0.29 [+0.25,+0.35]) | +0.97 (+0.25 [+0.19,+0.31]) |
| ESM-2 650M | +0.57 (+0.31 [+0.26,+0.36]) | +0.97 (+0.26 [+0.19,+0.31]) |
| ESM-2 650M + length | +0.58 (+0.31 [+0.26,+0.36]) | +0.97 (+0.29 [+0.22,+0.35]) |

Reading: length alone nearly saturates toughness and carries most of the
rank signal for strength. Every model adds only a modest amount beyond
length (partial ρ about +0.2 to +0.3). ESM-2 is best, but 650M barely beats
35M, and its intervals overlap with dipeptide composition. Length-only's
slightly negative partial ρ is the small-scale version of the grouped-CV
mean-shift artifact described above. These numbers are on all 1,726
sequences; the LLM comparison table above used a 437-sequence subset, so
rerun `llm_vs_regressor_comparison.py` (it needs the n=500 ORPO output
file, which isn't in this repo) before putting the two side by side.

`python3 llm_vs_regressor_comparison.py` (no API calls) compares the
n=500 ORPO traces against tool-free regressors (`silk_regressor.py`,
out-of-fold, cluster-grouped CV) on the same 437 sequences, by Spearman ρ
vs. the dataset values:

| predictor | strength ρ | toughness ρ |
|---|---|---|
| LLM traces, tools given | -0.06 | -0.40 |
| LLM traces, tools withheld | -0.07 | -0.26 |
| length only | +0.57 | +0.98 |
| tool-free regressor | +0.58 | +0.98 |

Findings: the traces carry no usable rank signal for strength and a
*negative* one for toughness, and predicting the dataset mean has lower
absolute error than either prompt. Under the pipeline's own "correct"
definition (mean abs error ≤ 0.1 over both properties) a constant
dataset-mean guess is correct 93% of the time vs. 8% (tools given) and
45% (tools withheld) for the LLM, so that label rewards hugging the mean
rather than reasoning. Grounding (0.994) measures faithfulness to the
tool outputs, not accuracy.

**Why the LLM's correlations are negative.** Rerun on the same 437
sequences with the committed baselines (`silk_regressor.py`), the table
above reproduces, with ESM-2 35M/650M at +0.61 strength / +0.97 toughness.
The LLM's predictions correlate *negatively* with chain length (ρ −0.33 to
−0.38 with tools), while the labels rise steeply with it. By length
quintile (tools given; normalized units):

| length bin | LLM strength | true strength | LLM toughness | true toughness |
|---|---|---|---|---|
| 18–99 | 0.46 | 0.22 | 0.36 | 0.03 |
| 99–112 | 0.53 | 0.28 | 0.38 | 0.05 |
| 112–139 | 0.48 | 0.30 | 0.37 | 0.06 |
| 139–156 | 0.39 | 0.31 | 0.29 | 0.09 |
| 156–614 | 0.42 | 0.39 | 0.33 | 0.12 |

The traces reason about strength and toughness as material properties
judged from motif composition: beta-sheet crystallites for strength,
glycine-rich amorphous regions for toughness. Length almost never enters
as a cause. The labels, though, are per-chain quantities from
force–extension curves, and they scale with chain length. So the LLM
answers a different question from the one the labels measure. It is also
badly miscalibrated: min–max normalization leaves true toughness mostly
near 0, while the LLM predicts mid-scale.

There is still some signal. Controlling for length, the LLM's strength
predictions have partial ρ +0.16 [+0.08,+0.24] with tools and +0.12
without, roughly what the `bio_tools` regressor reaches on the full set.
For toughness the partial ρ stays negative (−0.18 / −0.23). Why the
middle length bins are rated lower hasn't been traced to specific
sequence features yet.

`pilot_batch_driver.py`'s `_COLUMN_ALIASES` has been validated against
`d5ma00154d1_suppl.csv`: the sequence column is `seq`, and ground truth
is pulled from `strength_norm`/`toughness_norm` in preference to the raw
`strength`/`toughness` columns, which are in arbitrary units (~211-1284
and ~776-908963 respectively) that would silently break
`outcome_accuracy_reward`'s `[0, 1]` error math if used directly.

A 20-sample real pilot run (real GPT-5.5 completions, not mocked) against
this dataset scored **mean grounding 0.98, 60% of traces fully grounded**
(343 numeric + 145 position + 81 motif claims checked; 0 API errors). That
run surfaced two more grounding-checker bugs — see "Bugs found and
fixed" — which, once fixed, pushed a second 20-sample run to **mean
grounding 1.00, 85% fully grounded** with 0 API errors.

The full **200-sample real pilot batch** (real GPT-5.5 completions,
`--seed 0`) completed with **0 API errors**, then improved from **mean
grounding 0.99 / 74% fully grounded** to **mean grounding 0.994 / 86%
fully grounded** after one more grounding-checker fix found by manually
spot-checking the FAILs (see "Bugs found and fixed") — 3,509 numeric +
880 position + 870 motif direct claims checked; only 2 position and 30
motif claims remain ungrounded (25 of those 30 are the deliberately
unfixed generic-language pattern discussed below, not a checker gap).
Results are saved in `pilot_batch_results_200.json` (gitignored —
regenerable, not source of truth).

- **`bio_tools.py`** (Stage 0) — real, self-contained bioinformatics
  analyses (Kyte-Doolittle hydropathy, Chou-Fasman secondary-structure
  propensity, motif detection, repeat-periodicity analysis, Uversky
  charge-hydropathy disorder prediction) plus a validation harness that
  checks them against a synthetic positive control and the real PySp
  sequence from the handoff doc. Run it directly (`python3 bio_tools.py`)
  to see the pass/fail report — it also surfaces a genuine, documented tool
  limitation (classic Chou-Fasman under-scores poly-Ala as beta-rich)
  rather than hiding it.

- **`grounding_checker.py`** (Stage 0/1) — cross-checks specific claims
  (numbers, residue positions, motif names) in a reasoning trace against
  the tool outputs that preceded them, and audits a pilot batch for
  hallucination rate.

- **`trace_generation.py`** (Stage 1) — orchestrates
  `sequence → run bio_tools → build LLM prompt → LLM call → structured
  trace → grounding audit`. The LLM call itself (`call_trace_generator_llm`)
  is a stub — wire it to your GPT-5.5 client. A `mock_trace_generator_llm`
  with one genuine and one deliberately fabricated claim is included so you
  can run the full pipeline end to end today and confirm the grounding
  checker actually catches the plant.

- **`pilot_batch_driver.py`** (Stage 1) — the actual script you run: loads a
  real batch of sequences from a `.csv`/`.json`/`.jsonl` dataset file
  (flexible, case-insensitive column matching — see `_COLUMN_ALIASES`),
  runs each through `trace_generation.py` with retry-with-backoff for
  transient API failures, saves every trace + its grounding report to a
  JSON output file, and prints the aggregate audit summary. Run with
  `--use-mock` to test the driver itself today without a dataset file or
  API key.

- **`orpo_pair_construction.py`** (Stage 2/3) — builds ORPO preference pairs
  that isolate reasoning quality from answer correctness: same-answer
  contrasts (grounded vs. shortcut reasoning reaching the same conclusion),
  anti-shortcut contrasts (grounded-but-wrong preferred over
  shortcut-but-right, at a tunable minority ratio, to actually suppress
  lucky guessing), and standard correctness-dominant pairs for volume.
  Needs multiple traces sharing a `prompt_id` to build anything — see
  `orpo_trace_pool.py`, its actual real-data driver.

- **`orpo_trace_pool.py`** (Stage 2/3) — the driver that actually generates
  real ORPO pairs: K tool-grounded + K tool-withheld ("shortcut") real LLM
  completions per prompt, scores each for grounding and outcome
  correctness (reusing `staged_grpo_rewards`'s error math so "correct"
  means the same thing in both places), and feeds the pool to
  `PairConstructor`. The tool-withheld prompt exists because
  `pilot_batch_driver.py`'s single trace-per-sequence output has zero
  pairs latent in it (`PairConstructor` only pairs within a shared
  `prompt_id`), and a real sanity check found natural sampling never
  supplies the low-grounding half on its own — see "Stage 2/3: real ORPO
  pairs" below.

- **`staged_grpo_rewards.py`** (Stage 4) — the multi-component GRPO reward
  (outcome accuracy, step coherence, tool-use correctness, PRM-based
  reasoning quality, group-level calibration), gated behind a
  `StagedRewardScheduler(stage=1..4)` so components come online in order of
  signal reliability rather than all at once.

## Silk plan step 2: tool-only model (`silk_tool_model.py`), per-chain labels

66 intensive tool features (motif run lengths, terminal-vs-core regions,
repeat spectrum), same 3-mer-cluster grouped CV as `silk_regressor.py`.
Partial rho given length, 95% CI:

| model | strength | log10 toughness |
|---|---|---|
| length | -0.10 [-0.14,-0.06] | -0.06 [-0.11,+0.00] |
| composition | +0.22 [+0.17,+0.28] | +0.22 [+0.14,+0.29] |
| old biotools | +0.17 [+0.11,+0.22] | +0.23 [+0.16,+0.29] |
| tools (no length) | +0.19 [+0.13,+0.24] | +0.04 [-0.01,+0.10] |
| tools+len, ridge | +0.18 [+0.13,+0.24] | +0.20 [+0.12,+0.26] |
| tools+len, GBM | +0.29 [+0.24,+0.34] | +0.23 [+0.15,+0.30] |

Gate (paired bootstrap, GBM minus reference): strength +0.07 [+0.01,+0.13]
over composition and +0.12 [+0.07,+0.18] over the old biotools set;
toughness +0.01 [-0.08,+0.10] over both. So on these labels the tools are
about as good as ESM-2 650M (+0.31 / +0.29) for strength and add nothing
over composition for toughness; top single features are charge fractions,
helix propensity and beta-span length. These are per-chain labels, though;
see the next section for why that matters.

## Fiber-level labels (`d5ma00154d2_suppl.csv`)

**RETRACTED READING — the `pre_*` columns are model predictions.** They
hold strength, toughness, Young's modulus `E` and strain (plus SD columns
and `*Norm` copies); `Pred_Prop` is the 8 normalized values. An earlier
version of this section argued they were measured per species (449
distinct vectors, one shared by 293 sequences, identical sequences with
different vectors). Checking against the Spider Silkome Database (SSDB,
the Arakawa lab's measurements, 446 dragline samples) showed otherwise:

- Some `Pred_Prop` entries have 9, 21, 31 or 32 numbers instead of 8,
  the signature of a generative language model that kept emitting numbers
  and was truncated.
- Each `pre_X` is exactly `Norm * (SSDB max - SSDB min) + SSDB min`
  (E 0.38-37, strength 0.17-3.33, strain 5.1-53.2, toughness
  0.005-0.39): normalized model output decoded with the database's ranges.
- Only 117 of 449 vectors match any SSDB sample on all four properties.
- Stochastic generation explains identical sequences with different
  outputs; collapse onto a common output explains 293 sequences sharing
  one vector; memorized training values explain the 117 exact matches.

So these are not labels, and the 449 `Pred_Prop` groups are not species.
**Every fiber-label result below (this section and "Per-species model")
was scored against another model's predictions and is retracted.** The
code (`--labels fiber`, `fiber_label_eval.py`, `species_model.py`) is still
correct for species-level labels; it needs real ones. Real measured
fiber properties with species names are in SSDB
(`/api/mechanical_properties.json`, 393 samples with all four tensile
properties, 277 species) and in Arakawa et al. 2022 Data S1-S4
(Europe PMC, PMC9555773). What is missing is a sequence-to-species link
for the silkome sequences.

**They are unrelated to the per-chain labels and to length.** Over rows,
Spearman of each fiber property with chain length is -0.10 to +0.07, and
with the per-chain `strength`/`toughness` labels -0.11 to +0.06. Everything
benchmarked so far was scored against labels that do not track fiber
mechanics.

**The LLM traces do not predict them either.** n=500 traces vs. fiber
labels (437 sequences, 150 species, species-cluster bootstrap CIs):

| | strength | toughness |
|---|---|---|
| LLM, tool-grounded prompt | -0.09 [-0.24,+0.11] | -0.19 [-0.34,-0.02] |
| LLM, shortcut prompt | -0.09 [-0.27,+0.14] | -0.19 [-0.35,-0.01] |
| length | -0.00 [-0.22,+0.15] | -0.01 [-0.20,+0.14] |
| per-chain label | -0.02 [-0.14,+0.11] | -0.00 [-0.19,+0.15] |

**Sequence models barely predict them.** `silk_tool_model.py --labels
fiber`: 1,719 sequences (7 multi-species ones dropped), 445 species,
species-grouped 5-fold CV. Pooled out-of-fold rho is unusable here
(length-only scored -0.35 on strength: holding out a whole species removes
its label from the training mean, so pooled predictions anti-correlate), so
`fiber_label_eval.py` scores rho inside each test fold, averaged, at
sequence and species level. Species level, 95% CIs:

| model | strength | toughness | E | strain |
|---|---|---|---|---|
| length | -0.02 [-0.11,+0.07] | -0.05 [-0.14,+0.05] | +0.05 [-0.04,+0.13] | -0.06 [-0.14,+0.02] |
| composition | -0.00 [-0.10,+0.09] | +0.05 [-0.06,+0.15] | +0.09 [-0.02,+0.18] | +0.01 [-0.08,+0.10] |
| old biotools | +0.02 [-0.09,+0.10] | +0.07 [-0.02,+0.15] | +0.06 [-0.04,+0.15] | +0.01 [-0.09,+0.10] |
| tools (no length) | +0.07 [-0.01,+0.16] | +0.11 [+0.02,+0.21] | +0.02 [-0.09,+0.13] | +0.05 [-0.05,+0.14] |
| tools+len, ridge | +0.07 [-0.01,+0.16] | +0.12 [+0.02,+0.20] | +0.04 [-0.05,+0.13] | +0.05 [-0.03,+0.17] |
| tools+len, GBM | -0.01 [-0.11,+0.09] | +0.10 [+0.01,+0.20] | +0.15 [+0.06,+0.25] | +0.05 [-0.05,+0.14] |

At most weak signal (toughness ~+0.1, E +0.15 for GBM), and with 24
model-target cells a couple near +0.1 is about what chance gives. ESM-2 has
not been run against these labels yet. Part of the difficulty is the
setup: each sequence gets its species' single fiber value, but a fiber is
made of several spidroins, so a per-species model that pools a species'
sequences is the more natural formulation.

## Measured fiber properties: `species_model.py` on the Spider Silkome data

(An earlier version of this section scored a per-species model against the
`d5ma00154d2` `pre_*` columns; those are model predictions, so it is
retracted and replaced by this one.)

**Data.** [`lamm-mit/silkome-full-idv-grouped`](https://huggingface.co/datasets/lamm-mit/silkome-full-idv-grouped)
(CC BY-NC 4.0, from Arakawa et al. 2022): one row per measured individual,
with all of its silkome sequences (3,563, each tagged MaSp1 / MaSp2 / MiSp /
AcSp / ...) and its dragline fiber's measured toughness, Young's modulus,
strength and strain, plus family / genus / species. 270 individuals, 224
species, 111 genera, 26 families. **All 270 target vectors match the Spider
Silkome Database API exactly** (same genus and species too). Place the
parquet in the repo root as `silkome-full-idv-grouped.parquet` (gitignored).

**Model.** Per individual: log n_seqs, length, spidroin-category counts,
composition over all sequences and over MaSp sequences only, and the 66
intensive `bio_tools` features (mean and max) over MaSp sequences; ridge, plus
gradient-boosted trees on the tool features. Every set except n_seqs also
includes n_seqs and length. Within-fold Spearman, 5 folds x 5 repeats,
bootstrap CIs, partial rho beyond n_seqs, family-wise permutation test.

**Result 1: the number of sequences is a clade shortcut.** Under row-level
or genus-grouped CV, log n_seqs alone predicts toughness (+0.31) and strain
(+0.30 to +0.33) and clears the family-wise null; most sequence-content
models add nothing beyond it. The effect is entirely between families:
within each family with >= 8 individuals, rho(n_seqs, toughness) averages
+0.02 and rho(n_seqs, strain) +0.00. Araneidae (orb-weavers, 134 of the 270
individuals) have ~20 sequences per individual and tougher, more extensible
draglines; Salticidae have ~3 and the weakest. Genus-grouped CV barely
differs from row-level CV, because the leak is at the clade level.

**Result 2: under family-grouped CV almost nothing survives.** Holding out
whole families (Araneidae is its own fold), within-fold rho [95% CI],
partial beyond n_seqs [95% CI]:

| model | strength | toughness | E | strain |
|---|---|---|---|---|
| n_seqs | +0.10 [-0.05,+0.22] | +0.12 [-0.03,+0.25] | +0.07 [-0.04,+0.16] | +0.10 [-0.04,+0.23] |
| categories | +0.02 [-0.11,+0.15] | +0.07 [-0.08,+0.19] | +0.06 [-0.07,+0.19] | +0.09 [-0.05,+0.21] |
| composition, all | +0.02 [-0.12,+0.15] | +0.12 [-0.01,+0.23] | +0.00 [-0.13,+0.15] | **+0.22 [+0.08,+0.34]**; +0.19 [+0.04,+0.31] |
| composition, MaSp | +0.13 [-0.02,+0.24] | +0.16 [+0.01,+0.28] | +0.08 [-0.05,+0.20] | **+0.21 [+0.06,+0.32]**; +0.18 [+0.05,+0.29] |
| tools, MaSp | +0.05 [-0.07,+0.17] | **+0.21 [+0.09,+0.31]**; +0.18 [+0.04,+0.29] | +0.02 [-0.09,+0.13] | +0.08 [-0.04,+0.20] |
| tools, MaSp, GBM | -0.02 [-0.14,+0.11] | +0.12 [+0.01,+0.26] | -0.11 [-0.22,+0.00] | +0.12 [-0.02,+0.24] |
| ESM-2 35M, MaSp | +0.12 [-0.01,+0.24] | **+0.26 [+0.10,+0.38]**; +0.23 [+0.08,+0.35] | +0.06 [-0.08,+0.17] | +0.16 [+0.03,+0.29]; +0.15 [+0.02,+0.27] |
| ESM-2 650M, MaSp | +0.15 [-0.00,+0.28] | +0.23 [+0.10,+0.34]; +0.20 [+0.08,+0.31] | +0.08 [-0.05,+0.19] | +0.16 [+0.03,+0.28]; +0.14 [+0.00,+0.27] |

Family-wise null without ESM: median +0.15, 95th percentile +0.21 (28
cells); none of the hand-built feature cells is significant. Adding one ESM
row (32 cells): **ESM-2 35M on MaSp sequences -> toughness clears the
family-wise test** (+0.26, p = 0.02, the smallest p 50 permutations can
give; +0.23 beyond n_seqs), **but ESM-2 650M does not** (+0.23, p = 0.06,
null 95th percentile +0.22). So treat MaSp -> toughness as the strongest
candidate signal (35M, 650M and the tool features all give +0.18 to +0.23
beyond n_seqs with families held out), not as an established result. Its
partial rho is no smaller under family CV than under genus CV (35M +0.16,
650M +0.14), which is the opposite of what a clade leak would do.

The other recurring signal is composition -> strain beyond n_seqs: +0.25
(genus CV), +0.19 (family CV), and +0.25 [+0.04,+0.40] when ranking
individuals within Araneidae alone. Strength and Young's modulus: nothing
under any split.

Genus-grouped CV (111 genera), within-fold rho and partial beyond n_seqs,
for comparison: n_seqs toughness +0.31 / strain +0.30; composition, all ->
strain +0.37 (partial +0.25); tools, MaSp -> toughness +0.27 (+0.09);
ESM-2 35M -> toughness +0.30 (+0.16), strain +0.32 (+0.19); ESM-2 650M
+0.29 (+0.14), +0.32 (+0.20). Null 95th percentile +0.18 to +0.19. Many cells are significant under genus CV, but mostly
through n_seqs, the family-level shortcut.

Full tables: `species_model_results_{individual,genus,family}*.json`
(regenerate with `--cv individual|genus|family`, and `--embeddings
<npz>` for the ESM row; embeddings are mean-pooled ESM-2 over each
individual's MaSp sequences, cached in an `.npz` keyed by sequence).

### LLM traces on the measured-fiber benchmark: `llm_species_eval.py`

The n=500 traces predict strength and toughness for ~125-residue d1
fragments. 327 of the 437 traced fragments are substrings of MaSp sequences
in the measured-individual dataset (110 match nothing), which covers 173 of
the 270 individuals but only 11 families, 119 of them Araneidae. Each
individual's LLM prediction is the mean over its mapped fragments. Scored
with `species_model`'s family folds (same seeds); within-fold rho [95% CI
over individuals], partial beyond n_seqs, mean within-family rho (families
with >= 8 covered individuals), pooled rho:

| predictor -> fiber property | family folds | partial \| n_seqs | within-family | pooled |
|---|---|---|---|---|
| LLM, tools shown -> strength | -0.20 [-0.40,+0.05] | -0.18 | -0.22 | -0.10 |
| LLM, tools shown -> toughness | +0.12 [-0.14,+0.33] | +0.11 | +0.08 | +0.01 |
| LLM, tools withheld -> strength | +0.04 [-0.21,+0.32] | +0.10 | -0.03 | +0.06 |
| LLM, tools withheld -> toughness | +0.18 [-0.08,+0.42] | +0.19 | +0.04 | +0.06 |
| d1 per-chain label -> strength | +0.03 [-0.20,+0.27] | +0.03 | +0.06 | -0.02 |
| d1 per-chain label -> toughness | -0.05 [-0.30,+0.23] | -0.05 | +0.04 | -0.06 |
| species_model ESM-2 35M (family CV) -> strength | +0.10 [-0.15,+0.32] | +0.08 | +0.09 | +0.14 |
| species_model ESM-2 35M (family CV) -> toughness | +0.07 [-0.15,+0.33] | +0.07 | +0.13 | +0.08 |

**The LLM traces show no fiber-level signal, but this subset can't show
one for anything.** Every LLM cell's CI spans 0; showing the tools makes
nothing better (strength is the most negative cell). The d1 per-chain
labels, the scale the LLM was prompted on, are also ~0 against measured
fiber properties, so even a perfect per-chain predictor would score ~0
here. The trained species models (ESM-2 35M scores +0.26 on toughness
across all 270 individuals) also fall to ~0 on these 173. The covered set
is mostly one family, has 1-15 short fragments per individual, and gives
CIs of about +/-0.25. The traces were therefore never a test of
fiber-level prediction. A real test needs new traces prompted per
individual, on its MaSp sequences, for all 270 individuals.

### How much signal is there? Benchmark ceiling: `benchmark_ceiling.py`

Every method tops out near partial Spearman +0.2-0.3, and strength / E sit
at ~0 for all of them. Two API-free diagnostics show this is a **data
ceiling, not a model ceiling.**

**1. Measurement-noise floor and the group-mean oracle** (446 SSDB dragline
samples, 393 with all four properties, same source as the 270 linked
individuals). Fiber-replicate measurement noise (reported SD / mean) is
already large: strength 0.15, toughness 0.30, E 0.22, strain 0.20. The
decisive number is the **leave-one-out group-mean oracle** -- predict each
individual by the mean of the *other* individuals of its species. Because
an individual's sequences are ~constant within its species, this is the
most any sequence-based predictor can score at the individual level:

| oracle | strength | toughness | E | strain |
|---|---|---|---|---|
| species mean (LOO) | +0.21 | +0.26 | +0.19 | +0.26 |
| genus mean (LOO) | +0.06 | +0.21 | +0.04 | +0.34 |

So the individual-level ceiling is about +0.2 to +0.26 -- and **ESM-2 ->
toughness (+0.26) is already at it.** The remaining ~75% of individual
variance is within-species (measurement + biological) and unpredictable
from sequence. The between-group share of rank variance confirms where the
signal lives: species 0.73 (all four), genus 0.35-0.49, but **family only
0.07-0.09 for strength and E** (0.20-0.26 for toughness and strain). Under
family-held-out CV a model can only use what generalizes across families,
and for strength and E there is almost nothing there -- matching the ~0
results.

**2. Known-biology features, within families vs pooled.** Hand-built
mechanistic features over each individual's MaSp pool (MaSp2 fraction,
proline / GPGXX density, poly-alanine run lengths). Pooled across all 270
individuals they show the textbook signal -- proline / GPGXX / poly-A ->
toughness +0.21 and strain +0.22-0.28, MaSp2-type -> strain +0.23. But
**within families that collapses** to +0.1-0.17 (best: proline -> toughness
+0.17), no better than the generic feature sets (tools +0.20, ESM +0.26 on
toughness). So the known sequence->mechanics relationships are real but
almost entirely *between clades* -- confounded with phylogeny, which is
exactly the shortcut family-CV is built to remove.

**Takeaway.** The benchmark's individual-level, family-held-out ceiling is
~+0.25 for toughness/strain and ~0 for strength/E, and ESM-2 already
saturates the toughness ceiling. More modeling cannot move strength/E here.
Raising the ceiling needs either more families (26 families is ~26
effective units; link the remaining SSDB samples) or species-mean labels
with replicate averaging, not a better regressor or a cleverer prompt.

### Lower-noise labels: SSDB species-mean (`ssdb_labels.py`)

The ceiling above is set by individual-level label noise, not the model. The
HF dataset has one measured individual per row, but SSDB has 446 dragline
measurements vs the 270 that carry sequences -- including 104 extra samples
that share a species with a sequenced individual. `ssdb_labels.py` averages
all SSDB measurements of each individual's species into a lower-noise label
(112 of 270 rows denoised, up to 7 measurements pooled) and writes a parquet
species_model.py reads unchanged. This adds no families (still 26) and keeps
family-grouped CV valid (species nests within family).

Family-held-out CV, **species-mean labels**, within-fold rho [95% CI],
partial beyond n_seqs; `*` = passes the family-wise permutation test
(null 95th pct +0.23, 300 permutations over 8 models x 4 targets):

| model | toughness | strain | strength | E |
|---|---|---|---|---|
| composition, MaSp | +0.26* [+0.10,+0.37]; +0.22 | +0.27* [+0.14,+0.38]; +0.23 | +0.16 | +0.04 |
| tools, MaSp | +0.26* [+0.12,+0.38]; +0.23 | +0.15 [+0.04,+0.27] | +0.08 | +0.01 |
| ESM-2 35M, MaSp | **+0.33*** [+0.19,+0.43]; +0.29 | +0.22 [+0.09,+0.34]; +0.20 | +0.13 | +0.08 |
| ESM-2 650M, MaSp | +0.28* [+0.14,+0.38]; +0.25 | +0.22 [+0.09,+0.34]; +0.20 | +0.14 | +0.09 |

Denoising lifts every toughness/strain cell by ~+0.07 over the raw-label
table and turns the one borderline baseline result into **four family-wise
significant cells**: toughness via ESM (+0.33, p=0.00), composition (+0.26,
p=0.01) and tools (+0.26, p=0.01), and strain via composition (+0.27,
p=0.01). So toughness prediction from MaSp sequence generalizes across
held-out families and is corroborated by three independent feature families
-- the first solidly-established positive result on this benchmark. **ESM-2 650M does not beat 35M** (toughness +0.28 vs +0.33 family CV; +0.36 vs +0.35 genus CV), so the signal is robust to embedding size but not strengthened by it -- 35M stays the best single predictor. Strength
and Young's modulus stay at ~0, as the between-family variance shares (0.07-
0.09) predict: no amount of denoising creates signal that is not there.

Genus-held-out CV (species-mean labels) agrees: raw rho rises to toughness
~+0.34 and strain ~+0.39 across ESM / composition / tools, but part of that
is the sequence-count clade shortcut, which is itself genus-wise significant;
partial beyond n_seqs is toughness +0.10-0.17 and strain +0.15-0.25 (ESM-2
highest, +0.17 / +0.25). The family-held-out numbers above are the clean,
shortcut-free version.

Build the labels: `ssdb_labels.py --hf <hf.parquet> --ssdb <ssdb.json>
--level species --out silkome-species-labels.parquet`, then run
`species_model.py --data-path silkome-species-labels.parquet`.

### Per-individual LLM traces: `species_trace_generation.py`

GPT-5.5, one prompt per measured individual (all 270), each giving its MaSp
sequences and asking for dragline strength / toughness / E / strain. Four
conditions:
- `seq_only`: the sequences alone.
- `tools`: plus a 12-feature `bio_tools` summary per sequence.
- `tools_model`: plus the species_model family-CV predictions (ESM / tools /
  composition) as percentiles.
- `taxonomy`: sequences plus family / genus / species, as a probe.

1,080 calls, 0 errors, 0 parse failures; 1.85M prompt tokens and 1.52M
completion tokens. Scored with family folds (within-fold rho [95% CI],
partial beyond n_seqs, within-family, pooled):

| predictor | strength | toughness | E | strain |
|---|---|---|---|---|
| LLM, seq_only | +0.03 [-0.09,+0.17] | +0.07 [-0.08,+0.18] | -0.01 [-0.15,+0.11] | +0.08 [-0.07,+0.20] |
| LLM, tools | +0.11 [-0.02,+0.24] | **+0.18 [+0.04,+0.28]**; +0.14 | **+0.13 [+0.00,+0.26]**; +0.14 | +0.12 [-0.01,+0.24] |
| LLM, tools_model | **+0.15 [+0.01,+0.27]**; +0.12 | +0.13 [-0.02,+0.25] | +0.05 [-0.07,+0.18] | **+0.15 [+0.02,+0.29]**; +0.11 |
| LLM, taxonomy (probe) | +0.02 [-0.11,+0.17] | **+0.19 [+0.06,+0.28]**; +0.15 (pooled +0.29) | +0.06 [-0.08,+0.16] | +0.15 [-0.00,+0.28] |
| n_seqs | +0.10 | +0.12 (pooled +0.32) | -0.09 | +0.10 (pooled +0.33) |
| species_model ESM-2 35M | +0.13 [-0.00,+0.26] | **+0.26 [+0.09,+0.38]**; +0.23 | +0.08 | +0.16 [+0.02,+0.30]; +0.15 |
| species_model tools | +0.04 | **+0.21 [+0.08,+0.31]**; +0.17 | +0.00 | +0.08 |
| species_model composition | +0.06 | +0.15 | +0.04 | **+0.20 [+0.05,+0.32]**; +0.17 |

**Findings.**
- **From raw sequence alone the LLM predicts nothing** (all four
  properties about 0).
- **Tool outputs help, a little.** They lift toughness to +0.18 (+0.14
  beyond n_seqs) and E to +0.13 (+0.14). No regression model gets E (best
  +0.08). Against `seq_only`, the paired-bootstrap gains are toughness
  +0.11 [-0.02,+0.22], E +0.14 [-0.01,+0.26] and strength +0.08; each CI
  touches 0, so none is established. The LLM cells also aren't corrected
  for the 16 comparisons.
- **The LLM with tools does not beat the regression models** on toughness
  (ESM +0.26) or strain (composition +0.20).
- **Shown the model predictions, the LLM mostly copies them.**
  `tools_model` predictions correlate +0.68 to +0.80 with the ESM
  percentile it was shown (`tools`: -0.31 to +0.34), and are no better than
  `tools` (paired differences -0.08 to +0.04, CIs span 0) or than ESM
  alone. Silk plan step 3, as prompted, adds nothing over the regressor.
- **Taxonomy helps toughness** (+0.12 [+0.01,+0.25] over `seq_only`). The
  gain is largest pooled (+0.29), the clade signal, but some survives
  within families (+0.22), consistent with the LLM knowing which genera
  have tough silk. This is the shortcut a training setup must withhold.
- **Predictions are compressed and biased.** The coefficient of variation
  is 0.08 to 0.24 against 0.37 to 0.62 measured, with about 24 distinct
  strength values over 270 individuals. Strain is overestimated (median 29%
  vs 18%), as is toughness (0.17 vs 0.11 GJ/m^3).
- **The LLM uses the sequence-count shortcut anyway.** Its toughness
  predictions correlate +0.49 to +0.64 with the number of sequences, even
  though the prompt says the count reflects sequencing depth.

**Replication: the tools gain is not real** (`trace_gain_test.py`). A
second, independent sample of `seq_only` and `tools` for all 270
individuals (540 calls, 0 errors):

| | strength | toughness | E | strain |
|---|---|---|---|---|
| tools, sample 0 | +0.11 | +0.18 | +0.13 | +0.12 |
| tools, sample 1 | -0.01 | +0.01 | -0.01 | +0.07 |
| seq_only, sample 0 / 1 | +0.03 / -0.01 | +0.07 / +0.15 | -0.01 / -0.02 | +0.08 / +0.03 |
| tools - seq_only gap, 2 samples averaged | +0.07 (p 0.25) | -0.02 (p 0.79) | +0.06 (p 0.21) | +0.02 (p 0.67) |
| test-retest rho, tools / seq_only | +0.70 / +0.55 | +0.72 / +0.64 | +0.67 / +0.73 | +0.76 / +0.74 |

The gain is gone in fresh completions, and the averaged gap is not
significant for any property (paired permutation, 1,000 swaps). The
predictions are fairly reproducible (test-retest +0.55 to +0.76). So the
LLM makes consistent judgments from the sequences, but the consistent
part doesn't track the measurements. Sample 0's +0.18 / +0.13 came from
the draw-specific part, i.e. luck. Already on sample 0 alone, no LLM cell
cleared the family-wise null over 4 conditions x 4 targets (95th
percentile +0.19; best taxonomy -> toughness p = 0.06, tools -> toughness
p = 0.08). **Conclusion: GPT-5.5, prompted with sequences and with or
without tool summaries, has no established fiber-level signal under
family-held-out evaluation.** The regression models (ESM-2 -> toughness
+0.26) remain the only signal. One sample per prompt is not enough to rank
LLM conditions: the draw-to-draw swing (about 0.15) is as large as any
condition effect.

Regenerate: `species_trace_generation.py --run` (resumable; needs
`OPENAI_API_KEY`), then `--score species_traces.jsonl`.

### LLM traces vs the denoised benchmark: still below the regressor

Re-scoring the per-individual traces against the species-mean labels (the
stronger benchmark) does not change the verdict. Family folds, with
seq_only/tools as the 2-sample average (the fair, noise-reduced LLM view):

| predictor | toughness | strain |
|---|---|---|
| LLM seq_only (2 samples) | +0.15 [+0.01,+0.27]; partial +0.11 | +0.08; partial +0.05 |
| LLM tools (2 samples) | +0.12 [-0.02,+0.23]; partial +0.06 | +0.11; partial +0.05 |
| LLM tools_model (1 sample) | +0.20 [+0.05,+0.33]; partial +0.14 | +0.20; partial +0.15 |
| LLM taxonomy (1 sample, probe) | +0.21 [+0.08,+0.32]; partial +0.17 | +0.16 |
| **species_model ESM-2 35M** | **+0.33 [+0.18,+0.43]; partial +0.29** | +0.22; partial +0.19 |

Every LLM condition sits well below the ESM regressor on toughness (+0.33),
and the single-sample conditions that look closest (tools_model +0.20,
taxonomy +0.21) are the ones a second sample would most deflate -- the
2-sample tools average is only +0.12. Denoising the labels lifted the
regressor (+0.26 -> +0.33) but not the LLM, because the LLM's predictions
are unchanged; only the target got cleaner. **So no LLM condition reaches
the regressor bar even on the benchmark where a real signal now exists.**
The ORPO/GRPO training stages stay unjustified: there is no configuration in
which GPT-5.5's reasoning yields fiber predictions competitive with a plain
ridge regressor on ESM-2 embeddings, so there is nothing above the regressor
to train the reasoning toward.

## Stage 2/3: real ORPO pairs

`orpo_trace_pool.py` generates K tool-grounded + K tool-withheld
("shortcut") real completions per prompt and feeds them to
`PairConstructor`. A first real sanity check (3 prompts x 4 samples) found
the tool-withheld prompt was necessary, not optional: **0 pairs were built**
because every grounded-mode completion happened to be correct (0/6
grounded traces were wrong), so `PairConstructor`'s anti-shortcut and
same-answer bucket logic had nothing to contrast against — natural
sampling variance alone doesn't reliably produce the low-grounding half of
a pair.

A follow-up **30-prompt x (2 grounded + 2 shortcut) real run** (120 total
completions, `--seed 0`) confirmed the tool-withheld prompt fixes this:
**0 API errors, 96.7% of prompts (29/30) showed bucket diversity, and 60
real ORPO pairs were built** — 28 `standard_fallback`, 19 `anti_shortcut`,
10 `standard`, 3 `same_answer` — with a chosen-incorrect fraction of 0.32,
close to the configured `anti_shortcut_ratio=0.25` target. Results are
saved in `orpo_pairs_n30.json` (gitignored — regenerable, not source of
truth).

## What's real vs. stubbed

Everything runs standalone and has been tested (`python3 <file>.py` in each
file runs a worked example; all seven pass a full regression check
together). `call_trace_generator_llm()` in `trace_generation.py` is wired
to a real OpenAI-compatible client (reads `OPENAI_API_KEY` from the
environment) and **has now been tested at pilot scale against a live
API**: a 200-sample real pilot batch against `d5ma00154d1_suppl.csv`
completed with 0 API errors and a mean grounding score of 0.994 (see "Real
dataset" above). `orpo_trace_pool.py` has likewise been validated at real
scale (see "Stage 2/3: real ORPO pairs" above) — 60 real preference pairs
now exist and are ready to feed an actual ORPO training run.

`call_prm_judge()` in `staged_grpo_rewards.py` is still an unimplemented
stub (Stage 3 of the reward schedule) — same wiring pattern applies there
once you're ready for it. Validate its judgments against held-out human or
independent-model labels before enabling Stage 3; an unvalidated judge
steering RL gradients is a silent reward-hacking vector.

## Bugs found and fixed while building this

Worth knowing about since they affected real behavior, not just style:

- `repeat_pattern_analyzer`'s default `max_period=20` couldn't detect the
  35-residue repeat unit in the synthetic MaSp-like test sequence — raised
  to 50.
- The original PySp-vs-MaSp turn-propensity validation check encoded a
  wrong assumption: Chou-Fasman's Pturn for glycine (1.56) is actually
  *higher* than proline's (1.52), so a glycine-rich sequence can out-score
  a genuinely proline-rich one on that aggregate metric. Replaced with a
  direct proline-content comparison, and kept the propensity discrepancy as
  an explicit "known limitation" check rather than deleting it.
- `grounding_checker.py`'s motif matching did exact substring comparison,
  so `bio_tools.py`'s `poly_alanine` (underscore) label never matched a
  trace's `poly-alanine` (hyphen) phrasing — a real grounded claim was
  being flagged as hallucinated purely due to naming-convention mismatch.
  Fixed with normalization (strip hyphens/underscores/spaces before
  comparing).
- `_split_steps` in `staged_grpo_rewards.py` split on every newline,
  including mid-sentence line wraps from fixed-width text, which broke
  coherence scoring into nonsense fragments. Fixed to only split on
  sentence-ending punctuation and blank-line paragraph breaks.
- A numeric-claim regex bug read `12-40` as the negative number `-40`
  rather than part of a range; a range-flattening bug then caused genuinely
  grounded position claims (matching an exact tool-reported span) to be
  misreported as ungrounded. Both fixed in `grounding_checker.py`.
- The first version of the claim-role heuristic (direct vs. contrastive
  mentions, added to reduce noise in the grounding score — see below)
  checked the whole enclosing sentence for contrast cues like "disrupt" or
  "rather than". Real LLM prose runs long, and a single sentence containing
  both a genuine direct claim ("identified a proline-rich turn motif") and
  an unrelated contrast later in the same sentence ("...rather than a
  dragline protein...") caused the genuine claim to be wrongly swept into
  the contrastive bucket. Fixed by narrowing to a local character window
  immediately around each claim instead of the full sentence.
- **A real GPT-5.5 completion exposed four more bugs the synthetic test
  examples never triggered** (numbered-list reasoning is exactly the shape
  that broke this):
  - Markdown-style list markers ("1. ", "2. ") were extracted as fabricated
    numeric claims, and — worse — could spuriously "ground" against
    unrelated small integers anywhere in the tool output (residue counts,
    list lengths), silently inflating the grounding score with meaningless
    matches. Fixed by masking list markers before claim extraction.
  - Numeric tolerance was a flat 0.5 absolute, which is enormous for
    propensity/hydropathy scores that mostly live in a 0–2 range — a claim
    of `0.954` matched against a completely unrelated field's `0.4851`
    purely because it happened to be checked first and was "close enough".
    Fixed with a much tighter, mostly-relative tolerance (3% of the value,
    0.02 absolute floor) and best-match (not first-match) selection.
  - Python's `bool` is a subclass of `int`, so a claim of `0` could
    spuriously ground against any `False` value anywhere in the tool
    output. Booleans are now explicitly excluded from numeric matching.
  - The position regex required a "residue"/"position" keyword immediately
    before a number range, so real spans phrased as "beta_rich_spans at
    16-23, 23-35..." or "the span at 123-146" — the single most specific,
    checkable claims in a real trace — were never even extracted. Broadened
    to also catch bare `N-M` ranges plus more keyword variants
    (spans/domains/regions/turns).
  - Even after those fixes, "beta-sheet" claims still failed, because the
    tool reports `mean_beta_propensity`/`beta_rich_spans` fields, never the
    literal string "beta-sheet" — a real terminology gap, not a
    hallucination. Added a synonym-to-field-name mapping
    (`_STRUCTURAL_TERM_KEY_HINTS`) so a term can ground against a
    semantically-related tool *field name*, with the evidence string
    explicitly noting when a match came from this path rather than a
    literal value/motif match.
  - On the real trace these came from, the grounding score moved from a
    misleading 0.75 (built on several coincidental wrong-field matches) to
    0.96 (44/45 direct claims, all exact `diff=0` matches) once fixed —
    worth internalizing that the *first* number a checker like this
    produces on real model output shouldn't be trusted at face value until
    you've spot-checked a few of its "OK"s, not just its "FAIL"s.
- A real 20-sample pilot batch against the actual silkome dataset surfaced
  a seventh bug: `_POSITION_RE`'s single-residue branch matched "residue 0"
  inside phrases like "net charge per residue 0.0194", because `\b` fires
  right before the decimal point — a per-residue decimal statistic isn't a
  residue index. Fixed with a `(?!\.\d)` lookahead so a number immediately
  followed by a decimal fraction is no longer parsed as a bare position
  claim.
- The same batch surfaced two more real terminology gaps, same shape as
  the "beta-sheet" gap above: `intrinsically disordered` never matched
  because `disorder_prediction_chplot` reports `predicted_disordered`, and
  `crystalline region` never matched because the tool's only crystalline
  signal was the `poly_alanine` motif. Fixing the latter also exposed a
  bug in the hint mechanism itself: `_STRUCTURAL_TERM_KEY_HINTS` only
  searched flattened dict *keys*, but `poly_alanine` appears as a *value*
  inside `motif_detector`'s `motifs` list, not as a key — a key-only
  search could never find it. Hints now check flattened values too.
- A later real trace inferred "nanocrystalline regions" directly from its
  own reported beta-rich spans ("beta-sheet-rich segments can form
  hydrogen-bonded nanocrystalline regions") — biologically correct, since
  silk crystallites are hydrogen-bonded beta-sheets, but `crystalline
  region`'s hints only pointed at `poly_alanine`. Added
  `beta_propensity`/`beta_rich` as additional hint targets. After both
  terminology-gap fixes, the 20-sample pilot's mean grounding score moved
  from 0.98 to 1.00 and fully-grounded fraction from 60% to 85%.
- Two remaining motif FAILs in that same 20-sample run (`amorphous
  region`, mentioned twice) looked like a *different* failure mode, not
  another naming gap: the model used the term in generic, hedged
  textbook-style asides about silk mechanics ("toughness in silk depends
  strongly on extensible amorphous regions that dissipate energy...")
  rather than as a specific claim about the sequence at hand. Left
  unfixed at the time on that theory — see "Known limitations" below —
  but the 200-sample batch showed the theory was only half right (next
  bullet).
- The 200-sample batch surfaced 46 `amorphous region` motif FAILs, and
  manually reading them (not just the aggregate score) split cleanly in
  two: **23 of 46 had a real tool-detected `glycine_rich_spacer`/`GGX`
  motif** — the actual amorphous-domain signal in silk biology (the
  glycine-rich spacer between crystalline poly-Ala blocks) — that
  `_STRUCTURAL_TERM_KEY_HINTS` had no mapping for, the exact symmetric gap
  to the `crystalline region` fix above. Fixed the same way: added
  `glycine_rich_spacer`/`ggx_repeat`/`gpgxx_repeat` as hint targets. A
  first attempt also hinted on `predicted_disordered`, which looked
  reasonable by analogy to the `intrinsically disordered` mapping — but
  unlike a motif name (a *value* that only appears when actually
  detected), `predicted_disordered` is a dict *key* that's always present
  regardless of its boolean value, so it would have "grounded" amorphous
  claims even in traces where disorder was predicted `false`. Caught by
  testing against a real trace with zero tool signal before it was
  committed; dropped from the hint list. The other 23/46 are the
  genuinely generic/hedged case from the bullet above, confirmed by
  checking each one has no tool-detected glycine-rich motif at all —
  correctly left ungrounded, not a checker bug. Net effect on the
  200-sample batch: mean grounding 0.99 → 0.994, fully-grounded fraction
  74% → 86%.
- **`proline_rich_turn` matched pure poly-Ala, and the checker never saw
  it.** `bio_tools.py`'s pattern `(?:[AP]{2}){3,}` accepted `AAAAAA`, so
  every poly-Ala block was also reported as a proline-rich turn (20 of the
  500 n=500 sequences; the fixed tool, `(?:A?P){3,}A?` with >= 6 residues,
  reports a proline-rich turn on none of them). The grounding checker
  missed the consequences because its motif vocabulary only matched
  hyphen/space spellings ("proline-rich turn"), while the traces mostly
  quote the tools' underscore field names (`proline_rich_turn`,
  `poly_alanine`, `glycine_rich_spacer`, `beta_sheet`): about 1,400 such
  mentions in 370 of the 1,000 grounded-prompt traces were never checked.
  Each term now also matches its underscore form (deliberately not
  hyphen<->space: those extra matches were mostly background knowledge or
  negations, per the limitation below). Re-scoring all 2,000 stored traces
  offline (old tools + old checker reproduced 1,988/2,000 stored scores):
  the 44 `proline_rich_turn` claims now fail and all 1,357 other
  newly-checked underscore claims ground. Grounded-prompt mean grounding
  0.993 → 0.992, fully grounded 842 → 814 of 1,000; 95 traces in 77
  prompts change; shortcut traces are unchanged. No trace crosses the 0.7
  bucket threshold, so the 1,007 ORPO pairs are unaffected. Several traces
  had noticed the problem themselves ("overlapping the reported
  poly_alanine region").

## Claim roles: direct vs. contrastive mentions

`grounding_checker.py` now classifies each claim as `"direct"` (asserted as
something the tools observed) or `"contrastive"` (mentioned for contrast or
negation, e.g. "X disrupts Y formation," "unlike X," "lacks Y"). The primary
`grounding_score` is computed from direct claims only; contrastive mentions
are tracked separately (`contrastive_grounding_score` on `GroundingReport`,
`n_contrastive_mentions`/`contrastive_ungrounded_fraction` on
`AuditSummary`) rather than folded into the same number. This matters
because a trace legitimately discussing "unlike MaSp's poly-Ala crystalline
domains, this sequence lacks beta-sheet propensity" was previously scored
identically to a trace fabricating a beta-sheet claim outright — same
FAIL, very different actual reliability. The classifier is deliberately
conservative (biased toward "direct" when in doubt), since under-flagging
just means some background reasoning counts against the direct score (the
prior status quo), while over-flagging would let real fabrications slip
into the unscored bucket, which is the worse failure mode.

### Known limitation: generic/hedged mechanistic language

The direct/contrastive split doesn't capture a third real pattern: generic,
hedged textbook-style reasoning ("turns **can** interrupt long crystals and
create... amorphous regions") that uses structural vocabulary as
explanatory scaffolding, not as a specific claim about the sequence at
hand. These currently score as ungrounded direct claims (correctly, in the
sense that nothing in the tool output specifically supports them — but
also somewhat unfairly, since the model never claimed the tools found
this). Confirmed at pilot scale: 23 of the 200-sample batch's 46
`amorphous region` FAILs are exactly this pattern (see "Bugs found and
fixed") — every one of them checked to have zero tool-detected
glycine-rich/GGX motif backing it, i.e. genuinely nothing to ground
against, not a checker gap. A proper fix would add a third claim role
(e.g. `"generic"`, detected via modal hedging like "can"/"may"/"tends to"
plus non-specific subjects like "silk" or "in general") tracked separately
from the direct score, the same way contrastive mentions already are. Not
implemented — deliberately deferred rather than papering over it with a
loose hint mapping that would blur what "grounded" means.

## What still needs your input to be load-bearing

- Wire `call_prm_judge` to your actual PRM/judge client (same pattern as
  `call_trace_generator_llm` — environment variable for the key, a custom
  `*NotConfiguredError` distinct from transient failures, fail fast rather
  than retrying a missing-credential error).
- `bio_tools.py` is explicitly a "does the harness work at all" toolset
  (classical 1970s-2000s heuristics) — swap in real DSSP/AlphaFold/learned
  disorder predictors for production trace generation once available.
- `MOTIF_PATTERNS` / `_KNOWN_MOTIF_TERMS` are starter vocabularies on both
  the tool side and the checker side — extend both together as you add
  tools, and keep an eye out for the same naming-mismatch failure mode
  fixed above when you do.
- `tool_use_reward` in `staged_grpo_rewards.py` needs your inference
  harness to emit structured `TraceStep` sequences, not just flat
  completion strings.
- Calibration reward is intentionally *not* in the flat `reward_funcs` list
  TRL expects — its group-level computation needs GRPO's k-samples-per-prompt
  structure. Call `calibration_reward_grouped` separately and fold it into
  the reward your training loop passes to the advantage computation.
- `pilot_batch_driver.py`'s `_COLUMN_ALIASES` have been validated against
  the real `d5ma00154d1_suppl.csv` schema (see "Real dataset" above). If
  you point the driver at a different dataset file, spot-check the first
  few loaded `SilkSample`s again — a wrong alias match on the wrong column
  fails silently rather than raising.

