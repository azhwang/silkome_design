# Aim 2 — Self-Assembling Peptide Network Mechanics

> **Specific Aim 2:** To determine whether an agent can predict the mechanical
> properties of self-assembling peptide networks by composition rather than
> regression.

The hypothesis, from the proposal: *network stiffness can be predicted by
decomposition into independently checkable sub-questions, and this is feasible
here specifically because the intermediate quantities — fiber diameter and
cross-link density — are themselves measurable rather than merely computed.*

The decomposition (Figure 5):

```
sequence → descriptors → coarse-grained assembly ─┬→ gelation      (solved; positive control, 87% hit rate)
                                                  └→ fiber morphology → network modulus   (the open problem)
```

## Why this directory starts with evaluation, not with the agent

Section C.6 is the governing result for this aim. The silk pipeline produced
traces that were **99.4% grounded** across 5,259 checked claims, and those same
traces carried **no predictive signal** — Spearman −0.06 on strength and −0.40
on toughness, against +0.57 and +0.98 for chain length alone. The pipeline's own
correctness criterion was satisfied by a constant guess **93%** of the time
versus **8%** for the tool-grounded traces.

Nothing in a grounding score surfaced that. Nothing in a bare accuracy number
would have either. The failure was in the reporting path: no comparison was
structurally required, so none was made until late.

So the first thing built for Aim 2 is the floor that makes the C.6 outcome
impossible to report as a success, plus the feasibility check for the aim's own
stated top risk ("the mechanical data may be too sparse or too heterogeneously
measured to support a holdout"). Both are answerable before any agent exists.

## Modules

Each is dependency-free and runnable standalone, per the repo convention:

```bash
python3 aim2_peptide_networks/dataset_schema.py
python3 aim2_peptide_networks/identity_holdout.py
python3 aim2_peptide_networks/baselines.py
```

### `dataset_schema.py` — canonical records + heterogeneity audit

`PeptideNetworkRecord` is one measurement of one peptide under one set of
conditions. A peptide measured at three concentrations is three records.

Measurement conditions are first-class, not metadata. A storage modulus is not a
property of a peptide — it is a property of a peptide at a concentration, pH,
ionic strength and temperature, measured at a given angular frequency and strain
amplitude. Supramolecular gel moduli routinely vary by an order of magnitude
across those axes, so a corpus that pools G′ across papers without recording
them has label noise that can exceed its signal.

`heterogeneity_report()` answers the feasibility question directly: how many
records carry a modulus, how many are fully protocol-specified, how many
*comparable blocks* exist, and how many unique peptides sit in the largest one.
It ends in a blunt go / marginal / no-go verdict, so the sparsity risk is
resolved before modelling rather than during it.

It also computes peptide molecular weight from sequence plus terminal
modifications (Fmoc-, Nap-, Ac-, -NH₂, …), which is deterministic and
hand-checkable — the Fmoc-FF self-check pins it against the known ~534.6 Da.

### `identity_holdout.py` — the split the proposal requires

The proposal specifies a holdout "constructed by sequence identity rather than
by random partition", and that requirement is load-bearing. Peptide gelator
libraries are dense with near-duplicates: single-residue variants, scrambled
controls, the same core with a different cap. Under a random split a test
peptide's near-twin sits in training, and the leak is invisible in the metrics.

The guarantee here is explicit: **no held-out peptide exceeds the threshold
identity to any training peptide.** Single-linkage clustering at the threshold
makes that true by construction (single linkage is the correct choice precisely
because "different clusters" then implies "no pair above threshold"), and
`verify_partition()` re-checks it from scratch against the final split anyway.

Identity is `1 − levenshtein(a, b) / max(len(a), len(b))`, which reduces to
percent identity for equal-length peptides and handles the indels these
libraries contain. Terminal modifications are treated conservatively: Fmoc-FF
and FF are separate entries (different molecules, different assembly) but are
forced into the same cluster so they cannot straddle the split.

All-pairs edit distance is pruned by a sound composition bound,
`identity(a,b) ≤ |multiset ∩| / max(|a|,|b|)`, which is an upper bound and so
never discards a pair that would have been linked. On the demo library it skips
98 of 105 pairs before any DP runs.

The module's self-check contrasts the two splits on the same library: the
identity split reaches max cross-partition identity 0.286, while a random split
leaks pairs at 0.71, 0.86 and 1.00.

### `baselines.py` — mandatory comparison + criterion audit

- `evaluate()` refuses to report a bare score. Every report carries baselines
  beside the model, and *names* any required baseline that was not supplied. The
  proposal commits to two simultaneously — a trivial predictor and the best
  available sequence-embedding model — so an absent embedding baseline prints
  `!! REQUIRED BASELINE NOT SUPPLIED` rather than being quietly omitted.
- `SingleCovariateBaseline` is first-class, because in silk the thing that
  embarrassed the pipeline was a one-variable baseline nobody had run. For
  peptide networks the analogue is concentration or peptide length. It fits in
  log₁₀ space by default, since published moduli span decades.
- `criterion_informativeness()` generalises Figure 4c into a reusable guard.
  Given a tolerance criterion, it computes the hit rate of the **best possible
  constant** (exact interval-overlap sweep, not just the mean — the honest
  adversary). If a constant matches the model, the criterion is flagged
  UNINFORMATIVE and must not be used as a preference or reward signal.

The self-check reconstructs the C.6 failure shape synthetically and confirms all
three guards fire on it, then shows a genuinely predictive model passing.

## Preliminary analysis on real public data

A real dataset is now wired in — but it serves **link 2 of the chain, not the
open problem.**

**Source:** Liu et al., *Briefings in Bioinformatics* 24(6), bbad409 (2023),
data file `Sequential_Peptides/collection_of_peptide_data.csv` from
[Zihan-Liu-00/DL_for_Peptide](https://github.com/Zihan-Liu-00/DL_for_Peptide).
62,159 peptides of length 5–10, each labelled with coarse-grained
aggregation propensity (AP). AP range 0.993–2.619; 8.8% exceed the classical
AP > 2 self-assembly cutoff.

**The label is simulation output, not measurement.** A model that predicts AP
is emulating a Martini/GROMACS coarse-grained simulator. That is worth
knowing — it is the chain's intermediate — but it is not evidence about
network modulus, and no claim about experimental behaviour should rest on it.
The data is fetched, not committed (`.gitignore`); `ap_dataset.py` prints the
exact `curl` command if it is missing.

### Finding 1 — the library percolates at length 5, and nowhere else

Exact per-length identity-cluster structure (masked-bucket clustering; a
*lower bound* on linkage, since indels can only merge clusters further):

| len | n | clusters @ 0.6 | largest | % in largest |
|---|---|---|---|---|
| 5 | 10,450 | **1** | **10,450** | **100%** |
| 6 | 9,713 | 5,739 | 65 | 0.7% |
| 7 | 9,644 | 9,333 | 4 | 0.0% |
| 8 | 9,892 | 9,036 | 5 | 0.1% |
| 9 | 9,656 | 9,614 | 2 | 0.0% |
| 10 | 12,804 | 12,598 | 3 | 0.0% |

Every pentapeptide in the corpus collapses into a **single** identity cluster,
while lengths 6–10 are essentially all singletons. This is the combinatorial
percolation effect: at length 5 each peptide has C(5,2)·19² = 3,610 neighbours
within 2 substitutions, and at this sampling density that is far above the
connectivity threshold. At length 10 the same calculation falls off a cliff.

**Consequence:** an identity holdout cannot divide the pentapeptides at all —
they must be assigned whole. Lengths 6–10 have so little near-duplicate
structure that an identity split and a random split are nearly the same thing.
The split discipline matters exactly where density is high, and here that is
one length class.

### Finding 2 — descriptors predict AP well, and beat both baselines

Ridge regression on 29 `bio_tools` descriptors (hydropathy, charge,
Chou-Fasman propensities, composition), 80/20 split:

| split | predictor | ρ | MAE | RMSE |
|---|---|---|---|---|
| random | **ridge (descriptors)** | **0.910** | **0.0716** | 0.0939 |
| random | trivial | n/a | 0.1617 | 0.2138 |
| random | hydropathy alone | 0.346 | 0.1521 | 0.1991 |
| identity-0.60 | **ridge (descriptors)** | **0.907** | **0.0652** | 0.0845 |
| identity-0.60 | trivial | n/a | 0.1433 | 0.1890 |
| identity-0.60 | hydropathy alone | 0.363 | 0.1344 | 0.1754 |

The model beats every supplied baseline on both MAE and ρ, and the
correctness criterion passes the constant-guess audit (75.2% model vs 41.8%
for the best possible constant) — i.e. **this criterion is informative**,
unlike the silk one. Mean hydropathy dominates the fitted weights (1.01
standardised, next largest 0.33 for arginine fraction), which is the
physically expected answer and a useful sanity check on the descriptors.

Per-length accuracy is flat (ρ 0.92–0.94 across lengths 5–10), so the model is
not quietly working on one subpopulation only.

### Finding 3 — the two splits are not comparable, and the module says so

The identity split forces all 10,450 pentapeptides into train, so the
held-out set contains **zero** length-5 peptides. The random and identity
numbers above therefore describe different populations, and `ap_model.py`
prints an explicit warning rather than letting them sit side by side as if
they were a clean comparison. Read each against its own baselines.

### What this does and does not license

It establishes that the descriptor → AP link is strongly learnable, cheaply,
and that a composed chain calling a coarse-grained simulator for this step has
a real bar to clear: ρ ≈ 0.91 from a linear fit on nine physical descriptors
plus composition. It says nothing yet about fiber morphology or modulus, which
is where the aim's actual difficulty lives.

## Experimental data: Xu et al. 2023 (`xu2023_gelation.py`)

The first **experimentally measured** dataset in the project. 165 synthesised
tetrapeptides from [Nature Communications 14, 3880
(2023)](https://doi.org/10.1038/s41467-023-39648-2), Supplementary Data 7:
observed state (gel 100 / sol 30 / suspension 28 / precipitate 7), TEM
morphology (13 classes), recorded concentration, and the authors' computed
APH/APHC ranks. This covers the chain's **gelation** node (the positive
control) and its **fiber morphology** node. It carries no modulus.

### Finding 4 — concentration is label-determined, and it is a trap

| state | 30 mM | 60 mM | 90 mM | 120 mM |
|---|---|---|---|---|
| gel | 46 | 30 | 6 | 18 |
| non-gel | 0 | 0 | 0 | 65 |

The protocol escalates: test at 30 mM, record a gel if one forms, otherwise
retry higher, and record the final state at 120 mM. So `concentration < 120`
implies gel with **perfect precision — 82 of 82, zero false positives** — and
reaches 89.1% accuracy against a 60.6% majority baseline, using a column that
only has its value because the outcome was already known.

Handing it to the model does exactly what you'd expect:

| features | accuracy | balanced | AUC |
|---|---|---|---|
| descriptors only | 0.697 | 0.680 | 0.703 |
| **+ concentration (leaky)** | 0.806 | 0.800 | **0.902** |

`protocol_escalation_report()` detects this generically — it tests for
*one-sided* precision rather than high accuracy, because a genuinely
predictive covariate errs in both directions while a label-determined one
cannot. This matters beyond this dataset: escalation is standard practice in
the gelation literature, so any corpus compiled per `dataset_schema.py` will
likely contain it, and it qualifies that module's treatment of concentration
as "a covariate the chain should reason about" — right for an independently
set concentration, badly wrong for an escalated one.

### Finding 5 — descriptors are much weaker on experiment than on simulation

Identity-grouped 5-fold out-of-fold, logistic regression on the same 29
descriptors:

| target | model | AUC | balanced acc |
|---|---|---|---|
| gelation | logistic (descriptors) | 0.703 | 0.680 |
| gelation | majority | 0.500 | 0.500 |
| gelation | authors' APHC rank | 0.926 | 0.821 |
| fibrous morphology | logistic (descriptors) | 0.568 | 0.544 |
| fibrous morphology | majority | 0.500 | 0.500 |
| fibrous morphology | authors' APHC rank | 0.753 | 0.690 |

Set against Finding 2 (ρ = 0.910 predicting simulated AP), this is the
informative contrast: **descriptors reproduce the simulator's output almost
perfectly but predict the experiment only modestly.** The coarse-grained step
is not redundant with cheap descriptors where it actually matters. Fibrous
morphology — the intermediate the proposal's feasibility argument leans on —
is the harder of the two, barely above chance from descriptors alone.

**The APHC comparison is not fair, and the module says so.** These 165
peptides were *selected* by that score, enriched at both ends of its ranking,
so its separation here is inflated by the selection and is an upper bound on
its performance on randomly drawn tetrapeptides. Treat the gap as an
unresolved comparison, not a measured defeat.

### Finding 6 — near-duplicate structure is present but costs little here

The 165 form 80 identity clusters at threshold 0.6, with the largest holding
56 peptides (34% of the set) — they are single-substitution families around
top-ranked sequences, not a random sample. Yet random folds inflate AUC by
only **+0.016** over identity-grouped folds. The structural leak is real; for
a linear model it barely bites. A higher-capacity model that can memorise
families would likely show a much larger gap, so the grouping stays.

## Literature-mined phase data (`peptideminer_phases.py`)

The most condition-rich experimental corpus found, and the closest thing yet
to what `dataset_schema.py` was written to audit: 1,017 observations pooled
from many publications, each with peptide, terminal chemistry, solvent,
concentration, pH, temperature, incubation time and resulting phase.

**Source:** Yang, Yorke, Knowles & Buehler, [arXiv:2411.05421](https://arxiv.org/abs/2411.05421),
`data/phase_data_clean.csv` from [lamm-mit/PeptideMiner](https://github.com/lamm-mit/PeptideMiner).
Phases: none 407, hydrogel 219, tube 121, fiber 96, vesicle 43, nanosphere 33,
ribbon 33, particle 16, organogel 5. Still **no modulus**.

### Finding 7 — row counts are not sample sizes, and here the gap is fatal

1,017 rows, **119 unique sequences**, ~8.5 rows per sequence. Worse, those
119 are di- and tripeptides, which percolate at identity 0.6 exactly as the
pentapeptides did: **23 clusters, the largest holding 90 (76%)**. The
effective sample size is ~23 groups dominated by one — not 1,017.

### Finding 8 — the leakage this causes, measured

Same model, same data, same folds count; only the grouping changes:

| target | row-level folds (leaky) | identity-grouped | inflation |
|---|---|---|---|
| hydrogel | AUC 0.840 | AUC 0.631 | **+0.209** |
| fiber | AUC 0.857 | **AUC 0.500** | **+0.357** |

The fiber row is the one to look at. Split by row, the model scores 0.857 and
looks strong. Split by sequence identity, it scores **exactly chance**. It had
learned which sequences form fibers, not what makes a sequence form them —
and nothing in the row-level number reveals that.

Set against Finding 6 (the Xu data, where identity grouping cost only 0.016
AUC), this is the calibration: near-duplicate structure is cheap when a
corpus samples sequence space sparsely and ruinous when it re-measures a few
sequences many times. You cannot tell which case you are in from the row
count — only from the cluster count.

Sequence descriptors alone reach AUC 0.456 for hydrogel (below chance) and
0.537 for fiber, so what little signal the grouped model has comes from the
experimental conditions, not the sequence.

### Finding 9 — concentration is *not* confounded here

The same `protocol_escalation_report()` that fired at precision 1.000 on the
Xu data reports 0.272 here and declines to flag it. Pooling many independent
protocols breaks the escalation pattern: concentration is a genuine
experimental variable in a multi-source corpus and a label proxy in a
single-protocol one. The detector distinguishes them without being told which
is which.

### Data-quality flags

Curated partly by LLM literature mining, so extraction errors are expected:
44 rows carry non-standard residue letters and 6 have temperatures outside
0–100 °C (the raw column spans −80 to 200 °C — plainly storage and
lyophilisation conditions attached to the assembly step). `quality_flags()`
reports both rather than silently dropping them.

## Where the modulus data actually is — and isn't

Searched and came up empty, which is itself a result worth recording:

- **Simpson et al. 2025** ([10.1002/adma.202415031](https://doi.org/10.1002/adma.202415031),
  the proposal's ref 18) is the single most on-point paper — Bayesian models
  predicting G′ and G″ for di/tripeptide gels. Open access on PMC, but PMC
  serves a CAPTCHA to automated requests and Wiley is outside the session's
  network allowlist. **Not retrieved.**
- **Buehler group, arXiv:2505.08850** computes Young's modulus for *all* 400
  dipeptides and *all* 8,000 tripeptides by coarse-grained MD with AFM
  validation. Its accession code points at `github.com/lamm-mit/PeptideModulus`,
  which **404s on every branch** — cited but never made public.
- **Leeds 10.5518/975** (peptide:GAG rheology) and **Montazeri et al.**
  (70 formulations, frequency-dependent moduli) are both on hosts outside the
  allowlist.
- Zenodo and figshare searches for sequence-varied peptide rheology returned
  only single-system studies: one peptide characterised deeply, which is the
  literature's normal shape and the opposite of what a sequence→modulus model
  needs.

**The pattern across every corpus reached: gelation and morphology are
available; modulus is not.** Three independent datasets now cover the chain's
upper branch and its morphology node, and none carries the mechanical
property Aim 2 is actually about.

## Testing the one route that looked open (`mechanics_extraction.py`)

The PeptideMiner authors' Zenodo record also carries their GPT fine-tuning
corpus: `trainset.jsonl` + `testset.jsonl`, **75 excerpts of real source
papers**, each paired with the authors' own hand-checked extraction. Their
schema has 13 fields covering phase and conditions and **no mechanical field
at all** — yet the excerpt text says "modulus" 41 times, "storage modulus" 11
and "rheolog" 37. That looked like the missing corpus sitting in literature
someone had already mined, needing only a wider extraction schema.

`mechanics_extraction.py` tests that proposition instead of assuming it. It is
a dependency-free rule-based extractor (property type, value, unit → Pa,
co-located conditions) plus a yield audit. A hit counts as **attachable** only
with all four of: a named property type, an absolute value with a unit, a
value belonging to one system rather than a quoted literature range, and a
peptide concentration — without which `dataset_schema` treats the record as
uncomparable, since a hydrogel's modulus moves orders of magnitude with
concentration.

### Finding 10 — 71 mechanics mentions, zero usable records

```
excerpts                        : 75
  with a mechanics mention      : 25  (33.3%)
  yielding an attachable record :  0  ( 0.0%)
mechanics mentions (hits)       : 71
  attachable                    :  0

hits by what the value is          why hits are not attachable
  qualitative            54          no absolute value (qualitative)   54
  absolute                6          no concentration in window        45
  ratio_only              5          property type not identified      11
  non_point_value         3          no absolute value (ratio_only)     5
  instrument_setting      1          concentration is a co-solute       2
  suspect_ocr_exponent    1
  range                   1

VERDICT: NO-GO
```

**Zero attachable records from 75 papers** — so the mentions-per-record ratio
is not large, it is undefined. 33% of excerpts discuss mechanics;
none yields a usable `(sequence, modulus, conditions)` triple. The binding
failure is not the modulus value — six absolute values are recoverable — it is
that the *conditions* are not in the same excerpt. These are excerpts, so the
methods paragraph carrying the concentration is usually not adjacent to the
results prose carrying the number. Widening the condition window from 400 to
3,000 characters moved the count from 1 to 2, then the species guard below
removed both: this is not a window-size problem.

This is Finding 2 of the silk work (C.6) in a new place: **the aggregate that
was easy to measure — mention frequency — pointed the opposite way from the
quantity that matters.** 41 mentions of "modulus" read as a rich seam; the
attachable count is zero.

### Finding 11 — the traps only visible by reading the hits by hand

The first version of the extractor reported **one** attachable record and a
MARGINAL verdict. Reading all ten absolute-value hits individually — the
practice the silk grounding checker had to learn — showed the single success
was wrong and a second was nearly wrong:

- **The one "success" measured the wrong variable.** "the hydrogel formed at
  30 mM Cu²⁺ has an average loss modulus value of 1.5 kPa" — 30 mM is the
  *copper* concentration, not the peptide's. It passed every structural check
  while describing a different quantity. `concentration_species_is_peptide()`
  now rejects a concentration whose own clause names a metal ion, salt or
  buffer; trigger-indexed gels make this the normal phrasing, not an edge case.
- **An instrument setting nearly became a measurement.** "frequency sweeps were
  recorded using a controlled stress of 2.00 Pa" is a rheometer knob. It is the
  *most* harvestable kind of false positive, because it sits in the methods
  paragraph surrounded by exactly the real conditions an extractor is looking
  for. Only the property type being unidentifiable saved it — luck, not design.
- **Bounds and time courses are not point measurements.** "up to 29 kPa",
  "reached 50 kPa and beyond as self-assembly proceeded", and a storage modulus
  that "increases from 697 Pa … to 146 kPa for a sample aged for 20 h" are three
  different non-answers to "what is this peptide's modulus".
- **A yield stress was labelled a modulus.** "the gel-to-sol transition was
  observed at 50 Pa" is a different physical quantity in the same units.

Each now has a named value kind (`instrument_setting`, `non_point_value`,
`yield_stress`) and a pinned regression test. The fixes took the verdict from
MARGINAL to NO-GO — i.e. **hand-reading the hits reversed the conclusion**,
which is the entire argument of C.6 restated.

### Finding 12 — OCR destroys the notation that carries the signal

In this corpus the prime characters are the *minority* rendering:

| token | count | |
|---|---|---|
| `G0` (OCR) | 32 | storage modulus |
| `G′` (true prime) | 15 | storage modulus |
| `G″` (true prime) | 12 | loss modulus |
| `G00` (OCR) | 10 | loss modulus |

**18 of 71 hits are found only via the `G0`/`G00` spellings.** An extractor
keyed on `G′`/`G″` — the obvious choice — silently drops a quarter of the
mechanics mentions, with no error and no warning.

Two consequences are built in. The module *reports* the ratio
(`prime_ocr_candidates()`) rather than rewriting the text, because `ΔG0` is a
standard free energy and a blanket rewrite converts thermodynamics into
rheology — there is a guard and a test for exactly that. And flattened
superscripts are refused rather than parsed: "10³–10⁶ Pa" OCRs as "103–106 Pa",
which reads as a plausible 103–106 Pa range and is wrong by four orders of
magnitude. `suspect_ocr_exponent` declines to guess, on the principle that a
dropped record costs less than a silent four-decade error in a training label.

### What this changes about the plan

Extending the PeptideMiner schema to mechanics is **not** the cheap route it
appeared to be, and the reason is specific and useful: the information is not
missing from the *papers*, it is missing from the *excerpts*. A real mining run
would need full texts — methods section included, so conditions and results can
be joined — not the excerpt windows that were sufficient for phase extraction.
That is a materially larger undertaking than widening a field list, and it is
worth knowing before committing to it rather than after.

The 16 absolute pressure tokens across 75 papers (8 `Pa`, 7 `kPa`, 1 `mPa`)
also calibrate what full-text mining could yield: even with perfect condition
joining, a few hundred records implies a corpus of order a thousand papers.

## The first real modulus data (`simpson2025_moduli.py`)

**Simpson et al., "Predicting the Mechanical Properties of Supramolecular
Gels", Adv. Mater. 37, 2415031 (2025)** — the proposal's reference 18 — was
recorded above as a dead end. That was wrong, and the correction generalises.
The paper is behind Wiley and its PMC copy CAPTCHAs automated clients, but it
is **CC-BY**, and Europe PMC mirrors open-access supplementary files on a host
the session can reach:

```
https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11854865/supplementaryFiles
```

**"The publisher blocks us" is not "the data is unreachable."** For anything
CC-BY, check the open-access mirrors before recording a dead end.

Table S1 is the corpus this aim has been missing: G′ and G″ in **log₁₀(Pa)**
for 35 gelators at 2.5, 5 and 10 mg/mL, 96 measurements.

### Finding 13 — the sequence is not the variable; the cap is

Three of the 35 compounds are not peptides at all — a stilbene bolaamphiphile
with a phenylalanine on each end, and two benzylidene-protected carbohydrates,
one containing no amino acid whatsoever. They are excluded by name and reason
(`EXCLUDED_COMPOUNDS`), leaving **87 measurements over 32 linear peptides**.

Those 32 peptides carry only **21 distinct sequences**, because eight of them
are `FF` with different N-terminal aromatic caps:

```
FF  x8   compounds 1, 2, 3, 14, 17, 25, 26, 32
VG  x2   FV x2   IF x2   A x2
```

Their moduli are not close. At one concentration:

| sequence | conc | G′ spread | |
|---|---|---|---|
| `VG` | 2.5 mg/mL | 1.25 log₁₀ | **18×** |
| `FV` | 10 mg/mL | 1.02 log₁₀ | **10×** |
| `FF` | 2.5 mg/mL | 0.93 log₁₀ | **9×** |

Median within-sequence spread is 0.43 log₁₀ (3×), which is **17% of the whole
corpus range** (2.47 log₁₀). That is a *measured* floor on the error of any
sequence-only model here: it cannot tell these compounds apart, so it must
predict one value where the measurements differ by up to 18×.

### Finding 14 — grouped properly, 48 descriptors lose to concentration alone

Out-of-fold ridge on the same 29 `bio_tools` descriptors plus log
concentration and a cap one-hot, with **baselines scored out-of-fold on the
same folds** (an in-sample baseline against an out-of-fold model is not a
comparison):

| folds | ridge ρ | ridge MAE | concentration-only ρ | conc-only MAE |
|---|---|---|---|---|
| row-level *(wrong)* | **0.709** | 0.311 | 0.554 | 0.340 |
| by compound | 0.297 | 0.579 | **0.578** | **0.333** |
| by identity cluster (13) | 0.252 | 0.739 | **0.595** | **0.339** |

Two results, both important:

- **Row-level folds inflate ρ by +0.41** (0.709 → 0.297). Third corpus, third
  time: `peptideminer_phases` showed +0.357 AUC, and here it is +0.41 ρ on a
  regression task. Three concentrations of one compound are repeated measures
  on one molecule, and treating them as independent rows manufactures skill.
- **Honestly grouped, the descriptor model loses to a single covariate.**
  Concentration alone — one feature — beats 48 features on both ρ and MAE
  under every correct grouping. This is the silk C.6 outcome on the one
  corpus that actually carries a modulus.

### Finding 15 — the cap carries signal that a one-hot cannot learn

Finding 13 says the cap matters; adding it makes the model *worse*:

```
concentration only               rho +0.578   MAE 0.333
sequence + concentration         rho +0.566   MAE 0.366
sequence + concentration + cap   rho +0.297   MAE 0.579
```

Both are true, and the reason is cardinality: **17 distinct N-caps across 32
compounds.** Hold out a compound and its cap usually appears in no training
row, so that column is all-zero wherever it is fitted and the model gains one
noise parameter per cap for nothing. Note also that sequence descriptors add
essentially nothing over concentration alone (0.566 vs 0.578).

This looked like a specific, actionable diagnosis: the cap needs **chemical
descriptors** rather than an identity one-hot. That experiment has now been
run. **Finding 16 below corrects this one** — the prescription was half
right, and the half that was wrong was the half that mattered.

### Finding 16 — cap descriptors beat the one-hot, and still lose to concentration

`CAP_DESCRIPTORS` adds eight chemical descriptors per cap (aromatic rings,
largest fused aromatic system, halogens, cLogP, TPSA, HBD, HBA, heavy atoms),
computed once offline with RDKit and checked in like `VERIFIED_STRUCTURES`.

Two methodological fixes were needed before the comparison meant anything,
and each one changed the answer:

**The ridge penalty had to be chosen inside the training folds.** At a fixed
`alpha=1.0` the cap-descriptor model scored ρ 0.434; at `alpha=100` it scored
0.569. Quoting either would have been picking a hyperparameter on the test
set. `out_of_fold_ridge_nested` now selects alpha by an inner grouped split of
each outer fold's training compounds only.

**One fold seed is not enough on 32 compounds.** With nested alpha and seed 0,
the cap one-hot and the cap descriptors scored ρ 0.499 and 0.496 —
indistinguishable, suggesting Finding 15 was simply wrong. Over twelve seeds
they separate cleanly. A conclusion from either single run would have been
wrong, in opposite directions.

Paired over 12 fold seeds, folds by compound, nested alpha:

| feature set | ρ | MAE | beats baseline MAE |
|---|---|---|---|
| **concentration only** | **+0.562 ± 0.020** | **0.338 ± 0.006** | *baseline* |
| sequence + conc | +0.561 ± 0.080 | 0.371 ± 0.035 | 0/12 |
| sequence + conc + cap one-hot | +0.415 ± 0.076 | 0.438 ± 0.029 | 0/12 |
| sequence + conc + cap descriptors | +0.501 ± 0.089 | 0.401 ± 0.029 | 0/12 |
| conc + cap descriptors (no sequence) | +0.520 ± 0.048 | 0.411 ± 0.047 | 0/12 |
| cap descriptors only (no conc) | **−0.210** ± 0.078 | 0.465 ± 0.005 | 0/12 |

Four things follow:

- **Finding 15's diagnosis holds.** Descriptors do beat the one-hot, by about
  0.09 ρ and 0.04 MAE on average. Replacing a 17-level identity one-hot with
  shared continuous features is the right move.
- **Finding 15's prescription fails.** It does not achieve what it was for:
  nothing beats concentration alone, on any seed, on MAE. **0/12, six times
  over.**
- **The cap carries no independent signal these descriptors can see.** Cap
  descriptors with no concentration score ρ −0.210 — worse than useless. All
  of the apparent cap signal in the richer models was concentration.
- **Concentration is not just best, it is the most stable.** Its ρ varies by
  ±0.020 across seeds against ±0.076–0.089 for every feature set containing
  sequence or cap terms. Those are fitting noise; concentration is a real
  effect.

And the resolution limit is *not* the explanation. The 17 caps collapse to 12
distinct descriptor vectors because whole-molecule descriptors cannot see
regiochemistry, which this library deliberately varies — but compounds sharing
both a sequence and a cap vector differ in G′ by a median of only 0.14 log₁₀
(1.4×), against the 0.43 sequence-only floor. The collapse costs little. The
features are not failing for want of resolution; they are failing because what
they measure is not what sets the modulus.

So the sharp statement, which is stronger than Finding 15's: Finding 13 proves
the cap matters physically — 9× to 18× swings at fixed sequence and
concentration — and **no cap representation tried here recovers any of it.**
The signal is real and these features cannot reach it. Whether a better
representation exists (local geometry at the stacking interface, explicit
π-stacking geometry, a learned embedding) is open; whether *cheap
whole-molecule chemistry* reaches it is now answered, and the answer is no.

### Finding 17 — the corpus is not too small; the features really are wrong

Finding 16 is a negative result, and a negative result only means something if
the experiment could have come out positive. With 32 compounds in 13 identity
clusters that is not obvious, so `power_check.py` settles it by construction:
keep the real features, grouping, folds, nested alpha and 12-seed pairing, and
replace only the labels with

    y = base(concentration) + effect × cap_signal + noise

where `cap_signal` is a linear combination of the *real* cap descriptors. The
injected effect is by construction perfectly learnable from the features the
model is handed. If the protocol cannot find an effect served to it in exactly
the form it can use, it cannot find a real one of that size.

**The first version of this check got the answer wrong, in the direction that
would have excused Finding 16.** It set the noise to the residual scale of the
concentration-only model (sd 0.423), reasoning that the synthetic problem
should be no easier than the real one, and concluded the corpus was
underpowered — i.e. that Finding 16 proved nothing and the fix was more data.
That reasoning is invalid: the concentration-only residual is mostly
*unexplained signal*, the sequence and cap effects, not measurement error.
Injecting it as noise injects the very effect being detected. The tell was
visible in its own output — at effect 0, noise alone induced a within-sequence
spread of 0.53 log₁₀, **larger than the 0.43 actually observed.** A synthetic
corpus noisier than the real one is not a conservative assumption.

Simpson reports a per-measurement error (mean 0.068 log₁₀), which makes the
variance separable. Inside a (sequence, concentration) group only the cap
varies, so the within-group variance estimates V(cap) + V(measurement)
directly:

| component | variance | sd |
|---|---|---|
| unexplained by concentration | 0.1768 | 0.421 |
| within sequence **and** concentration (29 dof) | 0.0968 | 0.311 |
| measurement (reported errors) | 0.0075 | 0.087 |
| **⇒ cap effect** | **0.0893** | **0.299** |
| **⇒ sequence effect** | **0.0800** | **0.283** |

Both models in the comparison lack sequence features, so sequence variation is
genuine noise here while the cap effect is not. Correct injected noise is
√(V_seq + V_meas) = **0.296**, and the effect to detect is **sd 0.299**.

Result, at the actual effect size against the correct noise: **detected in
12/12 seeds (100%), with a false-positive rate of 0/12 at effect 0.** Both
bounds agree — the optimistic ceiling (instrument error only) and even the
pessimistic floor that double-counts the effect as noise.

**So the corpus is adequately powered for this question, and Finding 16 is a
real negative.** The cap effect is large enough that this protocol would have
found it had the descriptors captured it. They do not. More of this same data
will not rescue them.

One further trap worth naming, because the first version fell into it: the
"induced spread" axis cannot be read as a detection threshold, because it has
a noise floor — at effect 0 the noise alone produces 0.37 log₁₀ of
within-sequence spread. Comparing that axis against the observed 0.43 silently
compares a noise-inflated quantity against a clean one. The effect-size axis is
on the same scale as the decomposition, and is the one to read.

### Finding 18 — stacking-interface features resolve every cap, and still fail

Finding 16 named a specific limitation: all 17 caps collapsed to 12
whole-molecule descriptor vectors, and every collapse was a set of positional
isomers. `STACKING_DESCRIPTORS` removes that limitation. Eleven descriptors
(one more is dropped, below) defined **relative to the attachment point**,
which is what a stacking interface has and a whole-molecule count does not:
α-vs-β attachment, topological and in-plane angular position of the nearest
substituent, its radial distance, the conjugated surface's atom count, in-plane
long axis and out-of-plane RMS, tether length and rotatable bonds, and the
Gasteiger charge at the anchor. Computed once offline with RDKit from a single
seeded ETKDG conformer — adequate because every geometric quantity used is a
property of a rigid aromatic surface, while the flexible tether is described
topologically instead.

**All 17 caps are now distinct** (`stacking_descriptor_collapse`), up from 12.
The resolution objection is gone.

Two bugs were found and fixed *before* any model saw these, both sitting in
exactly the regiochemistry the features exist to capture:

- **Fmoc read as a benzene-sized face.** Fluorene's two benzene rings share no
  atoms — they are a biaryl bridged by an sp³ carbon — so a fused-only merge
  found a single ring and reported `long_axis 2.84 Å`. The surface must merge
  rings joined by a direct ring-to-ring bond too, which gives 12 atoms and
  6.89 Å. Fmoc is the archetypal gelator cap here, so this would have
  mis-described the most important entry. `stack_planarity_rms` now reports
  planarity (0.01 Å) rather than assuming it.
- **1-Nap and 2-Nap were identical.** Neither carries a substituent, so the
  entire substituent block is zero for both — yet α-vs-β attachment is the
  library's most-varied regiochemical choice, and compounds 3 and 25 are
  exactly that pair at the same sequence. `stack_anchor_alpha` makes it
  explicit.

`stack_peri` is **constant** across all 17 caps and is dropped by
`constant_stacking_descriptors`. No cap in this corpus has a peri substituent,
so the steric-crowding hypothesis is *untested here*, not refuted.

Results, 12 fold seeds, folds by compound, nested alpha:

| feature set | ρ | MAE | beats baseline MAE |
|---|---|---|---|
| **concentration only** | **+0.562 ± 0.020** | **0.338 ± 0.006** | *baseline* |
| conc + stacking | +0.553 ± 0.039 | 0.378 ± 0.018 | 0/12 |
| sequence + conc + stacking | +0.461 ± 0.101 | 0.417 ± 0.040 | 0/12 |
| conc + stacking + cap descriptors | +0.511 ± 0.048 | 0.402 ± 0.020 | 0/12 |
| stacking only (no conc) | −0.200 ± 0.075 | 0.468 ± 0.007 | 0/12 |

And the power check was re-run on this block rather than assumed to inherit
Finding 17's: 11 features detect an effect of the actual size (sd 0.299) in
**12/12 seeds** under the decomposed noise and 11/12 even under the pessimistic
floor. The block is powered. It finds nothing.

**So this is a second real negative, and a stronger one than Finding 16**,
because the limitation Finding 16 identified has been removed and the answer
did not move. Two independent cap representations — bulk chemistry and
interface geometry — are each powered to find an effect of the size that is
there, and each finds none, while Finding 13 shows the cap changing G′ by 9× to
18× at fixed sequence and concentration.

One caveat on the "no concentration" rows, which should not be over-read: a
cap-only model predicts the same value for all three concentrations of a
compound, so it cannot order rows within a compound at all. Its ρ is bounded
below what a concentration-aware model can reach regardless of merit, which is
part of why both `stacking only` (−0.200) and `cap descriptors only` (−0.210)
land in the same place. The informative comparison is the MAE column against
the baseline, not those two ρ values against each other.

What this leaves: the cap effect is real, large, and not a function of any
cheap descriptor of the cap *in isolation* — neither its bulk properties nor
its interface geometry. The remaining candidates are genuinely more expensive:
a property of the assembled stack rather than the monomer (co-facial overlap
area from a packing calculation), or a learned embedding, which 32 compounds
cannot fit. A third hand-built descriptor set is not the obvious next move.

### Finding 19 — full text clears the excerpt blocker; naive extraction overcounts 5x

The route recorded as "the transferable one" was full-text extraction reusing
the four attachability requirements. It was tested, and both halves of the
answer matter.

**Route.** The Europe PMC REST endpoints (`PMC<id>/fullTextXML`,
`PMC<id>/supplementaryFiles`) currently return **HTTP 500** — including for
`PMC11854865/supplementaryFiles`, the exact call that fetched Simpson days
earlier, so this is an outage and not a changed path. Probing variants only
yields 404s. The working substitute is the **PMC Open Access S3 dataset** at
`pmc-oa-opendata.s3.amazonaws.com` (allowlisted under `*.amazonaws.com`),
organised as per-article folders `PMC<id>.<version>/` holding the JATS `.xml`,
a plain `.txt`, the PDF **and the supplementary files**. Confirmation that it
is the same content: `PMC11854865.1/ADMA-37-2415031-s001.docx` is 12,608,943
bytes, byte-identical to the Simpson SI already in `data/`. 59 of 59 full texts
fetched, 59 distinct checksums.

**First half: full text works.** On 59 papers the unmodified extractor returned
**27 attachable records**, against **0 from 75 excerpts**. The excerpt failure
really was condition adjacency — the methods paragraph is present in a full
text and absent from an excerpt — so the diagnosis in Finding 10 was right and
the fix is the one it named.

**Second half: 27 was wrong.** Hand-reading all 27 individually, as C.6
requires and as this project has now had to do four times, left about three
standing. Six distinct failure modes, each now guarded and pinned:

| failure | example | guard |
|---|---|---|
| **the ± error parsed as the value** | "5.7 ± 0.55 kPa" → **550 Pa**, not 5700 | `strip_error_terms` |
| several values, one system each | "390 Pa in contrast to 620 Pa … at 1.5 and 0.8 % w/v" | `MULTI_SYSTEM` |
| values sharing one unit | "577.6, 905.0, and 33.4 Pa" — only the last parses | `shares_one_unit_across_values` |
| flattened table rows | review summary tables in the `.txt` rendition | `looks_like_table_row` |
| window pollution | sentence says 0.8 % w/v, window supplied 1.0 | in-sentence conditions win |
| impossible conditions | 0.00397 mg/mL; 29.58 % w/v | `CONCENTRATION_BOUNDS` |
| order-of-magnitude as a point | "on the order of 10³ Pa [38]" → 103 Pa | `_ORDER_CUES` |
| one measurement counted 3× | 294 Pa in abstract, results and conclusion | `deduplicate_hits` |

The ± bug is the one worth remembering: it is a **tenfold error that looks
entirely plausible**, it produced five of the twenty-seven records, and no
aggregate could have revealed it. It is the `30 mM Cu2+` trap from Finding 11
in a new costume — a structurally perfect record describing the wrong number.

Two further fixes each changed a label rather than a count: `_classify_property`
now takes the property named **earliest** in the sentence rather than first in
the pattern list, because "a storage modulus plateau of 294 Pa, a G′/G″ ratio of
~10:1" was being labelled a loss modulus; and `deduplicate_hits` keys on the
value alone, because the same measurement restated elsewhere picks up a
different subset of conditions and so survived a conditions-aware key. One
pinned test changed with the first of those, deliberately and with the reason
recorded in the test itself.

**Final yield: 5 records from 4 of 59 papers**, down 5× from the naive 27.

**What that means for the data chase.** At ~0.08 attachable records per paper,
the 843 open-access hits for this query imply **order 70 records**, not the
~400 the unguarded number projected. That is still more than double Simpson's
32 and worth harvesting, but it does not on its own produce a general
sequence→modulus corpus, and the per-paper yield is low enough that
**supplementary tables are the better target than prose** — which is, after
all, how Simpson itself succeeded, and the S3 route serves those files too.

### What this corpus does and does not license

It is 32 compounds of capped di/tripeptides, 21 sequences, 13 identity
clusters. That is narrow and deep — much closer to the proposal's own stated
fallback ("narrow to one peptide family with consistent measurement
conditions, and state the reduced generality") than to a general
sequence→modulus dataset. The modulus node of the chain now has real data
attached; it does not yet have enough to claim a sequence→modulus capability.

One thing it does cleanly: concentration here is a **legitimate covariate**,
not the label proxy it was in Xu. The grid is fixed at 2.5/5/10 mg/mL for
every gelator rather than escalated until gelation, so
`protocol_escalation_report()`'s confound does not arise — and it cannot even
be tested here, since every row is a gel and there is no negative class.

## What is deliberately *not* here

- **No embedding baseline implementation.** It needs a model this repo does not
  carry. It is a named required slot that reports as missing — not a stub
  returning zeros, which would make an incomplete report look complete.
- **No imputation of missing conditions, and no frequency-harmonisation of
  moduli.** Both are modelling decisions that should be explicit and visible,
  not buried in a loader.
- **No candidate sequence generation.** The invertible-decomposition goal
  ("propose sequences meeting a target stiffness") is downstream of a chain that
  demonstrably predicts, and per the proposal's own logic there is nothing to
  invert until Aim 2's forward direction beats its baselines.

## Next steps, in order

1. **Both feature experiments are done and both are real negatives**
   (Findings 16 and 18, each with its own power check). Bulk cap chemistry and
   stacking-interface geometry each resolve the caps, are each powered to find
   an effect of the size that is present, and each find nothing. A third
   hand-built descriptor set is **not** indicated; the remaining candidates
   (co-facial overlap from a packing calculation, or a learned embedding that
   32 compounds cannot fit) are materially more expensive. Note the two data
   arguments stay distinct: more Simpson-like data will not fix cap features,
   but more data *is* needed for generality, since 32 compounds over 21
   sequences remains narrow.
2. **Get more modulus data.** Simpson 2025 is in hand but is 32 compounds /
   21 sequences / 13 clusters — narrow and deep. Excerpt-level mining is ruled
   out (Finding 10); full-text extraction reusing `mechanics_extraction`'s four
   attachability requirements is the transferable route. Still worth asking the
   Buehler group directly for `lamm-mit/PeptideModulus` (arXiv:2505.08850 cites
   a repo that was never made public), and Montazeri / Leeds 10.5518/975 remain
   on blocked hosts. Apply the Europe PMC lesson first: for any CC-BY paper,
   try the open-access mirrors before recording a dead end.
2. **Fix the identity threshold and freeze the split** before any modelling,
   recording the cluster count — not the peptide count — as the effective
   sample size.
3. **Extend the coarse-grained engine** to these assembly regimes with
   morphological observables (fiber diameter, cross-link density) that can be
   checked directly against microscopy, keeping the existing validation harness.
4. **Build the agent** as a tool-calling loop that selects and parameterises
   tools but supplies no numerical values of its own, with the final narrative
   audited claim by claim against tool output (`grounding_checker.py`).
5. **Report faithfulness and accuracy as two independent quantities**, which is
   the direct lesson of C.6.
