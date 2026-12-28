# A shortcut-controlled benchmark for predicting spider dragline fiber mechanics from silkome sequence

**Working draft.** This is an internal write-up of the benchmark results produced in
this repository, not a submitted manuscript. Every number here is reproducible from the
scripts named in [§8](#8-reproducibility); commands are in `README.md` and `CLAUDE.md`.
Figures (`figures/`) are generated from the committed result JSONs by
`python3 make_figures.py` and are embedded alongside the tables they summarize.

---

## Abstract

We ask whether fiber-level mechanical properties of spider dragline silk — tensile
strength, toughness, Young's modulus (E) and strain at break — can be predicted from the
major ampullate spidroin (MaSp) sequences in a spider's silk-gland transcriptome, under an
evaluation that controls for phylogeny. Using 270 measured individuals from the Spider
Silkome Database (SSDB) linked to assembled sequences, with **whole taxonomic families held
out** in cross-validation, we find: (1) the *number* of sequences recovered per individual
is a clade-level shortcut that predicts toughness and strain at ρ ≈ +0.4 pooled but drops to
a family-average +0.07 (inconsistent in sign) once whole families are held out; (2) a leave-one-out species-mean oracle caps individual-level rank
correlation at ρ ≈ +0.29, i.e. most variance is within-species and not predictable from
sequence; (3) after denoising labels to **species-mean** values (pooling SSDB's extra
same-species measurements), **MaSp sequence predicts toughness across held-out families**,
ρ = +0.33 for ESM-2 embeddings and +0.26 for both amino-acid composition and hand-built
motif features, all passing a family-wise permutation test, with strain as a weaker second
signal (composition +0.27); strength and E have no family-generalizable signal. Because
labels are species means while rows are individuals, we also report the conservative
one-row-per-species score, ρ = +0.25 for ESM-2 — still family-wise significant; recovering
species-level sequences for SSDB's remaining measured individuals (372 individuals, 27
families) does not improve on either figure, since only one further family has both
sequence and a measured label. Because every sequence in this database is a spidroin
terminal domain plus flanking repeat, we separate the two: the signal travels with the
**repeat flank** (toughness +0.30, strain +0.26, both family-wise significant), while the
conserved terminal domain — the standard spidroin phylogeny marker — reaches the null at no
cut length and can be deleted at no cost. The result is therefore not an artifact of
predicting from a clade marker. (4) A
reasoning LLM (GPT-5.5) prompted with the same sequences — with or without bioinformatics
tool outputs or regression-model hints — at first **does not reach the regressor's accuracy**,
and its one apparent tool-driven gain fails to replicate. But (5) the failure is
**miscalibration, not ignorance**: adding a few in-context other-family examples with their
measured toughness lets a sequence-only reasoning prompt reach ρ ≈ +0.27 (test–retest +0.95),
matching the composition/tools regressors — though it does not beat a linear model of the same
features, nor ESM (+0.33), from features or from raw sequence. We argue the benchmark is
currently **data-ceilinged**: scaling the embedding 19× (ESM-2 35M → 650M) does not help, and
the limiting resources are the number of measured families and the within-species label noise.
Finally, (6) **training does not rescue reasoning either**: a GRPO-trained 7B student
(LoRA, one adapter per fold) reaches only ρ = +0.02 across held-out families, and fails to beat
a constant prediction even on its own training prompts. The cause is base-model capability
rather than reward design: measured without training, untrained open models score ρ = +0.10 (7B)
+0.07 (14B) and +0.10 (32B) in context — every CI spanning zero — where the calibrated
frontier model reaches +0.27, and the trained student does not beat its own untrained base.
A 4.5× parameter range moves nothing, so this is not a parameter-count limit in that range. The negative result for LLM reasoning therefore survives training, not
just prompting.

---

## 1. Motivation

The larger program this benchmark serves aims at a **transferable, tool-grounded reasoning
capability** for protein property prediction, with spider silk as a sandbox that has strong
domain priors and a relatively large labeled dataset. A reasoning model is only worth
training if grounded reasoning beats the obvious non-reasoning baselines on a fair test. So
before any preference-optimization or RL (ORPO/GRPO) is run, we need:

1. a benchmark whose easy **shortcuts are controlled**, so a high score means sequence→
   mechanics generalization and not phylogenetic memorization;
2. **strong non-reasoning baselines** (embeddings, composition, motif features) to set the
   bar; and
3. an honest estimate of the **ceiling** — how much signal is present at all.

This document reports those three things. The headline is one positive result (a real,
shortcut-free toughness signal) and one negative result (the LLM does not beat a ridge
regressor), with a ceiling analysis that explains both.

---

## 2. Data

### 2.1 Sequences and labels

We use `lamm-mit/silkome-full-idv-grouped` (Hugging Face; CC-BY-NC-4.0; derived from Arakawa
et al. 2022 and the Spider Silkome Database). Each row is one measured individual (`idv`)
with all of its assembled silkome sequences, each tagged by spidroin category (MaSp1, MaSp2,
MiSp, AcSp, …), and its dragline fiber's measured toughness, E, strength and strain.

- **270 individuals**, 224 species, 111 genera, **26 families**, 3,563 sequences total
  (median 11 per individual).
- The dataset's parent `lamm-mit/silkome-full` contributes all 3,563 sequence rows to these
  270 groups; there are no additional *sequenced* individuals to add from this source.

All 270 individuals match an SSDB dragline record exactly on the four properties. The link
is `idv` = the "IDV number" embedded in each SSDB record's SEM image URL (`IDV<number>`),
recovered in `ssdb_labels.py`.

**What the sequences are.** Every one of the 1,192 MaSp sequences used here appears verbatim
in SSDB's public spidroin FASTA, and in that file **every record is a terminal domain** —
5,879 C-terminal and 5,276 N-terminal, with no repetitive-core records at all. The 1,192
split 642 CTD / 558 NTD. The models in this benchmark therefore predict fiber mechanics from
spidroin *terminal domains plus whatever flanking repeat the assembly captured* (73% of them
still contain a poly-A run and 68% a GPGXX motif), not from complete spidroins. This is worth
stating plainly because terminal domains are the standard markers used for spidroin
phylogeny, which raises the possibility that the signal we find is a clade marker in
disguise rather than sequence chemistry. That possibility is testable with these data and
we test it directly in §7.3: separating each record into its conserved terminal domain and
its repeat flank shows the signal travels with the **repeat flank**, and that the terminal
domain can be deleted at no cost.

### 2.2 Species-mean labels (denoising)

SSDB holds **446 dragline samples (391 with all four properties)** — more than the 270 that
carry sequences. Those extra samples have no *per-individual* sequences in the Hugging Face
packaging (species-level sequences can be recovered for most of them from SSDB's public
FASTA; see §7.2, where doing so does not improve the benchmark), but 104 of them share a
*species* with a sequenced individual. `ssdb_labels.py` averages all SSDB measurements of an
individual's species into a lower-noise label (**112 of 270 rows denoised**, up to 7
measurements pooled) and writes a parquet the model code reads unchanged. This adds no
families (still 26) and keeps family-grouped CV valid, because species are nested within
families. We report both the raw single-individual labels and the species-mean labels; the
latter is the recommended benchmark target (justified by the ceiling analysis, §6.1).

### 2.3 A data-hygiene note

An earlier iteration scored models against the `pre_*` columns of a supplementary file
(`d5ma00154d2`). Those columns are a **generative model's predictions**, not measurements
(run-on prediction vectors; values are SSDB min/max-decoded normalized outputs; only
117/449 match an SSDB sample). All results scored against them were retracted. The per-chain
labels of a second supplement (`d5ma00154d1`) are plausibly simulated and do not track
measured fiber properties; they are not used as fiber labels here. Only the SSDB-linked
measured labels of §2.1–2.2 are used.

---

## 3. Evaluation protocol

**Grouped cross-validation.** The unit of prediction is the individual. Folds are formed by
holding out whole **families** (primary), or **genera**, or individuals (a leaky reference).
Family-held-out CV is the honest test of sequence→mechanics generalization: a model cannot
exploit "this clade tends to have tough silk" for a family it never saw.

**Within-fold Spearman.** We score with the rank correlation computed *within each held-out
fold* and averaged over folds and 5×5 repeats, not the pooled out-of-fold correlation.
Pooled OOF ρ is biased negative here (e.g. length-only scored −0.35 pooled) because groups
share label levels; within-fold scoring removes that artifact.

**Shortcut control.** Two shortcuts are reported explicitly and partialled out:
- **n_seqs** — the number of sequences recovered per individual (sequencing depth, a
  clade-correlated quantity); we report partial Spearman given log n_seqs.
- **taxonomy** — family/genus/species names (used only as an LLM probe, never as a feature).

**Significance.** A **family-wise permutation test** permutes labels across individuals and
takes the maximum ρ over all models × targets per permutation (300–1000 permutations); a
cell is "significant" only if it beats the 95th percentile of that max-null, correcting for
multiple comparisons. Bootstrap 95% CIs are over individuals.

---

## 4. Predictors

**Non-reasoning baselines** (ridge unless noted; `silk_regressor.py`, `silk_tool_model.py`,
`species_model.py`), all over each individual's MaSp pool:

- **n_seqs**, **n_seqs + length** — the shortcut controls.
- **categories** — spidroin-category counts.
- **composition** — amino-acid composition (all sequences; MaSp only).
- **tools** — 66 intensive `bio_tools` features (motif coverage/run-lengths, β-span,
  hydropathy, charge, disorder, repeat periods), mean and max over MaSp; ridge and
  gradient-boosted trees.
- **ESM-2** — 35M and 650M embeddings, mean-pooled over residues and then combined across
  an individual's MaSp sequences by a **length-weighted mean**. Seven aggregation variants
  were compared (mean, longest-only, top-2, max-pool, mean+max, MaSp1/MaSp2 split); the
  length-weighted mean is the best for toughness and no variant reliably improves anything,
  so the choice is not doing hidden work.

**Reasoning LLM** (`species_trace_generation.py`; GPT-5.5, 1,080 calls, 0 errors): one prompt
per individual giving its MaSp sequences and asking for the four properties, in four
conditions — `seq_only`, `tools` (+ a per-sequence bio_tools summary), `tools_model` (+ the
regression models' predictions as percentiles), and `taxonomy` (+ family/genus/species, a
clade/memorization probe). No prompt contains a label.

---

## 5. Result 1 — the sequence-count shortcut

**log n_seqs alone** — the number of sequences recovered per individual — predicts toughness
and strain, and that predictive power is almost entirely *between* clades. Decomposing the
rank correlation by grouping level (species-mean labels):

| ρ(n_seqs, ·) | pooled | within-fold, genus CV | within-fold, family CV | within-family average |
|---|---|---|---|---|
| toughness | +0.39 | +0.37\* | +0.16 | **+0.07** |
| strain | +0.40 | +0.36\* | +0.16 | **+0.07** |

(`*` genus-wise significant, p = 0.003.) The pooled +0.39 collapses to a family-average +0.07
once whole families are held out, and that residual has no consistent sign across the six
largest families (toughness ranges −0.24 in Pisauridae to +0.36 in Thomisidae). Orb-weavers
(Araneidae; 134/270 of the raw set) have ~20 sequences per individual and tougher, more
extensible draglines; jumping spiders (Salticidae) have ~3 and the weakest. So n_seqs is a
**clade label in disguise**: it is the shortcut the family-held-out protocol and the partial-ρ
columns are designed to neutralize, and it is why pooled or genus-CV numbers must not be read
as sequence→mechanics signal.

---

## 6. Result 2 — how much signal is there (the ceiling)

From `benchmark_ceiling.py`, on the 391 SSDB samples with all four properties. (An earlier
draft said 393; a fresh pull of the SSDB API yields 391, and the oracle values move by ≤ 0.03.
The two differ only in numeric parsing of a couple of records.) The tables below are reported
on **both** label definitions, because the benchmark's recommended target is the species mean
(§2.2) while the ceiling argument for denoising is made on the raw per-individual labels:
`--labels both` writes both blocks.

![Data ceiling: leave-one-out group-mean oracle correlation (left) and the
between-group share of rank variance at species / genus / family level (right).
The family-level share is below 0.10 for strength and E — almost nothing is left
to predict once a whole family is held out.](figures/fig2_data_ceiling.png)

**Measurement noise** (reported fiber-replicate SD / mean, median over individuals):
strength 0.15, toughness 0.30, E 0.22, strain 0.20.

**Group-mean oracle.** Predict each individual by the mean of the *other* individuals of its
species (sequences are ~constant within a species, so this is the ceiling for any
sequence-based predictor at the individual level):

| oracle (raw labels) | strength | toughness | E | strain |
|---|---|---|---|---|
| species mean (LOO) | +0.22 | +0.29 | +0.19 | +0.28 |
| genus mean (LOO) | +0.06 | +0.20 | +0.05 | +0.34 |

Under species-mean labels this oracle is **degenerate at the species level by construction**
(the leave-one-out mean of a species' members *is* the label, so ρ = 1.00 and carries no
information); the informative row there is the genus oracle: +0.24 strength, **+0.41
toughness**, +0.20 E, +0.50 strain.

**Between-group share of rank variance** (what survives holding a clade out). Reported on
both label definitions and both populations, because the share depends on each — the 391
SSDB samples include individuals with no sequence, the 270 are the benchmark proper:

| level | labels | strength | toughness | E | strain |
|---|---|---|---|---|---|
| species | raw, 391 | 0.74 | 0.74 | 0.75 | 0.74 |
| genus | raw, 391 | 0.35 | 0.42 | 0.35 | 0.49 |
| family | raw, 391 | **0.09** | 0.20 | **0.07** | 0.26 |
| species | species-mean, 391 | 1.00 | 1.00 | 1.00 | 1.00 |
| genus | species-mean, 391 | 0.46 | 0.53 | 0.41 | 0.59 |
| family | species-mean, 391 | 0.11 | 0.22 | 0.08 | 0.30 |
| genus | species-mean, 270 | 0.51 | 0.60 | 0.44 | 0.63 |
| family | species-mean, 270 | **0.16** | 0.28 | **0.11** | 0.33 |

**Reading.** Individual-level prediction caps at ρ ≈ +0.29 on raw labels — most variance is
within-species (measurement + biological) and unpredictable from sequence. This is why we
denoise to species means (§2.2). Denoising raises every between-group share, but it does not
change the ordering: **strength and E keep the smallest family-level share on every label
definition and population** (0.07–0.16), so family-held-out CV leaves little to predict for
them — matching the ≈ 0 results for those two properties throughout, while toughness (0.20–0.28)
and strain (0.26–0.33) keep the most.

**Known biology is between-clade.** Hand-built mechanistic features — MaSp2 fraction, proline
and GPGXX density, poly-alanine run lengths — show the textbook signal *pooled* but lose most
of it *within* families (ρ with each property, pooled → within-family across the 6 largest
families; n = 230):

| feature | toughness (pooled / within) | strain (pooled / within) |
|---|---|---|
| MaSp2 fraction | +0.20 / −0.11 | +0.23 / −0.12 |
| proline fraction | +0.18 / +0.17 | +0.22 / +0.10 |
| GPGXX per 100 | +0.21 / +0.08 | +0.28 / +0.04 |
| poly-Ala run (mean) | +0.21 / +0.16 | +0.22 / +0.10 |
| poly-Ala run (max) | +0.19 / +0.16 | +0.15 / +0.12 |

The textbook toughness/extensibility drivers (MaSp2/proline/GPGXX elastic motifs, poly-Ala
crystalline blocks) are real but **largely between-clade**: the sequence→mechanics relationship
is confounded with phylogeny, which is exactly what family-held-out CV removes. Note MaSp2
fraction even flips sign within families — pooled it tracks the orb-weaver clade, not a
within-clade mechanism. This is a statement about where the *variance* sits, not about which
part of the sequence carries what survives family-held-out CV; §7.3 shows that carrier is the
repeat region rather than the phylogenetically informative terminal domain.

---

## 7. Result 3 — regressors on species-mean labels (the main benchmark)

![Regressor benchmark: within-fold Spearman per model × target under
family-held-out CV on species-mean labels, with bootstrap 95% CIs. The dashed
line is the family-wise permutation 95th-percentile null (+0.23); ★ marks cells
that pass the permutation test. Grey bars are the n_seqs shortcut controls;
orange is ESM-2 35M.](figures/fig1_regressor_benchmark.png)

Family-held-out CV, species-mean labels, within-fold Spearman [95% CI]; partial beyond
n_seqs after the semicolon; `*` = passes the family-wise permutation test (null 95th pct
+0.23; 300 permutations over 8 models × 4 targets).

| model | toughness | strain | strength | E |
|---|---|---|---|---|
| composition, MaSp | +0.26\* [+0.10,+0.37]; +0.22 | +0.27\* [+0.14,+0.38]; +0.23 | +0.16 | +0.04 |
| tools, MaSp | +0.26\* [+0.12,+0.38]; +0.23 | +0.15 [+0.04,+0.27] | +0.08 | +0.01 |
| ESM-2 35M, MaSp | **+0.33\*** [+0.19,+0.43]; +0.29 | +0.22 [+0.09,+0.34]; +0.20 | +0.13 | +0.08 |
| ESM-2 650M, MaSp | +0.28\* [+0.14,+0.38]; +0.25 | +0.22 [+0.09,+0.34]; +0.20 | +0.14 | +0.09 |

**Findings.**
- **MaSp sequence → toughness generalizes across held-out families.** ESM-2 35M reaches
  +0.33 (partial +0.29 beyond n_seqs), and it is corroborated by two independent feature
  families — amino-acid composition (+0.26) and motif tools (+0.26) — all family-wise
  significant. This is the first solidly-established positive result on the benchmark.
- **Strain** is a weaker second signal (composition +0.27\*, partial +0.23).
- **Strength and E stay at ≈ 0**, as their between-family variance share predicts — the
  smallest of the four properties on every label definition and population (0.07–0.16, §6).
- **Bigger embeddings don't help.** ESM-2 650M (19× the parameters) gives toughness +0.28,
  slightly *below* 35M; on genus CV the two match (+0.35/+0.36). The result is robust to
  embedding size but not strengthened by it — consistent with a data ceiling, not a capacity
  limit.
- **Denoising mattered.** On the raw single-individual labels the same cells were ~+0.07
  lower and only ESM-2 35M → toughness was (barely) family-wise significant (p = 0.02; 650M
  p = 0.06). Pooling SSDB's same-species measurements into species-mean labels is what turned
  one borderline cell into four significant ones.
- **Genus CV agrees.** Holding out whole *genera* (a weaker shortcut control than families)
  gives the same ranking. Partial Spearman beyond n_seqs, species-mean labels, genus-held-out
  CV (raw ρ in parentheses — inflated because n_seqs is itself genus-wise significant here,
  ρ ≈ +0.37):

  | model (MaSp) | toughness | strain |
  |---|---|---|
  | composition | +0.10 (+0.34) | +0.21 (+0.40) |
  | tools | +0.12 (+0.33) | +0.15 (+0.36) |
  | ESM-2 35M | +0.17 (+0.35) | +0.25 (+0.39) |

  ESM is highest on both, and strain shows more partial signal under genus CV than under
  family CV — consistent with strain's larger genus-level (0.49) than family-level (0.26)
  variance share in §6.

### 7.1 Robustness: one individual per species

Rows are individuals, but labels are species means (§2.2) and 34 species contribute more
than one individual, so some species are represented several times with the same target. To
see how much the headline depends on that, we re-ran the identical protocol on one
individual per species (the one with the most SSDB label records), which reduces 270 rows to
224 and leaves all 26 families in place. **We report both numbers throughout; neither is
wrong, they answer different questions** — the per-individual figure is the score on the
benchmark as distributed, and the per-species figure is the score when every species counts
once.

ESM-2 35M, MaSp, family-held-out CV, species-mean labels (partial beyond n_seqs after the
semicolon):

| rows | unit | toughness | strain | strength | E |
|---|---|---|---|---|---|
| 270 | per individual | +0.32 [+0.18,+0.43]; +0.33 | +0.24 [+0.11,+0.34]; +0.24 | +0.14 | +0.08 |
| 224 | one per species | +0.24 [+0.09,+0.37]; +0.25 | +0.20 [+0.05,+0.32]; +0.21 | −0.03 | +0.03 |

Both toughness cells pass the family-wise permutation test (p = 0.02). Repeated species
inflate within-fold ρ by roughly +0.07, so **the conservative per-species toughness figure
is ≈ +0.25 rather than +0.33**, and a reader who wants a single number for "how well does
MaSp sequence rank a *species*" should take +0.25. The qualitative conclusions are unchanged:
toughness is the one property that generalizes across held-out families, strain is a weaker
second, strength and E are ≈ 0.

### 7.2 Extending the benchmark does not improve it

SSDB's API serves no sequences, but its About page publishes a bulk spidroin FASTA
(`spider-silkome-database.v1.prot.fasta`), so the 121 measured-but-unsequenced individuals
can be given **species-level** sequence pools with no transcriptome assembly whatsoever —
joined on genus+species, which matches 189/189 of the packaged species. (The FASTA header's
second field looks like an NCBI taxid but is an internal identifier: it intersects SSDB's own
organism taxids in 1 of 1,522 and the packaged `ncbi` column in 0.) Each individual's
packaged sequence set is identical to, or a strict subset of, its species pool — never a
superset — so the FASTA is the species-level pool from which the per-individual data is
drawn.

`extended_benchmark.py` does this. MaSp pools alone cover 330 of the 391 measured
individuals but only **18** families; falling back to a species' other spidroins where it has
no MaSp record (the same fallback the main pipeline uses) reaches **372 individuals across
all 27 measured families**. ESM-2 35M, family-held-out CV:

| configuration | n | families | toughness | strain |
|---|---|---|---|---|
| per-individual sequences (as distributed) | 270 | 26 | +0.32; +0.33 | +0.24; +0.24 |
| species pools, same rows | 270 | 26 | **+0.35; +0.32** | **+0.31; +0.29** |
| species pools, one row per species | 224 | 26 | +0.28; +0.25 | +0.24; +0.21 |
| species pools, extended | 372 | 27 | +0.18; +0.17 | +0.12; +0.09 |
| species pools, extended, one row per species | 258 | 27 | +0.23; +0.20 | +0.23; +0.21 |

Three readings:

1. **The extension adds data but not reach.** It lifts the benchmark to 372 individuals / 258
   species / 27 families, yet like-for-like (one row per species) toughness goes +0.28 →
   +0.23 and strain +0.24 → +0.23 — slightly lower, with overlapping CIs, both still
   family-wise significant. Only one family (Linyphiidae) is added, because a family can
   enter a supervised benchmark only with *both* sequence and a measured label and SSDB has
   measured dragline for exactly 27 families. **More individuals cannot fix a family-level
   problem.**
2. **Pooling a species' sequences beats using one individual's.** On identical rows, +0.32 →
   +0.35 (toughness) and +0.24 → +0.31 (strain). Averaging across all of a species' MaSp
   records denoises the input, the same direction as the pooling comparison in §8.
3. **The label side, not the sequence side, is the binding constraint.** SSDB holds organism
   records for 76 families but measured silk for 27: **49 families have sequence records and
   no measured dragline at all**. Enlarging this benchmark is a fiber-tensile-testing problem,
   not a bioinformatics one.

### 7.3 The signal is in the repeat flank, not the terminal domain

Because every record is a terminal domain plus flanking repeat (§2.1), the headline result is
ambiguous between two very different readings. Terminal domains are the standard markers for
spidroin phylogeny, so a signal carried there would be a clade label — the same failure mode
as the sequence-count shortcut of §5. The repeat flank is where poly-alanine crystallites and
GPGXX elastic turns live, so a signal carried there is mechanistic. `domain_split.py`
separates the two and scores each through the protocol of §3 unchanged.

The separation needs no alignment or HMM. The FASTA header labels each record NTD or CTD,
which fixes *which* end the conserved domain occupies, and the domains have canonical lengths
(NTD ≈ 130 aa, CTD ≈ 100 aa), so the cut is a fixed offset from the labelled terminus — no
fitting, no labels involved. It also validates itself: repeat-motif coverage is **0.000 on
the domain side against 0.183 on the flank**, so the cut lands where the biology says it
should. Median flank length is 279 aa, so both sides carry real sequence. All variants share
one base block (log n_seqs and length summaries built from the *full* MaSp pool), so the only
thing that differs between cells is the sequence content being represented.

ESM-2 35M, species-mean labels, 270 individuals / 26 families, family-wise null **+0.220**:

| representation | toughness; partial | *p* | strain; partial | *p* |
|---|---|---|---|---|
| whole record (control) | +0.32; +0.33 | 0.02 | +0.24; +0.24 | 0.06 |
| terminal domain only | +0.20; +0.20 | 0.14 | +0.14; +0.13 | 0.61 |
| **repeat flank only** | **+0.30; +0.31** | **0.02** | **+0.26; +0.25** | **0.02** |

The control reproduces the committed +0.331. **The repeat flank alone clears the family-wise
null on both properties; the terminal domain alone clears it on neither** — and deleting the
terminal domain costs almost nothing on toughness (+0.32 → +0.30) while *improving* strain
(+0.24 → +0.26, *p* 0.06 → 0.02). Composition agrees in direction: on the domain it scores
−0.05 on strain, i.e. nothing at all.

Because the result rests on where the cut falls, `--sensitivity` re-runs it at a range of
offsets (toughness; strain in parentheses for the flank):

| cut (NTD/CTD) | domain aa | domain motif coverage | whole | domain | flank |
|---|---|---|---|---|---|
| 80 / 62 | 62 | 0.000 | +0.32 | **+0.07** | +0.32 (+0.28) |
| 100 / 77 | 77 | 0.000 | +0.32 | **+0.08** | +0.31 (+0.29) |
| 130 / 100 (primary) | 100 | 0.000 | +0.32 | +0.20 | +0.30 (+0.26) |
| 160 / 123 | 123 | 0.007 | +0.28 | +0.17 | +0.23 (+0.25) |
| 200 / 154 | 154 | 0.036 | +0.32 | +0.20 | +0.24 (+0.23) |

Two things hold at every cut: the flank alone reproduces the whole-record result, and the
domain alone never reaches the null. The pattern across cuts is itself informative — at the
two tightest cuts, where the domain window is provably motif-free, the domain carries almost
nothing while the flank carries all of it; as the window widens the domain's score rises and
so does its repeat-motif coverage (0.000 → 0.036). What looked like domain signal at the
canonical cut is largely the window reaching into the repeat region, which makes the primary
table *conservative* toward the terminal domain.

**What we do not claim.** That the flank *beats* the domain. Their intervals overlap at the
primary cut (+0.30 [+0.15, +0.40] vs +0.20 [+0.06, +0.32]), and domain length is confounded
with how much sequence the domain side receives — a 62 aa domain may score low partly for
being short. The supported claim is one-sided and holds across five cuts: **the terminal
domain is dispensable and the repeat flank is where the signal lives.**

A second analysis asked *which* terminus carries more, on the 216 individuals holding both an
NTD and a CTD record. It is underpowered: 20 families lift the family-wise null to +0.269 and
only the whole-record control clears it, with CTD nominally ahead of NTD on toughness (+0.23
vs +0.12) and NTD ahead on strain (+0.20 vs +0.07). We report it as unresolved.

This materially changes the interpretation of §7. The toughness result is not an artifact of
the inputs being phylogenetic markers, because the phylogenetic marker is the part that can
be discarded. It remains true that the signal is *between-clade* in the variance sense (§6) —
family-held-out CV can only see between-family variance — but its sequence carrier is the
repeat region, which is the mechanistically interpretable one.

---

## 8-pre. Result 4 — does LLM reasoning help?

From `species_trace_generation.py` (generation) and `trace_gain_test.py` / `--score`
(analysis). All family-held-out CV.

![LLM reasoning vs the regressor on the two signal-bearing targets, species-mean
labels, family-held-out CV. No LLM condition (top four bars) reaches ESM-2 35M or
the composition/tools regressors (bottom three); the dashed line is the +0.23
family-wise null. taxonomy is a clade/memorization probe, not a sequence→mechanics
method.](figures/fig3_llm_vs_regressor.png)

- **From raw sequence the LLM predicts nothing** (all four properties ≈ 0).
- **A tool-driven gain appears but does not replicate.** In a first sample, `tools` reached
  toughness +0.18 and E +0.13. A second independent sample of `seq_only`/`tools` (540 more
  calls) erased it: the 2-sample-averaged `tools` − `seq_only` gap is not significant on any
  property (p ≥ 0.2). Test-retest between samples is +0.55 to +0.76 — the LLM's judgments are
  *consistent* but don't track the measurements, so the first sample's gain was draw-to-draw
  luck. One sample per prompt cannot rank conditions (the between-draw swing ≈ 0.15 is as
  large as any condition effect).
- **Given the regression models' predictions, the LLM copies them** (its `tools_model`
  predictions correlate +0.68 to +0.80 with the ESM percentile it was shown) and adds nothing
  over `tools` or over the regressor itself.
- **Taxonomy helps toughness via the clade** (+0.12 over `seq_only`), partly surviving within
  families — i.e. the model recalls which genera have tough silk. This is the shortcut, not a
  method.
- **Against the denoised benchmark the LLM stays below the regressor.** Family folds:

| predictor | toughness | strain |
|---|---|---|
| LLM seq_only (2-sample avg) | +0.15; partial +0.11 | +0.08 |
| LLM tools (2-sample avg) | +0.12; partial +0.06 | +0.11 |
| LLM tools_model (1 sample) | +0.20 | +0.20 |
| LLM taxonomy (1 sample, probe) | +0.21 | +0.16 |
| **ESM-2 35M regressor** | **+0.33; partial +0.29** | +0.22; partial +0.19 |

Denoising lifted the regressor (+0.26 → +0.33) but not the LLM, because the LLM's predictions
are unchanged; only the target got cleaner. The LLM's predictions are also **compressed**
(coefficient of variation 0.1–0.2 vs 0.4–0.6 in the measurements; ~24 distinct strength
values over 270 individuals) and **biased** (strain median 29% vs 18% measured).

---

## 8-cal. Result 5 — calibration closes most of the gap (`calibration_pilot.py`)

The compression above is a *calibration* failure, not missing knowledge. We test the
cheapest possible fix: give the model, in context, **K other-family spiders with their
MaSp sequence-derived features and measured toughness**, then ask for a calibrated
estimate. Anchors are drawn only from families other than the query's, and the query's
family is always a held-out fold, so nothing from the test fold enters any prompt.
Everything shown is a deterministic function of sequence, so this stays a sequence-only
predictor. Toughness, family-held-out CV, species-mean labels [95% CI]; partial beyond
n_seqs after the semicolon:

| predictor | ρ | pred CV |
|---|---|---|
| prior prompted LLM (tools, 2-sample) | +0.12; +0.06 | 0.1–0.2 |
| in-context KNN, same 12 features | +0.19–0.21; +0.14–0.17 | 0.15–0.18 |
| **LLM calibrated, 12 features (2-sample avg)** | **+0.27 [+0.14,+0.38]; +0.24** | **0.43** |
| LLM calibrated, raw MaSp sequence | +0.25 [+0.11,+0.37]; +0.22 | 0.55 |
| ridge, same 12 features | +0.28; +0.24 | 0.24 |
| composition / tools regressor | +0.26 / +0.26; +0.22 / +0.23 | — |
| ESM-2 35M regressor | +0.33; +0.29 | — |

**Findings.**
- **Calibration roughly doubles the LLM and reaches the feature-regressor bar.** Family-CV
  toughness goes from +0.12 to **+0.27** (partial +0.24), clearing the +0.23 family-wise
  null and matching the composition/tools regressors (+0.26). The compression is fixed
  (prediction CV 0.43 ≈ 0.48 measured, vs 0.1–0.2 before).
- **It is now reproducible.** Two independent samples give +0.258 and +0.274 with
  **test–retest ρ = +0.95** — versus +0.55–0.76 for the earlier uncalibrated traces. The
  effect is structural, not a lucky draw.
- **The LLM beats in-context KNN but not a linear model of the same features.** It sits at
  ridge-on-12-features (+0.28), so with calibration the model behaves as an in-context
  *regressor* on the features it is shown — it does not add signal beyond them.
- **Raw sequence does not help.** Showing the longest raw MaSp sequence instead of the
  12-feature summary gives +0.25 — no better, and still short of ESM (+0.33). The extra
  +0.07 that ESM extracts comes from learned representations the prompted model does not
  recover in context, from features *or* from raw sequence. (Caveat: the raw condition used
  one truncated sequence and K = 8 anchors; a fuller raw presentation is untested.)

**Takeaway.** Prompted reasoning-from-sequence, once calibrated, is a reliable predictor at
the hand-feature/linear bar (ρ ≈ +0.27) but plateaus below the learned-embedding regressor.
Reaching or beating ESM (+0.33) via reasoning is the motivation for **training** a student
directly against the measured label (see `TRAINING.md`), where the policy can learn
representations rather than regress fixed in-context features.

---

## 8-grpo. Result 6 — training a student does not beat prompting it (`train_student.py`)

Calibration (Result 5) makes a frontier model a reliable in-context regressor at
the hand-feature/linear bar, but not past it. The obvious next question is
whether *training* a model to reason toward the label — rather than prompting it
— clears the embedding bar. We tested this directly with GRPO.

**Setup.** Qwen2.5-7B-Instruct + LoRA (r=16), TRL `GRPOTrainer`, one adapter per
family-CV fold, trained only on that fold's training families. Prompts are the
Result 5 calibration prompts built per fold, with few-shot anchors drawn only
from *training* families and never the query's own family, and the label
min-max normalized on the training fold's range — so no held-out family's label
enters any prompt or any reward. Reward is `1 - |pred - target|` plus a 0.1
bonus for a parseable `<answer>` block. Five folds x 2 epochs, 8 generations per
prompt, on V100S-32GB GPUs. Out-of-fold predictions are pooled over all 270
individuals and scored by the same function as every other predictor here.

**Result.** The trained student does not predict toughness.

| predictor | family-CV rho | partial given n_seqs | pred CV |
|---|---|---|---|
| GRPO student (Qwen2.5-7B, 5 folds x 2 epochs) | **+0.024** [-0.123, +0.158] | -0.002 | 0.317 |
| Untrained 7B base, in context | +0.102 [-0.052, +0.243] | +0.102 | 0.326 |
| Untrained 14B base, in context | +0.072 [-0.083, +0.216] | +0.076 | 0.324 |
| LLM calibrated, in context (Result 5) | +0.266 [+0.14, +0.38] | +0.237 | 0.43 |
| Composition / tools ridge | +0.26 | — | — |
| ESM-2 35M | **+0.328** | +0.29 | — |
| family-wise null (95th pct) | +0.23 | — | — |

Coverage is 270/270, so this is not a parsing artifact.

**Why it fails is base-model capability, not the optimizer or the reward.**
Training was healthy by every available diagnostic: no generation group ever had
zero reward variance, the KL to the reference policy rose as expected, and all
five adapters saved. But measured against its *own training prompts*, the student
only reaches the accuracy of a constant prediction: final training accuracy was
0.67-0.88 against a best-constant (median) baseline of 0.82-0.85, with two of five
folds *below* the baseline. It therefore never learned to condition on the
sequence at all — which rules out overfitting as well as under-training.

It is tempting to blame the reward's shape, since an absolute-error reward on
[0,1] labels lets a predictor that knows only the label distribution earn ~0.85.
That explanation is wrong, and the arithmetic is worth stating because the
mistake is natural: a GRPO group consists of several completions of a *single*
prompt, sharing one target, and the advantage is standardized within that group,
A = (r − mean r)/std r. A constant offset therefore cancels exactly, and a rank
transform of a reward that is already monotone in |pred − target| preserves the
advantage ordering identically. Reward shape is not the binding constraint here,
and switching to a rank- or percentile-based reward would leave the gradient
essentially unchanged (verifiable with `python3 toughness_reward.py`).

The binding constraint is the base model's ability to use the anchors at all. We
measured this directly, with no training: on the same per-fold prompts and the
same 270 individuals, the *untrained* 7B scores ρ = +0.102 [-0.052, +0.243] and
the untrained 14B ρ = +0.072 [-0.083, +0.216] — both CIs spanning zero, against
+0.27 for calibrated GPT-5.5 at test–retest +0.95. Two conclusions follow.
Training did not sharpen anything: the GRPO student (+0.024) does not beat its own
untrained base (+0.102), point estimate lower with heavily overlapping CIs. And
the gap to the frontier model is not a parameter-count gap in this range, since
doubling the base does not help. RL amplifies a capability the base model has; at
7-14B that capability is, within noise, absent, and ~136-237 prompts per fold
cannot install it.

**Reading.** Combined with Results 4 and 5, all three LLM routes are now
measured: prompted reasoning reaches <= ~+0.20, in-context calibration reaches
the hand-feature bar at +0.27, and RL training reaches +0.02. The negative
result for LLM reasoning on this benchmark is therefore not an artifact of
prompting — it survives training. Given the family-held-out ceiling of ~+0.26
(Result 2), ~200 training prompts per fold across 26 families is likely too
little signal to RL against regardless of reward design; a rank-based reward and
more families would both be prerequisites for a fair retest.

A methodological note for anyone reproducing this: our first full run was
invalidated by a scale mismatch — the prompt's anchors were shown in raw units
while the reward graded a normalized target, so the policy spent its capacity
learning a ~5x units conversion (reward climbing from 0.28, prediction spread
rising, rank unchanged). The corrected run scores no better, so the conclusion
is unchanged, but the failure mode is easy to miss: reward going up while rank
correlation stays flat is the symptom to watch for.

## 8. Discussion

**What is real.** Dragline **toughness** is predictable from MaSp sequence in a way that
generalizes to unseen families, at ρ ≈ +0.3, and three independent representations agree.
This is a modest but genuine, shortcut-controlled result, and it is the first on this
benchmark. Strain is a weaker echo of it; strength and E are not predictable at the family
level in this dataset.

**Why it is modest, and why reasoning didn't help.** The ceiling analysis shows the
individual-level target is intrinsically noisy (species-mean oracle ≈ +0.25) and that the
family-level signal is small for most properties. A 650M-parameter embedding does no better
than a 35M one, and amino-acid composition nearly matches both — so the bottleneck is the
*data*, not model capacity. Against that ceiling, an LLM's reasoning has little room to add
value, and empirically it adds none: it reaches at best the clade shortcut, copies the
regressor when shown it, and its one tool-driven gain was noise.

**Consequence for the reasoning-model program.** Earlier in this work no prompted LLM
condition reached the regressor bar, which left nothing above it to train toward. The
calibration result (§8-cal) changed that: a calibrated, sequence-only reasoning prompt
**matches the composition/tools regressors** (ρ ≈ +0.27, test–retest +0.95), establishing a
genuine reasoning predictor at the hand-feature bar — but it does **not** beat a linear model
of the same features, nor ESM (+0.33), whether it reasons from features or from raw sequence.
We then tested the obvious next step directly (§8-grpo) and it failed: a GRPO-trained 7B
student reaches ρ = +0.02, and diagnostics place the failure in the reward rather than the
optimizer — against its own training prompts the student only matches a constant prediction,
so it never learned to condition on the sequence at all. Two lessons follow for anyone
continuing this line. First, the natural diagnosis — that an absolute-error reward is the wrong
objective for a rank-scored benchmark — is **not** the explanation: GRPO standardizes advantages
within a single-prompt group, so a constant offset cancels and a rank-based reward preserves the
advantage ordering exactly. Reward redesign is not where the leverage is. Second, and this *is*
the constraint, **RL amplifies a capability the base model already has**. We tested this without
training: untrained open models score ρ = +0.10 (7B) and +0.07 (14B) in context, both CIs spanning
zero, where calibrated GPT-5.5 scores +0.27 — and the trained student (+0.02) does not beat its own
untrained base. Scaling 7B → 14B does not help, so the frontier gap is not about parameter count
here. We recommend this base-model in-context check (one GPU-hour, no training) as the gate before
any RL run on a benchmark like this one. Beyond that,
with a family-held-out ceiling of ≈ +0.26 and only 26 families, more measured families — not a
better training recipe — is the binding resource. The training
package (`TRAINING.md`, `build_training_data.py`, `toughness_reward.py`,
`train_student.py`, `eval_student.py`) is validated end-to-end on real GPUs and is reusable
for that retest.

**Limitations.**
- **Power.** 26 families ≈ 26 effective units under family-CV; CIs are ≈ ±0.12. Effects
  below ~0.1 are not resolvable. More families is the single highest-leverage improvement —
  but, contrary to what we assumed in an earlier draft, sequencing is *not* the route to
  them. SSDB has measured dragline for exactly 27 families, so recovering sequence for every
  measured-but-unsequenced individual adds one family (§7.2); meanwhile 49 families have
  sequence records and no measured silk. The constraint is fiber tensile testing.
- **Repeated species inflate the headline.** Labels are species means while rows are
  individuals, so 34 species appear more than once. Scoring one individual per species costs
  ≈ 0.07 ρ (toughness +0.32 → +0.24; §7.1). Both are reported; the per-species figure is the
  conservative one.
- **Terminal domains, not whole spidroins.** The sequences are spidroin N- and C-terminal
  domains with flanking repeat (§2.1), never full-length cores. We can no longer say the
  *input itself* is a clade marker: §7.3 removes the terminal domains and the toughness
  result survives (+0.32 → +0.30, still family-wise significant), while the domains alone do
  not reach the null at any cut length. What remains untested is the opposite extreme — a
  benchmark built on complete repetitive cores, which these data do not contain. The flanks
  here are partial repeat regions of median 279 aa, so how much *more* signal a full core
  would carry is an open question.
- **Partial transcripts.** Sequence counts and lengths reflect sequencing depth; we control
  for n_seqs but cannot fully remove assembly artifacts.
- **Two models, one reward.** We tested GPT-5.5 by prompting (four conditions, two samples
  for the key ones) and Qwen2.5-7B by GRPO training under a single, absolute-error reward.
  A different base model, SFT or a longer schedule could differ; this is evidence about one
  prompted frontier model and one trained open model, not a universal claim. One variant we
  can rule out analytically rather than leave open: a *rank-based* reward would change
  nothing, because a GRPO group is N completions of one prompt sharing one target and the
  advantage is standardized within that group, so any monotone transform of a reward in
  |pred − target| — a rank transform included — preserves the advantage ordering exactly.
- **MaSp only; dragline only.** Other spidroins and silk types are not modeled.
- **Training was run once, at one scale.** The GRPO result (§8-grpo) is a single 5-fold run
  at 2 epochs on a 7B model with LoRA. Its diagnostics argue base-model capability, not reward
  design, is the limiting factor: untrained open bases score +0.10 (7B), +0.07 (14B) and
  +0.10 (32B) in context, every CI spanning zero, so the scale curve is flat over a 4.5×
  parameter range, and the trained student lands below its own untrained base. SFT
  warm-starting and non-LoRA full fine-tuning remain untested.

**Suggested framing for a paper.** A shortcut-controlled benchmark for sequence→fiber-mechanics
prediction, with (i) explicit phylogenetic shortcut controls, (ii) a measurement-noise and
oracle ceiling analysis, (iii) strong embedding/composition/motif baselines, and (iv) a
head-to-head with reasoning LLMs, prompted, calibrated and RL-trained — reporting a real but modest toughness signal and
a clear negative result for prompted LLM reasoning, with the data ceiling as the explanation.

---

## 9. Reproducibility

All scripts have a standalone `__main__` smoke test (`python3 <file>.py`). Key commands:

```bash
# Denoised labels from SSDB
python3 ssdb_labels.py --hf silkome-full-idv-grouped.parquet --ssdb <ssdb_mechanical_properties.json> \
  --level species --out silkome-species-labels.parquet

# Ceiling analysis
python3 benchmark_ceiling.py --ssdb <ssdb.json> --data-path silkome-full-idv-grouped.parquet

# Regressor benchmark (family CV, species-mean labels, with ESM embeddings)
python3 species_model.py --data-path silkome-species-labels.parquet --cv family \
  --embeddings <esm_masp_*.npz> --permutations 300

# Coverage scoping: how many families could more sequencing add? (answer: one)
python3 ssdb_coverage.py --fetch --data-path silkome-species-labels.parquet

# Extended benchmark from SSDB's public FASTA (section 7.2). No API key needed;
# the FASTA is linked from https://spider-silkome.org/about
python3 extended_benchmark.py --fasta spider-silkome-database.v1.prot.fasta \
  --ssdb <ssdb_mechanical_properties.json> --data-path silkome-species-labels.parquet \
  --embeddings <esm_ext_all_*.npz> --cv family --subset all --pool species
#   --subset hf --pool individual   reproduces the published per-individual control
#   --dedup                         one row per species (section 7.1)

# Terminal domain vs repeat flank (section 7.3), with the cut-length sweep.
# Needs the same FASTA as section 7.2; embeds the variant sequences on first run.
python3 domain_split.py --fasta <spider-silkome-database.v1.prot.fasta> \
  --data-path silkome-species-labels.parquet --esm-model esm2_t12_35M_UR50D \
  --cv family --permutations 50 --sensitivity 80,100,160,200

# LLM traces (needs OPENAI_API_KEY) and scoring against the benchmark
python3 species_trace_generation.py --run                       # 270 x 4 conditions
python3 species_trace_generation.py --score species_traces.jsonl \
  --data-path silkome-species-labels.parquet --oof species_model_results_family_spmean_esm35M_oof.csv

# LLM replication / gain test
python3 species_trace_generation.py --run --sample 1 --conditions seq_only tools
python3 trace_gain_test.py species_traces.jsonl species_traces_rep1.jsonl

# Regenerate all figures from the committed result JSONs (needs matplotlib)
python3 make_figures.py          # writes figures/fig{1,2,3}_*.png
```

Figures read only committed aggregate result files
(`species_model_results_family_spmean_esm{35M,650M}.json`,
`benchmark_ceiling_results.json`, `llm_species_scores_2sample.json`); no dataset
or API key is needed to redraw them.

To build the typeset paper (`BENCHMARK.tex` + `BENCHMARK.pdf`) from this
Markdown, run `./build_pdf.sh` (needs `pandoc` and a `pdflatex` toolchain, e.g.
`texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended
lmodern`; no network). `BENCHMARK.md` is the source of record — edit it, then
rebuild.

Datasets (HF parquet, SSDB JSON, ESM caches) are gitignored — they are not ours to
redistribute; see `CLAUDE.md` for provenance and the full result log.
