# Scoping: can more sequencing add families to the benchmark?

**Status: scoped, with a negative answer and a redirect. 2026-12-26.**

## The question

Every modelling lever tried has returned empty (embedding scale, stacking,
pooling, weak-label transfer), and the ceiling analysis says the constraint is
the data: under family-held-out CV only 0.26 of toughness variance lies between
families, and with 26 families the family-wise permutation null sits at +0.23
against a best model of +0.33. The standing proposal was therefore to assemble
transcriptomes from the Spider Silkome Database's SRA/TSA links to add families.

Because the protocol holds out whole families, the only number that matters is
**how many new families** this would buy — not how many new individuals.

## What the SSDB API actually contains

Pulled from `https://spider-silkome.org/api/{mechanical_properties,organisms,
individuals}` (public, no key, 25 records/page; `ssdb_coverage.py --fetch`
reproduces it):

| | count |
|---|---|
| dragline measurements with all four properties | 391 |
| **families with any measured dragline** | **27** |
| organism (species) records in the database | 1,098 |
| families among organism records | 76 |
| benchmark: sequenced **and** measured individuals | 270 |
| benchmark families / genera / species | 26 / 111 / 221 |
| measured but **not** in the benchmark | 121 individuals |

## Finding 1 — the ceiling is +1 family, and it is set by measurement

A family can only enter a supervised benchmark if it has **both** a sequence and
a measured fiber label. SSDB has measured dragline for exactly **27 families**.
The benchmark already has **26**. So sequencing every remaining measured
individual — all 121 — yields:

- **+1 family** (Linyphiidae, 2 individuals): 26 -> 27
- +52 genera (111 -> 163) and +36 species
- +121 individuals (270 -> 391, +45%)

The family ceiling is a property of the **measurement** side, not the sequence
side, so no amount of assembly work can move it past 27. Going from 26 to 27
families does not change the power situation: the permutation null is driven by
how many independent clades the CV can hold out, and one more clade of two
individuals is noise.

Worse for the proposal's stated purpose, the 121 are concentrated in the
**already-dominant** clade — 71 Araneidae, then 14 Tetragnathidae, 10
Theridiidae — so they deepen the existing imbalance rather than broadening it.

## Finding 2 — the real gap is measurement, by a factor of three

SSDB holds organism records for **76 families** but measured dragline for only
**27**. That is **49 families present in the database with no measured silk at
all** (151 species records). The sequence side is roughly three times richer than the
label side.

So the binding constraint on this benchmark is not bioinformatics. It is
**fiber mechanical testing**: to get beyond 27 families someone has to pull and
tensile-test dragline from families that have never been measured. That is wet
lab work, and it is the correct ask to take to a collaborator (SSDB is the
Arakawa/Numata lineage) rather than a pipeline to build here.

Two caveats on this number, stated because they bound how far it can be pushed:
SSDB's `ncbi_url` field is a **taxonomy-browser link, not a sequence
accession** (48 of the 49 carry one), so the organism list proves taxonomic
coverage, not that assembled spidroins exist for those families; and the packaged HF datasets do not
reach further than the benchmark does (`lamm-mit/silkome-masp` is 1,033 MaSp
sequences across only **17** families — a subset, not a superset). Whether
sequence genuinely exists for the 49 is therefore unverified, and moot while
they have no labels.

## Options

**A. Link the 121 measured-but-unsequenced individuals.** Gains +45% n and +52
genera, no new families. Would strengthen the **genus**-level evaluation, which
is already the stronger operational number (ESM-2 toughness +0.349 genus vs
+0.331 family), and would shrink every CI. Effort is moderate but real: SSDB
exposes no sequences through its API, so this means going to the Silkome
BioProject at NCBI, assembling or retrieving per-individual transcriptomes, and
annotating spidroins well enough to match the existing MaSp extraction. It does
**not** address the family ceiling, so it buys precision, not reach.

**B. New mechanical measurements.** The only route to >27 families, and the
only one that raises the ceiling. Out of this repo's hands; the right form is a
collaboration request naming the 49 sequence-only families.

**C. Stop here.** The benchmark's two findings both stand on the current data
and neither needs more families to be reportable.

## Recommendation

**Do not build the assembly pipeline for the purpose of adding families** — it
cannot add them. If the genus-level numbers are wanted as the headline (a
defensible choice, since genus CV retains 0.61 of toughness variance between
groups versus 0.26 for family), option A is worth its cost; otherwise option C,
and carry finding 2 to whoever can measure new silk.

## Reproducing

```bash
python3 ssdb_coverage.py                                        # self-test, no network
python3 ssdb_coverage.py --fetch --data-path sp_labels.parquet   # live API
```

Writes `ssdb_coverage.json`. The pulled API records are cached as
`ssdb_{mechanical_properties,organisms,individuals}.json` and are gitignored,
like the other external datasets.
