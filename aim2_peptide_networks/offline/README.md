# Offline derivation scripts

These are **not** part of the module set and are deliberately excluded from
the regression loop in `CLAUDE.md`. They need third-party packages that the
rest of `aim2_peptide_networks/` does not, and they are run once by hand to
produce data that is then checked into a module as a verified table.

They are kept so the provenance of `simpson2025_moduli.VERIFIED_STRUCTURES`
is reproducible rather than merely asserted.

## `extract_simpson_tables.py`

Pulls tables out of the Simpson et al. 2025 supplementary `.docx` (stdlib
only — a `.docx` is a zip of XML).

```bash
curl -L -o supp.zip \
  'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11854865/supplementaryFiles'
unzip -j supp.zip 'ADMA-37-2415031-s001.docx' -d .
python3 -I extract_simpson_tables.py ADMA-37-2415031-s001.docx \
    ../../data/simpson2025_moduli.csv ../../data/simpson2025_author_splits.csv
```

Table 0 is the modulus data; table 1 is the authors' own six train/test splits.

## `derive_simpson_structures.py`

Derives `(sequence, N-cap, C-cap)` from each SMILES. **Needs RDKit**; install
it in a throwaway virtual environment rather than the project one, per the
dependency-isolation note in `CLAUDE.md`:

```bash
python3 -m venv /tmp/rdkit-venv && /tmp/rdkit-venv/bin/pip install rdkit
/tmp/rdkit-venv/bin/python -I derive_simpson_structures.py \
    ../../data/simpson2025_moduli.csv /tmp/decomp.json
```

Method: walk the peptide backbone, cut each side chain at its alpha carbon,
and match it against side chains extracted from reference amino acids by the
*same* function, so reference and target cannot drift. Every heavy atom must
be accounted for exactly once by backbone + side chains + caps; anything left
over is reported as a failure instead of guessed, which is how the three
non-peptide compounds (6, 34, 35) surfaced.

**The fragment must include the alpha carbon and the backbone nitrogen.**
Without them a bare side chain loses its attachment point, and valine's
isopropyl and proline's propyl both canonicalise to `CCC` — three carbons in
a chain either way. That collision relabelled every valine in the library as
proline, and nothing in the aggregate looked wrong: 32 of 35 compounds still
decomposed cleanly with every atom accounted for. It was caught only by
comparing against the eight compound names the SI's synthesis section gives.
If you change the extraction, re-run that comparison
(`simpson2025_moduli.verify_against_si_names`) before trusting the output.
