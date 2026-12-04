# Molecular dynamics: how strongly DN-GIC's binding groups stick to tooth mineral

Question: how strongly do DN-GIC's chemical-bonding groups hold onto
hydroxyapatite (HAp), the mineral of enamel and dentin, in water? The
models compare the phosphate head of 10-MDP against the carboxylates of the
polyacrylic acid, with HEMA as a no-acid control.

## Method

* **Surface:** HAp (100)-type prism face, the dominant face of the long
  c-axis crystallites in enamel and dentin. 18.8 x 20.6 A face, 16.3 A
  thick, held frozen (rigid substrate), built by `hap.py` from the
  published crystal structure.
* **Water and ions:** 440 TIP3P waters (calibrated so the bulk region is at
  0.98-1.00 g/cm3) and Na+ counterions.
* **Molecules:** GAFF2 with AM1-BCC charges (AmberTools via
  openmmforcefields):
  * methyl phosphate (-1): the 10-MDP binding head;
  * isobutyrate (-1): one polyacrylate repeat unit;
  * acrylate trimer (-3): a short polyacid segment;
  * HEMA (0): the no-acid control.
* **HAp force field** (`hap_forcefield.py`):
  * reduced ionic charges, 75 % of formal (Ca +1.5, PO4 -2.25, OH -0.75);
  * GAFF-like Lennard-Jones for P, O and H;
  * the Ca size fitted to the experimental lattice (`validate_bulk.py`).
* **Free energy:** umbrella sampling on the binding group's height above
  the surface, 17 windows from 2 to 10 A, k = 20 kJ/mol/A^2, 0.25 ns each
  after 40 ps equilibration. OpenMM 8.6, 300 K, 4 fs time step with
  hydrogen mass repartitioning, PME with a 9 A cutoff. Profiles come from
  WHAM (`wham.py`); errors are half the difference between the first-half
  and second-half profiles.

## Validation

| Check | Result |
| --- | --- |
| Crystal built from recalled coordinates | Ca10(PO4)6(OH)2 per cell; density 3.153 g/cm3 (expt 3.16); P-O 1.53-1.57 A; Ca-O 2.35-2.41 A |
| Force-field Ca sigma scan, bulk NPT at 300 K, 1 bar | see table below |
| WHAM on a known 44 kJ/mol double-well potential | 0.7 kJ/mol RMS error |
| Bulk water density in the slab systems | 0.98-1.00 g/cm3 |
| Umbrella window spread | 0.35 A, matching sqrt(kT/k) |

Bulk lattice versus Ca sigma (experiment a = 9.424 A, c = 6.879 A,
density 3.16 g/cm3):

| Ca sigma (nm) | a (A) | c (A) | density (g/cm3) | Ca RMS displacement (A) |
| --- | --- | --- | --- | --- |
| 0.280 | 9.291 (-1.4 %) | 6.952 (+1.1 %) | 3.210 | 0.24 |
| **0.285 (chosen)** | **9.340 (-0.9 %)** | **6.999 (+1.7 %)** | **3.153** | **0.25** |
| 0.300 | 9.498 (+0.8 %) | 7.154 (+4.0 %) | 2.984 | 0.36 |
| 0.320 | 9.713 (+3.1 %) | 7.358 (+7.0 %) | 2.775 | 0.28 |

RMS displacements of 0.25 A are thermal vibration: the crystal stays
intact.

## Results

`results_md.txt`, `../figures/md_adsorption_pmf.png`. Free energy relative to
bulk water, kJ/mol (z = binding-group height above the top Ca/O plane):

| Molecule | At contact (~3 A) | Deepest well | Adsorption constant (A) |
| --- | --- | --- | --- |
| methyl phosphate (10-MDP head) | +13 to +22 | -2.5 +/- 0.6 at 5.8 A | +1.5 |
| isobutyrate (1 acrylate unit) | +5 | none above noise | -3.5 |
| HEMA (no acid) | +57 at 3.6 A | none | -4.0 |
| acrylate trimer (-3) | +79 at 3.6 A | -8.4 +/- 2.7 at 7.0 A | +13.8 |

**The model fails its validation test.** Experiment (XPS, AFM, adhesion
data) puts phosphate > carboxylate >> HEMA, with direct ionic Ca-O
binding. Here no molecule displaces the first water layer, which sits
0.5-2 A above the Ca plane at about twice bulk density. Contact is uphill
for all four; the only clear well is the trimer's, outer-sphere (water in
between), at 7 A. HEMA being weakest is the one point that agrees.

Likely causes, most probable first:

1. **Over-bound hydration layer.** Reduced charges (75 %) weaken
   Ca-phosphate and Ca-carboxylate pairing relative to Ca-water, and the
   Ca Lennard-Jones term was fitted only to the dry lattice, never to
   hydration. The fix is to fit Ca-water and Ca-carboxylate/phosphate
   pairs to known ion-pair or hydration free energies before re-running.
2. **Short sampling.** 0.25 ns per window is too short to see a bound
   water leave; the steep inner walls may be partly kinetic.
3. **Rigid, ideal surface.** Real enamel/dentin has steps, vacancies and
   carbonate, where acids bind first.

**Consequence for the design:** these runs do not yet support (or refute)
choosing 10-MDP over polyacid for the tooth bond; that choice still rests
on published experiment. The full-10-MDP batch is on hold until the force
field passes this check.

## Limits

* Fixed-charge, non-polarizable model; no chemical reaction. A true
  ionic-covalent Ca-phosphate bond or a calcium-salt precipitate (the
  10-MDP "nano-layering" seen experimentally) is beyond classical MD.
* Rigid, ideal, fully hydroxylated surface: no steps, defects, carbonate
  or collagen. Dentin bonding also involves collagen, not modeled here.
* Short sampling (0.25 ns per window, one surface patch). Lateral
  surface sites are sampled only as far as the molecule diffuses.
* Protonation states fixed (phosphate monoanion, carboxylates ionized),
  roughly pH 4-7. The glass-ionomer setting reaction starts far more
  acidic.
* Small molecules stand in for the polymer and full monomer. Full 10-MDP
  needs a larger surface (planned second batch).

## Running

```bash
python validate_bulk.py 0.28 0.285 0.30       # force-field calibration (~5 min each)
python run_adsorption.py calibrate            # water count
python run_adsorption.py run methyl_phosphate --threads 1 --ns-per-window 0.25
python run_adsorption.py analyze methyl_phosphate isobutyrate hema acrylate_trimer
```

Environment: conda-forge `openmm openmmforcefields ambertools openff-toolkit
rdkit packmol`. Put the environment's `bin` on PATH so AmberTools' `sqm`
is found for AM1-BCC charges.
