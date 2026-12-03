# DN-GIC modeling

Physics models for the DN-GIC (dual-network, self-adhesive glass ionomer)
design. This folder is separate from the silk reasoning pipeline in the
repo root and shares no code with it.

**Status:** first-pass models, verified against exact solutions. All
material inputs are approximate literature ranges recalled from memory,
not sourced measurements (see `materials.py`). Conclusions come from Monte
Carlo sweeps over those ranges. Treat absolute numbers as indicative and
the trends, rankings and tolerances as the useful output.

## Setup and running

```bash
pip install -r requirements.txt
python3 fe_shrinkage.py > results_fe_shrinkage.txt   # ~5 min; also writes figures/
python3 optics_cure.py > results_optics.txt          # ~1 s
python3 materials.py       # prints the parameter table
```

Saved outputs: `results_fe_shrinkage.txt`, `results_optics.txt`,
`results_sweep.npz`, `figures/`.

## Model 1: shrinkage and water-expansion stress (`fe_shrinkage.py`)

2D plane-strain finite-element model (written from scratch, bilinear
quads) of a molar section with a 4 x 4 mm bonded cavity. The restorative
shrinks in increments while its modulus builds during cure (only post-gel
shrinkage counts), then swells in water over 7 days while it softens.
Outputs: interface normal stress (tension pulls the bond apart: gaps,
microleakage, secondary caries) and cusp deflection.

**Verification**

| Check | Result |
| --- | --- |
| Clamped block, exact sigma = -E eps*/(1-2nu) | error 3e-16 |
| Circular inclusion vs exact elasticity solution | 1.3 % (plate at 8 radii); 0.55 % at 16 radii, so the residual is plate size |
| Mesh convergence, h = 0.1 / 0.05 / 0.025 mm | wall mean 4.56 / 4.60 / 4.60 MPa; cusp 35.70 / 35.69 / 35.69 um |

**Baseline materials (point estimates)**

| Material | Interface tension right after cure, 95th pct (MPa) | Mean wall stress at 7 days (MPa) | Cusp closing after cure (um) | Cusp closing at 7 days (um) |
| --- | --- | --- | --- | --- |
| Conventional composite, single 4 mm bulk | 16.3 | +2.4 | 35.8 | 20.1 |
| Bulk-fill composite (addition-fragmentation) | 8.7 | +0.9 | 21.0 | 8.0 |
| Resin-modified GIC (HEMA) | 11.5 | -3.8 | 33.3 | -30.8 (pushed apart) |
| Conventional GIC | 2.1 | -2.7 | 5.7 | -20.4 |

These rank as clinical experience suggests: bulk-fill halves composite
stress, and HEMA-based resin-modified GIC swells enough to push cusps
apart, consistent with reports of it cracking ceramic crowns. 2D plane
strain tends to overstate cusp deflection relative to 3D teeth.

**DN-GIC design result.** Resin fraction phi = resin share of the matrix
(0 = pure ionomer, 1 = all resin); properties interpolated between two
end-members (an assumption). Acceptance: early interface tension <= half
the bond strength, and 7-day mean wall stress within +/-3 MPa.

* Window: **phi = 0.45-0.75** meets both criteria in >= 90 % of draws;
  best **phi = 0.60** (98 %). There, early tension is 6.2 MPa (median),
  about 30 % below bulk-fill and 60 % below conventional composite, and
  walls end slightly compressed (-1.4 MPa) at 7 days, which helps seal.
* Pure ionomer (phi = 0) swells too much (fails the 7-day band in 75 % of
  draws); pure resin (phi = 1) builds too much early stress.
* Water expansion takes days, while gaps form at cure. So "near-zero net
  size change" is not sufficient as a target: early post-gel shrinkage
  must be low on its own.
* Required bond strength at phi = 0.60: **12.4 MPa median, 15.4 MPa at the
  95th percentile** (2x safety). The 20 MPa target is adequate; a plain
  glass-ionomer bond (3-8 MPa) is not, so the 10-MDP bonding route matters.
* What drives the uncertainty (Spearman rank correlation at phi = 0.60):

| Input | Early tension | 7-day wall stress |
| --- | --- | --- |
| Resin post-gel shrinkage | **0.84** | 0.31 |
| Ionomer hygroscopic expansion | -0.02 | **-0.68** |
| Stress retention in water (relaxation) | 0.04 | 0.47 |
| Ionomer post-gel shrinkage | 0.40 | 0.11 |
| Resin hygroscopic expansion | 0.04 | -0.38 |

  So the first measurements to make are: post-gel shrinkage of the
  resin phase (bonded-disk or strain-gauge), hygroscopic expansion of the
  HEMA-free ionomer network, and stress relaxation in water.

Figures: `figures/dngic_sweep.png`, `figures/field_*.png`.

## Model 2: optics and depth of cure (`optics_cure.py`)

Mie scattering (Bohren-Huffman, verified against the Rayleigh limit to
0.09 % and the large-sphere limit) for the bimodal 3 / 0.5 um glass at
50 vol %, camphorquinone absorption, and diffusion-theory light falloff.

* For a 4 mm light cure the glass must match the matrix refractive index
  within **|dn| <= 0.023** (0.015-0.033 depending on the cure threshold).
* At phi = 0.60 the matrix index is about 1.488 before cure and 1.501
  after. A glass at **n ~ 1.495** sits within +/-0.006 of both states, well
  inside the tolerance. Hitting it is a glass-composition problem
  (fluorine lowers the index, strontium raises it) that needs measured
  melts.
* Not modeled: the silica-gel shell that forms on glass particles during
  the acid-base set (a known cause of glass-ionomer opacity). This is the
  largest optical risk left and needs measurement.

Figure: `figures/optics_tolerance.png`.

## Known limits

* 2D plane strain, perfect bonding, linear elasticity with a simple
  relaxation factor; corner singularities excluded within 0.25 mm.
* Tooth moduli held fixed in Monte Carlo.
* DN-GIC end-member properties and the linear mixing rule are assumptions.
* Acceptance thresholds (2x safety, +/-3 MPa band, 10 % cure threshold)
  are judgment calls; change them in the code and re-run.

## Not yet modeled

* Molecular dynamics of polyacid and 10-MDP binding to hydroxyapatite.
* Ion and leachate release (fluoride, zinc, DMAHDM) by diffusion.
* Toxicity and antibacterial prediction from published data.
* Toughening from the dual network.
