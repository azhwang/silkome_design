# MD handoff: HAp adsorption refit (state as of 2026-12-21)

## Where things stand

1. **First pass done, failed validation** (`runs/`, `results_md.txt`, README
   Results). Umbrella sampling of methyl phosphate, isobutyrate, acrylate
   trimer and HEMA on a frozen HAp (100)-type slab in TIP3P. No molecule
   displaced the first water layer; the experimental ranking
   (phosphate > carboxylate >> HEMA, direct Ca-O binding) was not reproduced.
2. **Root cause found, fixed in code (not yet re-tested):** HAp charges are
   scaled to 75 % of formal (ECC convention), but the adsorbate anions and
   Na+ were left at full charge, which over-hydrates the anions. `ecc.py`
   now scales every ionic group to 0.75 x formal (env `HAP_ECC=1`), and
   offers a Ca-O(anion) well-depth correction (`HAP_NBFIX_LAMBDA`).
3. **Calibration check written, started on CPU only:** `ion_pair.py` pulls a
   free Ca (same parameters as surface Ca) and one anion apart in water and
   compares the association free energy with measured Ca-acetate and
   Ca-H2PO4- constants (targets in the file's docstring). This is the ONLY
   fitting target; the surface ranking must stay an independent test. The
   CPU runs (`runs_ionpair/`, 22 windows x 0.5 ns) were too slow (~30
   ns/day) and are superseded by GPU runs.

## Run order

1. **Ion-pair check with ECC, lambda = 1.0**, both anions:
   `HAP_ECC=1 python ion_pair.py run isobutyrate --ns 0.5`
   (same for `methyl_phosphate`), then `python ion_pair.py analyze <name>`
   with `HAP_ECC=1` set. Compare `dG_rc6` with `target_dG`.
   Also check `ca_ow_peak_A` (experiment ~2.42 A) and `ca_cn` (6-8).
2. **If dG misses the target:** scan `HAP_NBFIX_LAMBDA` (e.g. 0.8-1.6) and
   pick the value that brings both anions within their target ranges. If no
   single lambda fits both, report that rather than forcing it.
3. **Surface re-run** with the chosen settings, 1 ns per window, into a new
   directory so the first pass is kept:
   `HAP_ECC=1 HAP_NBFIX_LAMBDA=<x> HAP_RUN_DIR=runs_ecc python run_adsorption.py run <name> --ns-per-window 1.0`
   for all four molecules, then `analyze` (figure goes to
   `../figures/md_adsorption_pmf_ecc.png`).
4. **Judge against experiment honestly**, update README Results, and the
   shared design doc's "Molecular dynamics" section. Only if the ranking
   holds, run full 10-MDP (`mdp`) on the larger slab (SLAB nx=3, nz=4,
   ~880 waters; re-run `calibrate` for the water count).

## GPU notes

- Both scripts pick the platform from env `OMM_PLATFORM`; `ion_pair.py`
  already honors it. `run_adsorption.py`'s `_sim()` still hardcodes CPU:
  switch it to read `OMM_PLATFORM` (and drop the Threads property for
  CUDA) before GPU runs.
- Runs are resumable (per-window npz + state checkpoint), so they fit
  walltime-limited or preemptable jobs: resubmit the same command.
- Environment: conda-forge `openmm>=8.6 openmmforcefields ambertools
  openff-toolkit rdkit packmol`, with the env's `bin` on PATH so `sqm`
  (AM1-BCC charges) is found. Verify `Platform.getPlatformByName("CUDA")`
  in a short job on the target GPU before submitting the batch.
