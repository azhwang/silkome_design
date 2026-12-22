# Training package — sequence → toughness reasoning student (external GPU)

**Status: scaffolded and CPU-dry-run-validated, not yet trained.** This claude.ai container
has **no GPU** (4 CPU / 15 GB) and the teacher (GPT-5.5) is API-only, so the student trains
on the **lab GPU node** (see "Running it on the lab GPU node" below). Everything except the
GPU forward/backward is built and self-tested here; `--dry-run` exercises the full data +
prompt + reward + scoring path on CPU.

## The target, stated honestly

From the benchmark (`BENCHMARK.md`): on family-held-out CV with species-mean labels,
**toughness is the only property with a sequence signal that generalizes across
families** (ESM-2 +0.33, composition/tools +0.26); strain is a weak second; **strength
and E have no between-family signal** (a data ceiling — don't train for them on this
data). The leave-one-out species-mean oracle caps *any* sequence predictor at ≈ +0.33.

So the realistic goal is: **a reasoning student that predicts toughness from sequence at
≥ +0.33 family-CV**, i.e. matches or edges past ESM while producing an interpretable,
transferable rationale (the thesis — the *reasoning* should carry to other protein
families where a silk-specific ESM head would not).

### Why train at all (what the calibration pilot showed)

`calibration_pilot.py` established that few-shot calibration lifts prompted GPT-5.5 from
~+0.12 to **+0.258** on toughness (partial +0.229), matching the composition/tools
regressors and fixing the prediction compression — but it does **not** beat a ridge on
the same 12 features (+0.28) or ESM (+0.33). The LLM, prompted, becomes an in-context
*regressor* on the features it is shown. Training is the lever to push past that: let the
policy reason over the **raw sequence** and optimize directly against the measured label,
so it can extract signal a linear model of hand-features misses. (If the raw-sequence
pilot — `calibration_pilot.py --features raw` — already clears +0.33 without training,
revisit whether training is needed.)

## What's in the package (all runnable here, no GPU)

| File | Role |
|---|---|
| `train_student.py` | **GRPO trainer for one fold** (TRL `GRPOTrainer` + PEFT LoRA). `--dry-run` validates data+reward on CPU with no GPU libs. |
| `eval_student.py` | **Generate on the held-out fold + score family-CV** (`--generate` / `--score`), directly comparable to ESM. `--dry-run` oracle-checks scoring. |
| `build_training_data.py` | `build_fold_dataset(df, fold, k, features)` → leakage-safe per-fold `{prompt, ground_truth, split}` rows (used by both harnesses); also emits a flat `training_data.jsonl`. |
| `calibration_pilot.py` | `build_prompt()` / `anchors_for_family(..., allowed_families=train)` — the **shared** calibrated prompt builder (anchors from training families only → no eval leakage). `--features {tools,raw}`. |
| `toughness_reward.py` | `toughness_reward(completions, ground_truth)` = outcome accuracy (vs normalized toughness) + small format bonus. GRPO's group-relative advantage supplies the ranking pressure. |
| `staged_grpo_rewards.py` | Underlying reward primitives (`outcome_accuracy_reward`, …). |
| `requirements-train.txt` | Pinned GPU-node deps (torch/trl/peft/transformers/vllm). Fresh venv on the node; not needed for dry-runs. |
| `species_model.py` / `llm_species_eval.py` | `family_folds()` + `score()` — the **eval** metric, reused by `eval_student.py --score`. |

## Infra

- **1× A100/H100 (40–80 GB)**, bf16. A 7–8B student with LoRA (r=16) and GRPO (G=8–16
  samples/prompt) fits comfortably; full fine-tune wants 80 GB.
- Student: an open, reasoning-capable, trainable model — e.g. **Qwen2.5-7B-Instruct** or
  **Llama-3.1-8B-Instruct**. (GPT-5.5 is teacher/eval only; it cannot be RL-trained by us.)
- Stack: TRL `GRPOTrainer` + PEFT LoRA + vLLM for generation. Pin versions in a fresh env
  (the repo's dependency-isolation note applies).

## Recipe

**0. Data.** `python3 build_training_data.py --data-path sp_labels.parquet --out training_data.jsonl`
(species-mean labels from `ssdb_labels.py`). 270 individuals, 26 families, 5
family-grouped folds. Note the imbalance: fold 0 is all Araneidae (134), fold 4 all
Theridiidae (36), folds 1–3 are mixed small families — pick eval folds accordingly.

The harness is written and CPU-dry-run-validated: **`train_student.py`** (GRPO, one fold)
and **`eval_student.py`** (generate on the held-out fold, then score family-CV). Both build
their prompts/anchors/normalization from `build_training_data.build_fold_dataset()` — the
same leakage-safe calibrated task the pilot validated (anchors from training families only;
label min-max normalized on the **training** fold's range). The reward is `toughness_reward`.

**1. Smoke-test the wiring (CPU, seconds, no GPU libs):**
```bash
python3 train_student.py --dry-run --data-path sp_labels.parquet --fold 0
python3 eval_student.py  --dry-run --data-path sp_labels.parquet --fold 0   # oracle rho=1.0
```

**2. (Optional) SFT warm-start.** Distill calibrated teacher traces on the training folds
(a reasoning-saving variant of `calibration_pilot.py`) and SFT the student on
`prompt → <reasoning>…</reasoning><answer>{"toughness": …}</answer>`. Teaches the format +
calibrated range; GRPO does the rest. Skippable if the base model already follows the format.

**3. GRPO, per fold** (hold its families out; train all 5 for a full OOF vector):
```bash
for f in 0 1 2 3 4; do
  python3 train_student.py --data-path sp_labels.parquet --fold $f \
      --model Qwen/Qwen2.5-7B-Instruct --output-dir runs/fold$f
done
```
Defaults: LoRA r=16 (all-linear), G=12 generations, lr 1e-6, KL β=0.02, bf16, 2 epochs —
all CLI-overridable. `toughness_reward` reads the `ground_truth` column via TRL's kwargs.

**4. Eval + score** (same metric as every benchmark model):
```bash
for f in 0 1 2 3 4; do
  python3 eval_student.py --generate --data-path sp_labels.parquet --fold $f \
      --model Qwen/Qwen2.5-7B-Instruct --adapter runs/fold$f --out preds/fold$f.jsonl
done
python3 eval_student.py --score --data-path sp_labels.parquet --preds 'preds/fold*.jsonl'
```
Prints `rho_family_folds` / `partial_given_n_seqs` next to the bars (ESM +0.33, comp/tools
+0.26, null95 +0.23). Run the family-wise permutation (as in `species_model.py`) before
claiming significance.

## Running it on the lab GPU node

**This claude.ai sandbox cannot reach internal lab hosts** (restricted egress, no cluster
creds), so I can't SSH in and launch jobs directly. Two ways to run with my help:

1. **You run it, I drive.** Clone this branch on the node, copy `sp_labels.parquet` there
   (it's gitignored — it's the species-mean label file from `ssdb_labels.py`), install
   `requirements-train.txt` in a fresh venv, and run the commands above. Paste logs/errors
   back here and I'll debug and tune configs.
2. **A Claude session on the node.** If you launch Claude Code *on* the lab node (or a login
   node with the GPU partition reachable), that session has the GPU + filesystem and can run
   the harness end to end. This repo + the scripts are all it needs.

**SLURM** (adapt partition/account/VRAM):
```bash
#!/bin/bash
#SBATCH -J silk-grpo -p gpu --gres=gpu:1 -c 8 --mem=64G -t 12:00:00
source ~/venvs/silk-train/bin/activate
cd $SLURM_SUBMIT_DIR
python3 train_student.py --data-path sp_labels.parquet --fold $1 \
    --model Qwen/Qwen2.5-7B-Instruct --output-dir runs/fold$1
# submit: for f in 0 1 2 3 4; do sbatch this.sbatch $f; done
```
Sizing: a 7–8B student with LoRA + vLLM rollouts fits on **one 24–40 GB GPU**; 80 GB gives
headroom for G=16 and longer completions or a full fine-tune. If VRAM is tight, add
`--per-device-batch-size 1 --grad-accum 16` and/or 4-bit base (bitsandbytes).

## Risks / expectations

- **Ceiling:** +0.33 is the oracle cap; a win is *reaching* it via reasoning, and the
  transfer value is the method generalizing to a new protein family (pipeline Stage 4),
  not a higher silk number.
- **Reward hacking:** the format bonus is small (0.1) and outcome dominates; still watch
  for degenerate constant outputs — GRPO's group baseline should punish them, but monitor
  prediction CV (healthy ≈ 0.4–0.5, matching the labels; collapse ≈ compression returning).
- **Small data:** 26 families → few eval families per fold; expect noisy fold scores and
  report CIs + the permutation test, not a point estimate.
- **Don't train strength/E** on this data — no family-generalizable signal exists to learn.
