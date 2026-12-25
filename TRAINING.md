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

## Running it on MIT Engaging (Buehler lab GPUs)

**Access.** The lab reaches Engaging through an `engaging` SSH alias with ControlMaster
multiplexing that lives on **Alex's laptop** (auth is password + Duo, done once, socket lasts
~12 h — a step no agent can do). Neither this claude.ai sandbox (HTTPS-only egress, MIT not
allowlisted) nor a cloud session can SSH there directly; the `ssh engaging` commands must run
**on the laptop**. Two ways to drive it:
1. **Attach the laptop** (Claude desktop app → Settings → Claude Code → Remote Control → share
   a folder). Then a session runs every cluster command as
   `ssh -o BatchMode=yes engaging '<cmd>'` through the laptop's live socket.
2. **Alex runs the commands below**, pastes logs back, and I debug/tune.

**Every cluster command** (BatchMode so an expired socket fails fast instead of hanging):
```bash
ssh -O check engaging || echo "no socket -> run 'ssh engaging' + Duo first"
ssh -o BatchMode=yes engaging '<cmd>'
```
`nohup` long login-node work to a log (if the laptop sleeps the socket dies and takes any
foreground command with it).

**Partition / hardware.** Default `-p sched_mit_buehler_gpu -A mit_general` (3 lab nodes,
24× **V100S-PCIE-32GB**, 12 h walltime, no preemption, no per-user cap). Check load first —
`squeue -p sched_mit_buehler_gpu` (jaime528's chained fleets often fill it). Fallbacks:
`mit_normal_gpu` (6 h hard) or `mit_preemptable` (48 h, killable → needs `--requeue` +
checkpoint/resume).

**V100S gotchas (baked into the harness):**
- **sm_70 → fp16, not bf16.** V100S has no bf16; pass `--dtype fp16` (the harness default).
- **sm_70 torch.** CUDA-13 wheels dropped sm_70 ("no kernel image"). Use **torch 2.6.0+cu124**.
  The lab already has it: env `/orcd/scratch/orcd/007/azhwang/envs/silkome-v100`
  (py3.11 + torch 2.6.0+cu124 + fair-esm). Install trl/peft/datasets/accelerate **into that
  env, on scratch** (home is 191/195 GB — never install there). Verify in a JOB (empty on the
  login node): `python -c "import torch; print(torch.cuda.get_arch_list())"`.
- Nodes rebuilt Dec 2026 → Rocky 8.10 / glibc 2.28 / driver 580.196; ignore any CentOS-7 /
  glibc-2.17 lab guide.

**Workflow** (sync + submit; don't edit on the login node; propose any scancel/deletion first):
```bash
# 0. from the laptop: push this branch, then pull on scratch
ssh -o BatchMode=yes engaging 'cd /orcd/scratch/orcd/007/azhwang/silkome_design 2>/dev/null \
  && git fetch && git checkout claude/admiring-fermat-ojg80m && git pull \
  || git clone <repo-url> /orcd/scratch/orcd/007/azhwang/silkome_design'
# sp_labels.parquet is gitignored (species-mean labels from ssdb_labels.py) -> rsync it over
# rsync -e 'ssh engaging' sp_labels.parquet engaging:/orcd/scratch/orcd/007/azhwang/silkome_design/

# 1. one-time: add trainer deps to the V100 env (on scratch)
ssh -o BatchMode=yes engaging '/orcd/scratch/orcd/007/azhwang/envs/silkome-v100/bin/pip \
  install "trl>=0.14" "peft>=0.13" "transformers>=4.48" "datasets>=3.0" accelerate'
```

**sbatch** (`train.sbatch`; absolute env python, no conda in batch shells):
```bash
#!/bin/bash
#SBATCH -J silk-grpo -p sched_mit_buehler_gpu -A mit_general
#SBATCH --gres=gpu:1 -c 8 --mem=64G -t 12:00:00
#SBATCH -o grpo_fold%a_%j.log --array=0-4
cd /orcd/scratch/orcd/007/azhwang/silkome_design
PY=/orcd/scratch/orcd/007/azhwang/envs/silkome-v100/bin/python
$PY -c "import torch; print('arch', torch.cuda.get_arch_list())"   # expect sm_70 present
$PY train_student.py --data-path sp_labels.parquet --fold $SLURM_ARRAY_TASK_ID \
    --model Qwen/Qwen2.5-7B-Instruct --dtype fp16 \
    --per-device-batch-size 1 --grad-accum 16 --num-generations 8 \
    --output-dir runs/fold$SLURM_ARRAY_TASK_ID
# submit: ssh -o BatchMode=yes engaging 'cd .../silkome_design && sbatch train.sbatch'
```
Sizing on 32 GB V100S: a 7–8B student fits with **LoRA + fp16**, small per-device batch and
high grad-accum (defaults above); drop `--num-generations` or add 4-bit base if OOM. vLLM on
V100 needs `dtype=float16`; without vLLM, TRL falls back to HF generate (slower, fine). Then
eval each fold's adapter (`eval_student.py --generate ... --dtype fp16`) and `--score`.

## Validated on Engaging (smoke run, 2026-12-23)

A 1-fold smoke (`--array=0 --export=ALL,EPOCHS=0.3,NGEN=4`) ran to completion on
node1230-c1 (job 34163762): **11 steps in 983 s, `saved adapter -> runs/fold0`**.
Confirmed working: sm_70 kernels, fp16 base (14.2 GiB), fp32 LoRA adapters (40.4M),
generation -> reward -> backward -> adapter save.

Observed metrics (untrained base, NGEN=4): `reward` 0.28-0.78, `reward_std`
0.26-0.45, `frac_reward_zero_std` **0** (every group carries gradient signal),
`completions/mean_length` 225-276 with <=12% clipped at 512, `step_time` 73-93 s
(avg 89), `kl` ~1.5e-5, `grad_norm` ~0.22 (stable).

**Eval path validated (job 34186897).** `eval.sbatch --array=0` generated all 134
held-out fold-0 individuals in ~28 min (~13 s each) and scored:
`coverage 134/134`, `rho 0.013`, `pred_cv 0.207` (fold 0 only; the matched
all-270 base number is +0.102, see the full-run result section). Read it as:

* **Format following is perfect** -- every completion yielded a parseable
  `<answer>{"toughness": ...}</answer>`, so **no SFT warm-start is needed**.
* `rho ~0` is expected and carries no information: a 0.3-epoch adapter is
  effectively the base model, scored on one fold.
* **`pred_cv 0.207` vs label CV 0.48 is the pre-training baseline**: the untrained
  student compresses its predictions toward the mean, the same pathology seen in
  uncalibrated GPT-5.5 (CV 0.1-0.2) that few-shot calibration fixed (CV 0.43).
  If GRPO is working, pred_cv should climb toward ~0.4-0.5 as rho rises; if rho
  rises while pred_cv stays ~0.2, be suspicious of a shortcut.

**Throughput.** One optimizer step = `PDBS x GA` = 16 completions regardless of
NGEN, so step time is ~89 s either way and total cost scales as
`prompts x epochs x NGEN / 16` steps. At NGEN=8, 2 epochs: fold 0 (136 train
prompts) ~136 steps ~3.4 h; the largest folds (~237) ~237 steps ~5.9 h. Both fit
the 12 h walltime, and the 5 folds run concurrently as an array -- **vLLM is not
required**.

**Learning rate.** `kl` ~1e-5 after 11 steps at `lr=1e-6` means the policy barely
moved. LoRA tolerates a higher LR than full fine-tuning, so the real run should
raise it (`LR=5e-6` env knob in `train.sbatch`) and watch that `kl` grows into the
1e-3..1e-2 range without `reward_std` collapsing.

### Five failures hit on the first real run (all fixed in-repo)

1. **trl 1.20 dropped `GRPOConfig.max_prompt_length`** -> removed (prompts are
   ~5.9k chars, nothing to truncate).
2. **fp32 weights.** `GRPOConfig(fp16=True)` only enables autocast; TRL loaded
   Qwen-7B at fp32 (~28.4 of 31.7 GiB) -> `train_student.py` now loads the base at
   `dtype=float16` itself and upcasts LoRA params to fp32.
3. **Hub kernels.** `set_use_kernels()` -> `kernelize()` fetches
   `kernels-community/rotary` and raises on unverified publisher trust.
   `USE_HUB_KERNELS=NO` gates only a different helper, so `disable_hub_kernels()`
   replaces `kernelize` with a no-op. Deliberately NOT fixed with
   `trust_remote_code=True`, which would execute third-party code on lab nodes.
4. **Activation memory** -> gradient checkpointing on by default, completions
   capped at 512, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
5. **Buffered logs.** A running job's SLURM log stayed empty until it crashed,
   making healthy runs look hung -> `PYTHONUNBUFFERED=1`.

Note: transformers warns that `gradient_checkpointing`/`_kwargs` are deprecated in
favour of `activation_checkpointing`; still honoured, worth renaming under a
version guard eventually.

## Full run result (2026-12-25) — NEGATIVE

Array 34373159, five folds x 2 epochs, `LR=5e-6 NGEN=8 EPOCHS=2.0 GENBATCH=8`.
All five finished inside the 12 h walltime (6:09 for fold 0's 136 steps, 10:23
to 11:08 for the ~236-step folds, ~165 s/step). Eval array 34329046-equivalent
covered 270/270 individuals.

| metric | value | bar |
|---|---|---|
| `rho_family_folds` | **+0.024** [-0.123, +0.158] | ESM-2 35M +0.33 |
| `partial_given_n_seqs` | -0.002 | ESM-2 partial +0.29 |
| `pred_cv` | 0.317 | label CV 0.48 |
| coverage | 270/270 | — |

The CI spans zero. Full numbers, including the retracted first run, are in
`student_grpo_results.json`.

**This is not an optimization failure.** `frac_reward_zero_std` was 0 on every
logged step (every group carried signal), `kl` rose to 0.003-0.0097 at lr 5e-6,
`reward_std` held at 0.2-0.47, and all five adapters saved. The student simply
never learned to condition on the sequence, even on its own training prompts:

| fold | n_train | best-constant (median) reward | final train accuracy |
|---|---|---|---|
| 0 | 136 | 0.820 | 0.673 |
| 1 | 236 | 0.852 | 0.850 |
| 2 | 237 | 0.849 | 0.884 |
| 3 | 237 | 0.851 | 0.871 |
| 4 | 234 | 0.849 | 0.695 |

(accuracy = logged reward - the 0.1 format bonus). Folds 1-3 only matched a
constant median prediction and folds 0/4 came in below it, which rules out
overfitting as well as under-training.

**Do NOT reach for a rank-based reward.** The obvious diagnosis -- that an
absolute-error reward is wrong for a rank-scored benchmark -- is incorrect, and
it is worth being precise about why. A GRPO group is `num_generations`
completions of a SINGLE prompt, sharing one target, and the advantage is
standardized within that group, `A = (r - mean r) / std r`. So a constant reward
offset cancels EXACTLY, and a rank transform of a reward already monotone in
|pred - target| preserves the advantage ordering identically. Run
`python3 toughness_reward.py` to see both checks. Reward shape is not the
limiting factor and a rank/percentile reward would burn ~11 GPU-hours to
reproduce this same number.

**The actual constraint is base-model capability -- now measured, not inferred.**
Run with `ADAPTER=none` (no training, ~1 GPU-hour, 100% parse rate), on the same
per-fold prompts and all 270 individuals:

| base model (untrained) | rho | partial | pred_cv |
|---|---|---|---|
| Qwen2.5-7B-Instruct | +0.102 [-0.052, +0.243] | +0.102 | 0.326 |
| Qwen2.5-14B-Instruct | +0.072 [-0.083, +0.216] | +0.076 | 0.324 |
| (GRPO-trained 7B, for comparison) | +0.024 [-0.123, +0.158] | -0.002 | 0.317 |

Both base CIs span zero. Two conclusions: the trained student does **not** beat
its own untrained base, so GRPO sharpened nothing; and scaling 7B -> 14B does not
help, so the gap to calibrated GPT-5.5 (+0.27) is not a parameter-count gap in
this range. A 32B probe is a poor bet against a flat-to-declining trend (and
needs `QUANT=1`, untested on sm_70). **No further RL on this benchmark is
justified.**

An earlier note in this file cited "+0.013" for the untrained 7B: that was fold 0
ONLY and is superseded by the matched 270-individual number above.

Reproduce with:

```bash
sbatch --export=ALL,MODEL=Qwen/Qwen2.5-7B-Instruct,ADAPTER=none,PREDS_DIR=preds_base7b eval.sbatch
```

**Recommendation for any future RL attempt, here or on another protein family:**
run this base-model in-context check FIRST. It costs ~1 GPU-hour against ~50 for
a 5-fold training run, and it answers the only question that matters before
training -- whether the base model has a capability worth sharpening.

### Retracted first run (array 34201999)

`build_fold_dataset` showed the prompt's few-shot anchors as RAW toughness
(fold 0: mean 0.103, range 0.005-0.233) while `ground_truth` was min-max
normalized to [0,1] (mean 0.504) — and the prompt tells the model to answer "on
the same scale" as the anchors. A row with raw toughness 0.128 was rewarded for
answering 0.540. The policy spent its capacity learning that ~5x units
conversion: step-1 reward 0.28 climbing to ~0.9, `pred_cv` 0.207 -> 0.321, rho
+0.053 [-0.086, +0.176]. Fixed in 597bdee by normalizing the anchors with the
same training-fold `lo`/`hi`; the diagnostic is that step-1 reward then starts
at 0.63-0.91 instead of 0.28. The corrected run scores no better, so the bug
was not the cause of the negative result. `calibration_pilot.py` was never
affected (anchors and labels both raw, scored by rank), so its +0.27 stands.
Adapters and predictions are kept on the node as `runs_scalebug_34201999/` and
`preds_scalebug_34201999/`.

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
