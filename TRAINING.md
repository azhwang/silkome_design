# Training package — sequence → toughness reasoning student (external GPU)

**Status: scaffolded, not run.** This container has **no GPU** (4 CPU / 15 GB), and the
teacher (GPT-5.5) is API-only, so the trained student must run on external hardware.
Everything here except the GPU step is built and self-tested in this repo.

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
| `build_training_data.py` | Emits `training_data.jsonl`: per-individual `idv, family, fold (5 family-grouped folds), toughness, toughness_norm∈[0,1], n_seqs, seq (longest MaSp), features`. |
| `calibration_pilot.py` | `build_prompt()` / `anchors_for_family()` — the **shared** calibrated prompt builder the trainer calls each step (anchors drawn only from training families → no eval leakage). `--features {tools,raw}`. |
| `toughness_reward.py` | `toughness_reward(completions, ground_truth)` = outcome accuracy (vs normalized toughness) + small format bonus. GRPO's group-relative advantage supplies the ranking pressure. |
| `staged_grpo_rewards.py` | Underlying reward primitives (`outcome_accuracy_reward`, …). |
| `species_model.py` / `llm_species_eval.py` | `family_folds()` + `score()` — the **eval**: family-CV within-fold Spearman + partial beyond n_seqs + family-wise permutation. Score the trained policy with the exact benchmark metric. |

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

**1. (Optional) SFT warm-start.** Distill calibrated teacher traces on the training folds
(generate with a reasoning-saving variant of `calibration_pilot.py`), SFT the student on
`prompt → <reasoning>…</reasoning><answer>{"toughness": …}</answer>`. This mainly teaches
the output format and calibrated numeric range; GRPO does the rest. Skippable if the base
model already follows the format.

**2. GRPO.** Per training fold (hold its families out), for each individual build the
calibrated prompt with `calibration_pilot.build_prompt(rep, anchors, features)` where
`anchors = anchors_for_family(family, train_df, reps, tough, k)` — **train families only**.
Sample G completions, reward with `toughness_reward`, optimize. Sketch (adapt to your TRL
version):

```python
from trl import GRPOConfig, GRPOTrainer
from toughness_reward import toughness_reward
# dataset rows: {"prompt": <calibrated prompt>, "ground_truth": {"toughness": <norm label>}}
cfg = GRPOConfig(num_generations=12, max_prompt_length=4096, max_completion_length=1024,
                 learning_rate=1e-6, bf16=True, beta=0.02,  # KL to the ref policy
                 per_device_train_batch_size=4, gradient_accumulation_steps=8)
trainer = GRPOTrainer(model="Qwen/Qwen2.5-7B-Instruct", reward_funcs=toughness_reward,
                      args=cfg, train_dataset=train_ds)   # + PEFT LoRA config
trainer.train()
```

`toughness_reward` reads the `ground_truth` dataset column via kwargs (TRL passes extra
columns through), so wire the normalized label into that column.

**3. Normalization (leakage).** `toughness_norm` in the dataset uses the *global* label
range for convenience. For a strictly clean reward, renormalize per fold on the training
families' min/max and keep the policy's target on that same range. The raw `toughness`
column is included so you can.

**4. Eval.** Run the trained policy (greedy or low-temp, calibrated prompt, anchors from
train families) over the held-out fold's individuals, parse `<answer>` → one prediction
per individual, assemble the OOF prediction vector across folds, then:

```python
from llm_species_eval import family_folds, score
res = score(pred, y, z, family_folds(df), df.family.values)   # same metric as the benchmark
```

Compare `res["rho_family_folds"]` / `partial_given_n_seqs` to ESM +0.33 / +0.29. Run the
family-wise permutation (as in `species_model.py`) before claiming significance.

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
