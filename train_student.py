#!/usr/bin/env python3
"""GRPO training harness for the sequence->toughness reasoning student.

Runs on a GPU node (see TRAINING.md). Trains ONE family-CV fold: the fold's
families are held out, the student is optimized by GRPO on the training families'
calibrated prompts against the measured (normalized) toughness, then the adapter
is saved for eval_student.py. Train all 5 folds (separate --output-dir each) for a
full family-held-out OOF prediction.

Design choices that matter:
  * Reward = toughness_reward (outcome accuracy + small format bonus). GRPO's
    group-relative advantage supplies the ranking pressure that fixes the
    compression seen at inference; no separate calibration reward is needed.
  * Prompts/anchors/normalization come from build_training_data.build_fold_dataset
    -> identical, leakage-safe task to the calibration pilot.
  * LoRA by default (fits a 7-8B student on a single 24-80 GB GPU).

The heavy stack (torch/trl/peft/transformers) is imported ONLY for a real run, so
--dry-run validates the data + reward wiring on CPU with nothing installed.

    python3 train_student.py --dry-run --data-path sp_labels.parquet --fold 0
    python3 train_student.py --data-path sp_labels.parquet --fold 0 \
        --model Qwen/Qwen2.5-7B-Instruct --output-dir runs/fold0
"""
import argparse
import importlib
import inspect
import sys

from build_training_data import build_fold_dataset
from toughness_reward import toughness_reward


def _completion_text(c):
    """TRL may hand completions as strings (standard prompts) or as message dicts
    (conversational). Normalize to text."""
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[-1], dict):
        return c[-1].get("content", "")
    if isinstance(c, dict):
        return c.get("content", "")
    return str(c)


def disable_hub_kernels():
    """Stop transformers fetching fused kernels from the HF Hub at model init.

    transformers' set_use_kernels() calls kernelize(), which resolves kernel repos
    (e.g. kernels-community/rotary) from the Hub and raises when it cannot verify
    publisher trust. The error suggests trust_remote_code=True, which would download
    and execute third-party kernel code on the cluster at every run, and the
    USE_HUB_KERNELS=NO env var only gates a different helper. Stock PyTorch kernels
    are fine for us, so replace kernelize() with a no-op wherever it is bound."""
    patched = []
    for modname in ("transformers.modeling_utils", "transformers.integrations.hub_kernels"):
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue
        if hasattr(mod, "kernelize"):
            mod.kernelize = lambda model=None, *a, **k: model
            patched.append(modname.rsplit(".", 1)[-1])
    return patched


def make_reward_fn():
    """Adapter so TRL's reward(prompts=, completions=, **cols) calls toughness_reward
    with normalized text completions and the ground_truth column."""
    def reward(completions=None, ground_truth=None, **kwargs):
        texts = [_completion_text(c) for c in completions]
        return toughness_reward(texts, ground_truth)
    reward.__name__ = "toughness_reward"
    return reward


def dry_run(df, fold, k, features):
    rows, (lo, hi) = build_fold_dataset(df, fold, k=k, features=features)
    train = [r for r in rows if r["split"] == "train"]
    assert train, "empty training split"
    # exercise the exact reward TRL will call, on real prompts + mock completions
    sample = train[:4]
    gts = [r["ground_truth"] for r in sample]
    mock_completions = [
        f'<reasoning>calibrating against the examples</reasoning>'
        f'<answer>{{"toughness": {r["ground_truth"]["toughness"]:.3f}}}</answer>'
        for r in sample
    ]
    reward = make_reward_fn()
    rewards = reward(prompts=[r["prompt"] for r in sample],
                     completions=mock_completions, ground_truth=gts)
    assert len(rewards) == len(sample) and all(x >= 1.0 for x in rewards), rewards
    bad = reward(prompts=["x"], completions=["no answer"], ground_truth=[gts[0]])
    assert bad[0] == 0.0
    med_prompt_chars = sorted(len(r["prompt"]) for r in train)[len(train) // 2]
    print(f"dry-run OK (fold {fold}, features={features}, k={k}): "
          f"{len(train)} train / {sum(r['split']=='eval' for r in rows)} eval; "
          f"label norm range [{lo:.3f},{hi:.3f}]; median prompt {med_prompt_chars} chars; "
          f"reward on exact-answer mock = {rewards[0]:.2f}, on garbage = {bad[0]:.2f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", default="sp_labels.parquet")
    ap.add_argument("--fold", type=int, default=0, choices=range(5))
    ap.add_argument("--features", choices=["tools", "raw"], default="tools")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--output-dir", default="runs/fold0")
    ap.add_argument("--dry-run", action="store_true",
                    help="CPU: validate data+reward wiring without torch/trl")
    # GRPO / LoRA knobs (sane single-GPU defaults; tune per TRAINING.md)
    ap.add_argument("--num-generations", type=int, default=12)
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--learning-rate", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.02, help="KL to reference policy")
    ap.add_argument("--per-device-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16",
                    help="V100S (sm_70) has NO bf16 -> fp16; use bf16 on Ampere+ (A100/H100)")
    # --- memory: a 7B + rollout KV-cache + 152k-vocab loss does NOT fit 32 GB raw ---
    ap.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True,
                    help="trade compute for memory; required to fit a 7B on a 32 GB V100S")
    ap.add_argument("--generation-batch-size", type=int, default=None,
                    help="completions prefilled at once during rollout. On V100 (sm_70) "
                         "SDPA falls back to the math backend, which materializes the "
                         "full LxL attention matrix, so the rollout prefill is the OOM "
                         "spike; set this below PDBS*GA to chunk it without changing the "
                         "effective optimizer batch.")
    ap.add_argument("--load-4bit", action="store_true",
                    help="QLoRA 4-bit base (needs bitsandbytes); further cut if fp16+checkpointing OOMs")
    args = ap.parse_args()

    from species_model import load_idv_grouped

    if len(sys.argv) == 1:  # bare invocation == synthetic dry-run (regression-loop smoke test)
        from species_model import synthetic_dataset
        dry_run(synthetic_dataset(n_genera=40, seed=3), 0, 8, "tools")
        return 0

    df = load_idv_grouped(args.data_path)

    if args.dry_run:
        dry_run(df, args.fold, args.k, args.features)
        return 0

    # ---- real run: heavy stack only here ------------------------------------
    from datasets import Dataset  # noqa: F401
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    rows, (lo, hi) = build_fold_dataset(df, args.fold, k=args.k, features=args.features)
    train_rows = [r for r in rows if r["split"] == "train"]
    train_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "ground_truth": r["ground_truth"]} for r in train_rows])

    cfg_kwargs = dict(
        output_dir=args.output_dir,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
        beta=args.beta,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        bf16=(args.dtype == "bf16"),
        fp16=(args.dtype == "fp16"),
        gradient_checkpointing=args.grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="epoch",
        report_to=[],
    )
    # Transformers' Hub "kernels" integration kernelize()s the model at train start,
    # fetching e.g. kernels-community/rotary, and hard-fails when it cannot verify
    # publisher trust. We do not need fused Hub kernels (stock PyTorch rotary is fine),
    # and enabling trust_remote_code would execute third-party code on the cluster, so
    # turn the integration off via whichever knob this transformers/TRL version exposes.
    _cfg_params = set(inspect.signature(GRPOConfig).parameters)
    for _key, _val in (("use_kernels", False), ("kernels_mode", None)):
        if _key in _cfg_params:
            cfg_kwargs[_key] = _val
    if args.generation_batch_size and "generation_batch_size" in _cfg_params:
        cfg_kwargs["generation_batch_size"] = args.generation_batch_size
    cfg = GRPOConfig(**cfg_kwargs)
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, task_type="CAUSAL_LM",
                      target_modules="all-linear")
    qconf = None
    if args.load_4bit:
        import torch
        from transformers import BitsAndBytesConfig
        qconf = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    _patched = disable_hub_kernels()
    print(f"Hub kernels disabled via no-op kernelize in: {_patched}")

    # Load the base model in half precision OURSELVES. GRPOConfig(fp16=True) only turns
    # on autocast; it does NOT set the weight dtype, so letting TRL load by name gives an
    # fp32 7B (~28.4 GiB) that cannot fit a 32 GB V100S -- the cause of the first OOMs.
    import torch
    from transformers import AutoModelForCausalLM
    _td = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    try:                      # transformers >=5 renamed torch_dtype -> dtype
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=_td, **(
            {"quantization_config": qconf} if qconf is not None else {}))
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=_td, **(
            {"quantization_config": qconf} if qconf is not None else {}))
    _gb = sum(p.numel() * p.element_size() for p in base.parameters()) / 1024 ** 3
    print(f"base model dtype={next(base.parameters()).dtype}, weights={_gb:.1f} GiB")

    trainer = GRPOTrainer(
        model=base,
        reward_funcs=make_reward_fn(),
        args=cfg,
        train_dataset=train_ds,
        peft_config=lora,
    )
    # Keep the trainable LoRA params in fp32 so the fp16 GradScaler can unscale them
    # (the standard QLoRA arrangement: half-precision base, full-precision adapters).
    _n = 0
    for _p in trainer.model.parameters():
        if _p.requires_grad:
            _p.data = _p.data.float()
            _n += _p.numel()
    print(f"trainable LoRA params upcast to fp32: {_n/1e6:.1f}M")
    print(f"training fold {args.fold}: {len(train_rows)} prompts, model {args.model}, "
          f"label range [{lo:.3f},{hi:.3f}] -> {args.output_dir}")
    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"saved adapter -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
