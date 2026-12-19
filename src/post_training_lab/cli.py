"""Command-line interface for post-training demos and deterministic RLVR verifier evaluation."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import torch

from post_training_lab.metrics import ComparisonRow, format_comparison_markdown
from post_training_lab.model import ModelConfig, SimpleTokenizer, TinyCausalLM
from post_training_lab.trainers import (
    DPOConfig,
    DPOTrainer,
    DPOTrainingSummary,
    GRPOConfig,
    GRPOTrainer,
    GRPOTrainingSummary,
    PreferenceExample,
    RLVRPrompt,
    sft_warmup,
)
from post_training_lab.verifiers import (
    CompositeVerifier,
    FormatAndMathVerifier,
    JsonSchemaVerifier,
    ToolCallVerifier,
)


def build_demo_preference_dataset() -> list[PreferenceExample]:
    """Build a compact verifiable arithmetic preference dataset for DPO/SimPO demos."""
    return [
        PreferenceExample("Q: 2+3= ", "<think>2+3=5</think>\\boxed{5}", "maybe 6"),
        PreferenceExample("Q: 4+5= ", "<think>4+5=9</think>\\boxed{9}", "<think>4+5=8</think>\\boxed{8}"),
        PreferenceExample("Q: 7-2= ", "<think>7-2=5</think>\\boxed{5}", "answer is 4"),
        PreferenceExample("Q: 3*3= ", "<think>3*3=9</think>\\boxed{9}", "<think>3*3=6</think>\\boxed{6}"),
        PreferenceExample("Q: 8-5= ", "<think>8-5=3</think>\\boxed{3}", "3"),
        PreferenceExample("Q: 2*4= ", "<think>2*4=8</think>\\boxed{8}", "<think>2*4=7</think>\\boxed{7}"),
        PreferenceExample("Q: 6+1= ", "<think>6+1=7</think>\\boxed{7}", "wrong 9"),
        PreferenceExample("Q: 9-4= ", "<think>9-4=5</think>\\boxed{5}", "<think>9-4=3</think>\\boxed{3}"),
    ]


def build_demo_rlvr_dataset() -> tuple[list[RLVRPrompt], list[tuple[str, str]]]:
    """Build RLVR math prompts and an intentionally noisy SFT warmup set (correct + wrong answers).

    The noisy SFT warmup teaches the ``<think>...</think>\\boxed{...}`` output format without
    memorizing the exact answers, mirroring real SFT -> RLVR post-training pipelines.
    """
    prompts = [
        RLVRPrompt(prompt="Q: 2+3= ", expected="5"),
        RLVRPrompt(prompt="Q: 4+2= ", expected="6"),
        RLVRPrompt(prompt="Q: 6-2= ", expected="4"),
        RLVRPrompt(prompt="Q: 3+4= ", expected="7"),
    ]
    # Include both correct and distractor digits so initial SFT pass@1 is ~25-35%.
    sft_pairs: list[tuple[str, str]] = []
    distractors = ["1", "2", "3", "8", "9"]
    for idx, item in enumerate(prompts):
        sft_pairs.append((item.prompt, f"<think>ok</think>\\boxed{{{item.expected}}}"))
        for offset in (0, 1, 2):
            wrong = distractors[(idx + offset) % len(distractors)]
            sft_pairs.append((item.prompt, f"<think>ok</think>\\boxed{{{wrong}}}"))
    return prompts, sft_pairs


def run_dpo_demo(
    use_simpo: bool = False,
    epochs: int = 25,
    seed: int = 42,
) -> DPOTrainingSummary:
    """Run a fast CPU DPO or SimPO training demo on ``TinyCausalLM``."""
    torch.manual_seed(seed)
    tokenizer = SimpleTokenizer()
    model = TinyCausalLM(
        ModelConfig(vocab_size=tokenizer.vocab_size, d_model=48, n_heads=4, n_layers=2, d_ff=128)
    )
    examples = build_demo_preference_dataset()
    config = DPOConfig(
        beta=1.5 if use_simpo else 0.2,
        use_simpo=use_simpo,
        simpo_gamma=0.5,
        lr=6e-3,
        epochs=epochs,
        batch_size=4,
        seed=seed,
    )
    trainer = DPOTrainer(policy=model, tokenizer=tokenizer, config=config)
    return trainer.train(examples)


def run_grpo_demo(
    steps: int = 30,
    group_size: int = 8,
    seed: int = 42,
) -> GRPOTrainingSummary:
    """Run a fast CPU SFT-warmup -> GRPO (RLVR) demo with ``FormatAndMathVerifier``."""
    torch.manual_seed(seed)
    tokenizer = SimpleTokenizer()
    model = TinyCausalLM(
        ModelConfig(vocab_size=tokenizer.vocab_size, d_model=48, n_heads=4, n_layers=2, d_ff=128)
    )
    prompts, sft_pairs = build_demo_rlvr_dataset()
    sft_warmup(model, tokenizer, sft_pairs, steps=70, lr=8e-3, seed=seed)

    verifier = FormatAndMathVerifier(format_weight=0.2, accuracy_weight=0.8)
    config = GRPOConfig(
        group_size=group_size,
        max_new_tokens=10,
        temperature=1.15,
        clip_eps_low=0.2,
        clip_eps_high=0.28,
        kl_beta=0.04,
        ppo_epochs=2,
        lr=4e-3,
        steps=steps,
        eval_samples=8,
        eval_temperature=0.8,
        seed=seed,
    )
    trainer = GRPOTrainer(policy=model, tokenizer=tokenizer, verifier=verifier, config=config)
    return trainer.train(prompts)


def run_eval_verifiers() -> list[tuple[str, bool, float, str]]:
    """Run built-in programmatic verifier suite on representative good and adversarial responses."""
    math_v = FormatAndMathVerifier()
    json_v = JsonSchemaVerifier(required_schema={"task": "string", "score": "number", "passed": "bool"})
    tool_v = ToolCallVerifier(
        tool_schemas={"calculate": {"expression": "string"}, "lookup": {"query": "string", "top_k": "int"}}
    )
    comp_v = CompositeVerifier(
        verifiers=[("math", math_v, 1.0)],
        min_chars=12,
        max_chars=500,
        max_repetition_ratio=0.4,
    )

    cases = [
        (
            "FormatAndMathVerifier (valid)",
            math_v.verify("<think>Compute 12 * 14 = 168.</think>\\boxed{168}", expected="168"),
        ),
        (
            "FormatAndMathVerifier (wrong answer)",
            math_v.verify("<think>12 * 14 = 164</think>\\boxed{164}", expected="168"),
        ),
        (
            "JsonSchemaVerifier (valid)",
            json_v.verify('```json\n{"task": "grpo", "score": 0.95, "passed": true}\n```'),
        ),
        (
            "JsonSchemaVerifier (bool-as-int rejected)",
            JsonSchemaVerifier({"count": "int"}).verify('{"count": true}'),
        ),
        (
            "ToolCallVerifier (valid)",
            tool_v.verify('<tool_call>{"name": "lookup", "arguments": {"query": "RLVR", "top_k": 5}}</tool_call>'),
        ),
        (
            "CompositeVerifier (anti-repetition trap)",
            comp_v.verify(
                "<think>" + ("check step one " * 12) + "</think>\\boxed{42}",
                expected="42",
            ),
        ),
    ]
    return [(label, res.passed, res.reward, res.reason) for label, res in cases]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="post-train",
        description="LLM Post-Training Lab CLI (GRPO / RLVR, DPO, SimPO, Verifiers).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dpo = sub.add_parser("dpo-demo", help="Run a fast CPU DPO or SimPO preference optimization demo.")
    p_dpo.add_argument("--simpo", action="store_true", help="Use reference-free SimPO instead of DPO.")
    p_dpo.add_argument("--epochs", type=int, default=25, help="Number of training epochs.")
    p_dpo.add_argument("--seed", type=int, default=42, help="Random seed.")

    p_grpo = sub.add_parser("grpo-demo", help="Run a fast CPU GRPO (RLVR) post-training demo.")
    p_grpo.add_argument("--steps", type=int, default=30, help="Number of GRPO optimization steps.")
    p_grpo.add_argument("--group-size", type=int, default=8, help="Rollouts sampled per prompt (G).")
    p_grpo.add_argument("--seed", type=int, default=42, help="Random seed.")

    sub.add_parser("eval-verifiers", help="Evaluate all programmatic RLVR verifiers on test cases.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "dpo-demo":
        summary = run_dpo_demo(use_simpo=args.simpo, epochs=args.epochs, seed=args.seed)
        print(f"=== {summary.method} Demo ({summary.elapsed_seconds:.2f}s) ===")
        print(
            f"Before -> loss={summary.initial_metrics['loss']:.4f}, "
            f"acc={summary.initial_metrics['accuracy']*100:.1f}%, "
            f"margin={summary.initial_metrics['margin']:.4f}"
        )
        print(
            f"After  -> loss={summary.final_metrics['loss']:.4f}, "
            f"acc={summary.final_metrics['accuracy']*100:.1f}%, "
            f"margin={summary.final_metrics['margin']:.4f}"
        )
        return 0

    if args.command == "grpo-demo":
        summary = run_grpo_demo(steps=args.steps, group_size=args.group_size, seed=args.seed)
        rows = [
            ComparisonRow(
                method="SFT Baseline",
                mean_reward=summary.initial_eval["mean_reward"],
                pass_at_1=summary.initial_eval["pass@1"],
                pass_at_k=summary.initial_eval.get("pass@4", summary.initial_eval["pass@1"]),
                k_value=4,
                secondary_metric_name="Final KL",
                secondary_metric_value=0.0,
                elapsed_seconds=0.0,
            ),
            ComparisonRow(
                method="GRPO (RLVR)",
                mean_reward=summary.final_eval["mean_reward"],
                pass_at_1=summary.final_eval["pass@1"],
                pass_at_k=summary.final_eval.get("pass@4", summary.final_eval["pass@1"]),
                k_value=4,
                secondary_metric_name="Final KL",
                secondary_metric_value=summary.history[-1]["kl_divergence"],
                elapsed_seconds=summary.elapsed_seconds,
            ),
        ]
        print(format_comparison_markdown(rows))
        return 0

    if args.command == "eval-verifiers":
        print("| Verifier Case | Passed | Reward | Reason |")
        print("|---|---:|---:|---|")
        for label, passed, reward, reason in run_eval_verifiers():
            print(f"| {label} | {passed} | {reward:.2f} | {reason} |")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
