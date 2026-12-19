"""End-to-end CPU benchmark comparing DPO, SimPO, and GRPO (RLVR) on TinyCausalLM."""

from __future__ import annotations

from pathlib import Path

from post_training_lab.cli import run_dpo_demo, run_grpo_demo
from post_training_lab.metrics import ComparisonRow, format_comparison_markdown
from post_training_lab.trl_recipes import (
    build_trl_config_kwargs,
    format_accelerate_launch_command,
    load_trl_recipe,
)


def main() -> None:
    print("Running Post-Training Lab Benchmark (CPU / TinyCausalLM)...\n")

    dpo_summary = run_dpo_demo(use_simpo=False, epochs=25, seed=42)
    simpo_summary = run_dpo_demo(use_simpo=True, epochs=25, seed=42)
    grpo_summary = run_grpo_demo(steps=50, group_size=8, seed=42)

    print("### 1. Preference Optimization (DPO & SimPO)\n")
    print("| Method | Initial Loss | Final Loss | Initial Acc | Final Acc | Final Margin | Time (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for summary in (dpo_summary, simpo_summary):
        print(
            f"| {summary.method} "
            f"| {summary.initial_metrics['loss']:.4f} "
            f"| {summary.final_metrics['loss']:.4f} "
            f"| {summary.initial_metrics['accuracy'] * 100:.1f}% "
            f"| {summary.final_metrics['accuracy'] * 100:.1f}% "
            f"| {summary.final_metrics['margin']:.4f} "
            f"| {summary.elapsed_seconds:.2f} |"
        )

    print("\n### 2. Reinforcement Learning with Verifiable Rewards (GRPO)\n")
    grpo_rows = [
        ComparisonRow(
            method="SFT Baseline",
            mean_reward=grpo_summary.initial_eval["mean_reward"],
            pass_at_1=grpo_summary.initial_eval["pass@1"],
            pass_at_k=grpo_summary.initial_eval["pass@4"],
            k_value=4,
            secondary_metric_name="KL Penalty",
            secondary_metric_value=0.0,
            elapsed_seconds=0.0,
        ),
        ComparisonRow(
            method="GRPO (RLVR)",
            mean_reward=grpo_summary.final_eval["mean_reward"],
            pass_at_1=grpo_summary.final_eval["pass@1"],
            pass_at_k=grpo_summary.final_eval["pass@4"],
            k_value=4,
            secondary_metric_name="KL Penalty",
            secondary_metric_value=grpo_summary.history[-1]["kl_divergence"],
            elapsed_seconds=grpo_summary.elapsed_seconds,
        ),
    ]
    print(format_comparison_markdown(grpo_rows))

    recipe_path = Path(__file__).resolve().parent.parent / "configs" / "grpo_qwen_7b.yaml"
    if recipe_path.exists():
        recipe = load_trl_recipe(recipe_path)
        trl_kwargs = build_trl_config_kwargs(recipe)
        print("\n### 3. Production Multi-GPU TRL Recipe Validation\n")
        print(f"Loaded: {recipe_path.name} ({recipe.model.model_name_or_path}, {recipe.num_gpus}x GPU)")
        print(
            f"GRPO Config: num_generations={trl_kwargs['num_generations']}, "
            f"epsilon={trl_kwargs['epsilon']}, epsilon_high={trl_kwargs['epsilon_high']}, "
            f"beta={trl_kwargs['beta']}, use_vllm={trl_kwargs['use_vllm']}"
        )
        print(f"Launch cmd : {format_accelerate_launch_command('configs/grpo_qwen_7b.yaml', recipe)}")


if __name__ == "__main__":
    main()
