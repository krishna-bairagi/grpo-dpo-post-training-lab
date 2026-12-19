"""Unbiased pass@k evaluation metrics and Markdown benchmark reporting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


def pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator (Chen et al., 2021 — Evaluating LLMs Trained on Code).

    Formula:
        ``pass@k = 1 - C(n - c, k) / C(n, k)``

    Uses arbitrary-precision integer ``math.comb`` to avoid catastrophic floating-point cancellation.

    Args:
        n: Total number of sampled completions per prompt (``n >= 1``).
        c: Number of verified passing completions (``0 <= c <= n``).
        k: Number of draws evaluated (``1 <= k <= n``).
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    if c < 0 or c > n:
        raise ValueError(f"c must be in [0, n] ([0, {n}]), got {c}.")
    if k < 1 or k > n:
        raise ValueError(f"k must be in [1, n] ([1, {n}]), got {k}.")

    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def evaluate_pass_at_k(
    results_by_prompt: Sequence[Sequence[bool]],
    ks: Sequence[int] = (1, 4),
) -> dict[str, float]:
    """Compute dataset-level mean ``pass@k`` across prompts."""
    if not results_by_prompt:
        raise ValueError("results_by_prompt must be non-empty.")

    min_n = min(len(group) for group in results_by_prompt)
    if min_n < 1:
        raise ValueError("Each prompt must have at least one rollout result.")

    metrics: dict[str, float] = {}
    for k in ks:
        if k <= min_n:
            scores = [
                pass_at_k(n=len(group), c=sum(1 for ok in group if ok), k=k)
                for group in results_by_prompt
            ]
            metrics[f"pass@{k}"] = sum(scores) / len(scores)
    return metrics


@dataclass(frozen=True)
class ComparisonRow:
    """Single row in a post-training benchmark comparison table."""

    method: str
    mean_reward: float
    pass_at_1: float
    pass_at_k: float
    k_value: int = 4
    secondary_metric_name: str = "KL / Margin"
    secondary_metric_value: float = 0.0
    elapsed_seconds: float = 0.0


def format_comparison_markdown(rows: Sequence[ComparisonRow]) -> str:
    """Format post-training evaluation results as a GitHub-flavored Markdown table."""
    if not rows:
        return "| Method | Mean Reward | Pass@1 | Pass@k | Secondary | Time (s) |\n|---|---:|---:|---:|---:|---:|"

    k_label = rows[0].k_value
    secondary_header = rows[0].secondary_metric_name
    lines = [
        f"| Method | Mean Reward | Pass@1 | Pass@{k_label} | {secondary_header} | Time (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row.method} | {row.mean_reward:.3f} | {row.pass_at_1 * 100:.1f}% | "
            f"{row.pass_at_k * 100:.1f}% | {row.secondary_metric_value:.4f} | {row.elapsed_seconds:.2f} |"
        )
    return "\n".join(lines)
