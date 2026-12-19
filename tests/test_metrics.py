"""Unit tests for unbiased pass@k estimation and Markdown reporting."""

from __future__ import annotations

import math

import pytest

from post_training_lab.metrics import (
    ComparisonRow,
    evaluate_pass_at_k,
    format_comparison_markdown,
    pass_at_k,
)


def test_pass_at_k_exact_combinatorial_values() -> None:
    assert pass_at_k(n=10, c=0, k=1) == 0.0
    assert pass_at_k(n=10, c=10, k=1) == 1.0
    assert math.isclose(pass_at_k(n=5, c=2, k=1), 0.4, abs_tol=1e-12)
    # 1 - C(3, 2) / C(5, 2) = 1 - 3/10 = 0.7
    assert math.isclose(pass_at_k(n=5, c=2, k=2), 0.7, abs_tol=1e-12)
    # When n - c < k (5 - 2 = 3 < 4), at least one correct sample is guaranteed -> 1.0.
    assert pass_at_k(n=5, c=2, k=4) == 1.0
    # Numerical stability for large n.
    large = pass_at_k(n=200, c=20, k=10)
    assert 0.0 < large < 1.0


def test_pass_at_k_input_validation() -> None:
    with pytest.raises(ValueError):
        pass_at_k(n=0, c=0, k=1)
    with pytest.raises(ValueError):
        pass_at_k(n=5, c=6, k=1)
    with pytest.raises(ValueError):
        pass_at_k(n=5, c=2, k=6)


def test_evaluate_pass_at_k_and_markdown_table() -> None:
    results = [
        [True, False, False, False],  # c=1, n=4 -> pass@1=0.25, pass@4=1.0
        [False, False, False, False],  # c=0, n=4 -> pass@1=0.0, pass@4=0.0
    ]
    metrics = evaluate_pass_at_k(results, ks=(1, 4))
    assert math.isclose(metrics["pass@1"], 0.125, abs_tol=1e-12)
    assert math.isclose(metrics["pass@4"], 0.5, abs_tol=1e-12)

    table = format_comparison_markdown(
        [
            ComparisonRow("Baseline", 0.25, 0.125, 0.5, k_value=4, secondary_metric_name="KL", secondary_metric_value=0.0, elapsed_seconds=0.1),
            ComparisonRow("GRPO", 0.90, 0.875, 1.0, k_value=4, secondary_metric_name="KL", secondary_metric_value=0.02, elapsed_seconds=1.2),
        ]
    )
    assert "| Method | Mean Reward | Pass@1 | Pass@4 | KL | Time (s) |" in table
    assert "| GRPO | 0.900 | 87.5% | 100.0% | 0.0200 | 1.20 |" in table
