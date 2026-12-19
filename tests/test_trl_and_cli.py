"""Tests for TRL YAML recipe loader and CLI entrypoints."""

from __future__ import annotations

from pathlib import Path

import pytest

from post_training_lab.cli import main as cli_main
from post_training_lab.trl_recipes import (
    build_trl_config_kwargs,
    format_accelerate_launch_command,
    load_trl_recipe,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_grpo_and_dpo_trl_yaml_recipes() -> None:
    grpo_path = REPO_ROOT / "configs" / "grpo_qwen_7b.yaml"
    grpo_recipe = load_trl_recipe(grpo_path)
    assert grpo_recipe.algorithm == "grpo"
    assert grpo_recipe.model.model_name_or_path == "Qwen/Qwen2.5-7B-Instruct"

    grpo_kwargs = build_trl_config_kwargs(grpo_recipe)
    assert grpo_kwargs["num_generations"] == 8
    assert grpo_kwargs["epsilon"] == 0.2
    assert grpo_kwargs["epsilon_high"] == 0.28
    assert grpo_kwargs["beta"] == 0.04

    cmd = format_accelerate_launch_command(grpo_path, grpo_recipe)
    assert "accelerate launch --num_processes 8" in cmd

    dpo_path = REPO_ROOT / "configs" / "dpo_qwen_7b.yaml"
    dpo_recipe = load_trl_recipe(dpo_path)
    assert dpo_recipe.algorithm == "dpo"
    dpo_kwargs = build_trl_config_kwargs(dpo_recipe)
    assert dpo_kwargs["beta"] == 0.1
    assert dpo_kwargs["loss_type"] == "sigmoid"


def test_cli_eval_verifiers_and_dpo_and_grpo_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["eval-verifiers"]) == 0
    out_ver = capsys.readouterr().out
    assert "FormatAndMathVerifier" in out_ver
    assert "CompositeVerifier" in out_ver

    assert cli_main(["dpo-demo", "--epochs", "5"]) == 0
    out_dpo = capsys.readouterr().out
    assert "DPO Demo" in out_dpo

    assert cli_main(["grpo-demo", "--steps", "3", "--group-size", "4"]) == 0
    out_grpo = capsys.readouterr().out
    assert "GRPO (RLVR)" in out_grpo
