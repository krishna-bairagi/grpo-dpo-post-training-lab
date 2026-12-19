"""Hugging Face TRL multi-GPU GRPO & DPO recipe loader for A100/H100 clusters."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class ModelRecipeConfig(BaseModel):
    """Base model & precision configuration for GPU training."""

    model_name_or_path: str = "Qwen/Qwen2.5-7B-Instruct"
    torch_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    attn_implementation: str = "flash_attention_2"
    trust_remote_code: bool = False


class LoRARecipeConfig(BaseModel):
    """Optional PEFT LoRA adapter configuration."""

    enabled: bool = True
    r: int = Field(default=32, ge=1)
    lora_alpha: int = Field(default=64, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class DatasetRecipeConfig(BaseModel):
    """Dataset source and split settings."""

    name: str
    split: str = "train"
    eval_split: str | None = "test"
    max_prompt_length: int = Field(default=1024, ge=16)
    max_completion_length: int = Field(default=2048, ge=16)


class GRPOClusterConfig(BaseModel):
    """GRPO-specific TRL hyperparameters aligned with DeepSeek-R1 / DAPO best practices."""

    output_dir: str = "outputs/grpo-qwen2.5-7b"
    learning_rate: float = Field(default=1e-6, gt=0.0)
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = Field(default=0.05, ge=0.0, lt=1.0)
    num_train_epochs: float = Field(default=1.0, gt=0.0)
    per_device_train_batch_size: int = Field(default=2, ge=1)
    gradient_accumulation_steps: int = Field(default=8, ge=1)
    num_generations: int = Field(default=8, ge=2)
    beta: float = Field(default=0.04, ge=0.0)
    epsilon: float = Field(default=0.2, ge=0.0)
    epsilon_high: float = Field(default=0.28, ge=0.0)
    temperature: float = Field(default=1.0, gt=0.0)
    bf16: bool = True
    gradient_checkpointing: bool = True
    use_vllm: bool = True
    vllm_gpu_memory_utilization: float = Field(default=0.45, gt=0.0, le=0.95)
    logging_steps: int = Field(default=5, ge=1)
    save_steps: int = Field(default=100, ge=1)
    report_to: str = "wandb"


class DPOClusterConfig(BaseModel):
    """DPO / SimPO-specific TRL hyperparameters."""

    output_dir: str = "outputs/dpo-qwen2.5-7b"
    learning_rate: float = Field(default=5e-7, gt=0.0)
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = Field(default=0.1, ge=0.0, lt=1.0)
    num_train_epochs: float = Field(default=1.0, gt=0.0)
    per_device_train_batch_size: int = Field(default=2, ge=1)
    gradient_accumulation_steps: int = Field(default=8, ge=1)
    beta: float = Field(default=0.1, gt=0.0)
    loss_type: Literal["sigmoid", "cdpo", "ipo", "simpo"] = "sigmoid"
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=0.5)
    bf16: bool = True
    gradient_checkpointing: bool = True
    logging_steps: int = Field(default=10, ge=1)
    save_steps: int = Field(default=200, ge=1)
    report_to: str = "wandb"


class TRLPostTrainingRecipe(BaseModel):
    """Top-level validated YAML recipe for multi-GPU TRL GRPO or DPO training."""

    algorithm: Literal["grpo", "dpo"]
    num_gpus: int = Field(default=8, ge=1)
    seed: int = 42
    model: ModelRecipeConfig = Field(default_factory=ModelRecipeConfig)
    lora: LoRARecipeConfig = Field(default_factory=LoRARecipeConfig)
    dataset: DatasetRecipeConfig
    grpo: GRPOClusterConfig | None = None
    dpo: DPOClusterConfig | None = None


def load_trl_recipe(path: str | Path) -> TRLPostTrainingRecipe:
    """Load and validate a YAML TRL post-training recipe."""
    recipe_path = Path(path)
    with recipe_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    recipe = TRLPostTrainingRecipe.model_validate(raw)
    if recipe.algorithm == "grpo" and recipe.grpo is None:
        raise ValueError("GRPO recipe must define a 'grpo' configuration block.")
    if recipe.algorithm == "dpo" and recipe.dpo is None:
        raise ValueError("DPO recipe must define a 'dpo' configuration block.")
    return recipe


def build_trl_config_kwargs(recipe: TRLPostTrainingRecipe) -> dict[str, Any]:
    """Convert a validated recipe into keyword arguments for ``trl.GRPOConfig`` or ``trl.DPOConfig``."""
    if recipe.algorithm == "grpo":
        assert recipe.grpo is not None
        cfg = recipe.grpo
        return {
            "output_dir": cfg.output_dir,
            "learning_rate": cfg.learning_rate,
            "lr_scheduler_type": cfg.lr_scheduler_type,
            "warmup_ratio": cfg.warmup_ratio,
            "num_train_epochs": cfg.num_train_epochs,
            "per_device_train_batch_size": cfg.per_device_train_batch_size,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
            "num_generations": cfg.num_generations,
            "max_prompt_length": recipe.dataset.max_prompt_length,
            "max_completion_length": recipe.dataset.max_completion_length,
            "beta": cfg.beta,
            "epsilon": cfg.epsilon,
            "epsilon_high": cfg.epsilon_high,
            "temperature": cfg.temperature,
            "bf16": cfg.bf16,
            "gradient_checkpointing": cfg.gradient_checkpointing,
            "use_vllm": cfg.use_vllm,
            "vllm_gpu_memory_utilization": cfg.vllm_gpu_memory_utilization,
            "logging_steps": cfg.logging_steps,
            "save_steps": cfg.save_steps,
            "report_to": cfg.report_to,
            "seed": recipe.seed,
        }

    assert recipe.dpo is not None
    cfg_dpo = recipe.dpo
    return {
        "output_dir": cfg_dpo.output_dir,
        "learning_rate": cfg_dpo.learning_rate,
        "lr_scheduler_type": cfg_dpo.lr_scheduler_type,
        "warmup_ratio": cfg_dpo.warmup_ratio,
        "num_train_epochs": cfg_dpo.num_train_epochs,
        "per_device_train_batch_size": cfg_dpo.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg_dpo.gradient_accumulation_steps,
        "max_prompt_length": recipe.dataset.max_prompt_length,
        "max_length": recipe.dataset.max_prompt_length + recipe.dataset.max_completion_length,
        "beta": cfg_dpo.beta,
        "loss_type": cfg_dpo.loss_type,
        "label_smoothing": cfg_dpo.label_smoothing,
        "bf16": cfg_dpo.bf16,
        "gradient_checkpointing": cfg_dpo.gradient_checkpointing,
        "logging_steps": cfg_dpo.logging_steps,
        "save_steps": cfg_dpo.save_steps,
        "report_to": cfg_dpo.report_to,
        "seed": recipe.seed,
    }


def instantiate_trl_config(recipe: TRLPostTrainingRecipe) -> Any:
    """Instantiate a real ``trl.GRPOConfig`` or ``trl.DPOConfig`` when ``trl`` is installed."""
    kwargs = build_trl_config_kwargs(recipe)
    try:
        from trl import DPOConfig as TRLDPOConfig
        from trl import GRPOConfig as TRLGRPOConfig
    except ImportError as exc:
        raise ImportError(
            "Hugging Face 'trl' is an optional GPU dependency. "
            "Install with: pip install 'post-training-lab[gpu]'"
        ) from exc

    if recipe.algorithm == "grpo":
        return TRLGRPOConfig(**kwargs)
    return TRLDPOConfig(**kwargs)


def format_accelerate_launch_command(
    recipe_path: str | Path,
    recipe: TRLPostTrainingRecipe,
    zero_stage: int = 2,
) -> str:
    """Format a ready-to-run multi-GPU ``accelerate launch`` command for A100/H100 clusters."""
    return (
        f"accelerate launch --num_processes {recipe.num_gpus} "
        f"--mixed_precision {'bf16' if recipe.model.torch_dtype == 'bfloat16' else 'fp16'} "
        f"--use_deepspeed --zero_stage {zero_stage} "
        f"-m post_training_lab.trl_recipes --config {Path(recipe_path)}"
    )
