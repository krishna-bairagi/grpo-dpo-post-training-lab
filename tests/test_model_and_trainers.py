"""End-to-end PyTorch tests for TinyCausalLM, DPOTrainer, SimPO, and GRPOTrainer."""

from __future__ import annotations

import torch

from post_training_lab.cli import build_demo_preference_dataset, build_demo_rlvr_dataset
from post_training_lab.losses import compute_per_token_logprobs
from post_training_lab.model import ModelConfig, SimpleTokenizer, TinyCausalLM
from post_training_lab.trainers import (
    DPOConfig,
    DPOTrainer,
    GRPOConfig,
    GRPOTrainer,
    sft_warmup,
)
from post_training_lab.verifiers import FormatAndMathVerifier


def test_tiny_causal_lm_enforces_strict_causality() -> None:
    torch.manual_seed(0)
    model = TinyCausalLM(ModelConfig(vocab_size=32, d_model=32, n_heads=4, n_layers=2, d_ff=64))
    model.eval()

    x1 = torch.tensor([[1, 5, 7, 9, 11, 13]])
    x2 = torch.tensor([[1, 5, 7, 20, 21, 22]])  # Differs from position 3 onward.

    with torch.no_grad():
        logits1 = model(x1)
        logits2 = model(x2)

    # Positions 0, 1, 2 cannot attend to future tokens 3, 4, 5.
    assert torch.allclose(logits1[:, :3, :], logits2[:, :3, :], atol=1e-5)


def test_generate_group_logprobs_match_forward_pass_and_eos_mask() -> None:
    torch.manual_seed(42)
    tokenizer = SimpleTokenizer()
    model = TinyCausalLM(ModelConfig(vocab_size=tokenizer.vocab_size, d_model=32, n_heads=4, n_layers=1, d_ff=64))
    model.eval()

    prompt_ids = torch.tensor([tokenizer.encode("Q: 2+2=", add_bos=True)])
    rollouts = model.generate_group(
        prompt_ids=prompt_ids,
        group_size=4,
        max_new_tokens=6,
        temperature=1.0,
    )
    assert rollouts.sequences.shape == (4, prompt_ids.shape[1] + 6)
    assert rollouts.old_logps.shape == (4, 6)
    assert rollouts.response_mask.shape == (4, 6)

    with torch.no_grad():
        logits = model(rollouts.sequences, attention_mask=rollouts.attention_mask)
        recomputed = compute_per_token_logprobs(logits, rollouts.sequences)[:, rollouts.prompt_len - 1 :]

    # On active (non-post-EOS) response positions, stored old_logps must match recomputed logps.
    active = rollouts.response_mask.bool()
    assert torch.allclose(rollouts.old_logps[active], recomputed[active], atol=1e-5)


def test_dpo_trainer_improves_preference_accuracy_and_margin() -> None:
    torch.manual_seed(42)
    tokenizer = SimpleTokenizer()
    model = TinyCausalLM(
        ModelConfig(vocab_size=tokenizer.vocab_size, d_model=48, n_heads=4, n_layers=2, d_ff=128)
    )
    examples = build_demo_preference_dataset()
    trainer = DPOTrainer(
        policy=model,
        tokenizer=tokenizer,
        config=DPOConfig(beta=0.2, lr=6e-3, epochs=20, batch_size=4, seed=42),
    )
    summary = trainer.train(examples)

    assert summary.method == "DPO"
    assert summary.final_metrics["loss"] < summary.initial_metrics["loss"]
    assert summary.final_metrics["margin"] > summary.initial_metrics["margin"]
    assert summary.final_metrics["accuracy"] >= 0.875


def test_simpo_trainer_reference_free_improves_accuracy_and_margin() -> None:
    torch.manual_seed(42)
    tokenizer = SimpleTokenizer()
    model = TinyCausalLM(
        ModelConfig(vocab_size=tokenizer.vocab_size, d_model=48, n_heads=4, n_layers=2, d_ff=128)
    )
    examples = build_demo_preference_dataset()
    trainer = DPOTrainer(
        policy=model,
        tokenizer=tokenizer,
        config=DPOConfig(beta=1.5, use_simpo=True, simpo_gamma=0.5, lr=6e-3, epochs=20, batch_size=4, seed=42),
    )
    assert trainer.ref_model is None
    summary = trainer.train(examples)

    assert summary.method == "SimPO"
    assert summary.final_metrics["loss"] < summary.initial_metrics["loss"]
    assert summary.final_metrics["margin"] > summary.initial_metrics["margin"]
    assert summary.final_metrics["accuracy"] >= 0.875


def test_grpo_trainer_improves_verifiable_reward_and_pass_at_1() -> None:
    torch.manual_seed(42)
    tokenizer = SimpleTokenizer()
    model = TinyCausalLM(
        ModelConfig(vocab_size=tokenizer.vocab_size, d_model=48, n_heads=4, n_layers=2, d_ff=128)
    )
    prompts, sft_pairs = build_demo_rlvr_dataset()
    sft_losses = sft_warmup(model, tokenizer, sft_pairs, steps=70, lr=8e-3, seed=42)
    assert sft_losses[-1] < sft_losses[0]

    verifier = FormatAndMathVerifier(format_weight=0.2, accuracy_weight=0.8)
    trainer = GRPOTrainer(
        policy=model,
        tokenizer=tokenizer,
        verifier=verifier,
        config=GRPOConfig(
            group_size=8,
            max_new_tokens=10,
            temperature=1.15,
            clip_eps_low=0.2,
            clip_eps_high=0.28,
            kl_beta=0.04,
            ppo_epochs=2,
            lr=4e-3,
            steps=40,
            eval_samples=8,
            eval_temperature=0.8,
            seed=42,
        ),
    )
    summary = trainer.train(prompts)

    assert summary.final_eval["mean_reward"] > summary.initial_eval["mean_reward"] + 0.15
    assert summary.final_eval["pass@1"] > summary.initial_eval["pass@1"] + 0.15
    assert all(step["kl_divergence"] >= 0.0 for step in summary.history)
