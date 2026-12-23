"""Mathematical unit tests for DPO, SimPO, GRPO, and log-probability masking."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from post_training_lab.losses import (
    compute_group_advantages,
    compute_sequence_logprobs,
    dpo_loss,
    grpo_loss,
    simpo_loss,
)


def test_compute_sequence_logprobs_masks_prompt_tokens_exactly() -> None:
    torch.manual_seed(0)
    batch_size, seq_len, vocab_size = 2, 6, 11
    logits = torch.randn(batch_size, seq_len, vocab_size, requires_grad=True)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]])
    # First 3 tokens are prompt (mask=0), last 3 tokens are response (mask=1).
    response_mask = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 0]])

    seq_logps = compute_sequence_logprobs(logits, input_ids, response_mask)

    # Manual reference calculation on shifted next-token positions.
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    expected_0 = (
        log_probs[0, 2, input_ids[0, 3]]
        + log_probs[0, 3, input_ids[0, 4]]
        + log_probs[0, 4, input_ids[0, 5]]
    )
    expected_1 = (
        log_probs[1, 1, input_ids[1, 2]]
        + log_probs[1, 2, input_ids[1, 3]]
        + log_probs[1, 3, input_ids[1, 4]]
    )
    assert torch.allclose(seq_logps[0], expected_0, atol=1e-6)
    assert torch.allclose(seq_logps[1], expected_1, atol=1e-6)

    # Prompt-only logit positions must receive strictly zero gradient.
    seq_logps.sum().backward()
    assert logits.grad is not None
    # For row 0, response starts at token idx 3 -> predicted by logits[:, 2, :].
    # So logits[0, 0, :] and logits[0, 1, :] and logits[0, 5, :] must have zero grad.
    assert torch.all(logits.grad[0, 0] == 0)
    assert torch.all(logits.grad[0, 1] == 0)
    assert torch.all(logits.grad[0, 5] == 0)
    # Row 1 has response at idx 2,3,4 -> predicted by logits[1, 1..3]; logits[1, 0], [1, 4], [1, 5] are zero.
    assert torch.all(logits.grad[1, 0] == 0)
    assert torch.all(logits.grad[1, 4] == 0)
    assert torch.all(logits.grad[1, 5] == 0)


def test_compute_sequence_logprobs_shifted_mask_and_average() -> None:
    torch.manual_seed(1)
    logits = torch.randn(2, 5, 7)
    input_ids = torch.randint(0, 7, (2, 5))
    full_mask = torch.tensor([[0, 0, 1, 1, 0], [0, 1, 1, 1, 1]])
    shifted_mask = full_mask[:, 1:]

    sum_full = compute_sequence_logprobs(logits, input_ids, full_mask, average_log_prob=False)
    sum_shifted = compute_sequence_logprobs(logits, input_ids, shifted_mask, average_log_prob=False)
    avg_full = compute_sequence_logprobs(logits, input_ids, full_mask, average_log_prob=True)

    assert torch.allclose(sum_full, sum_shifted, atol=1e-6)
    assert torch.allclose(avg_full, sum_full / torch.tensor([2.0, 4.0]), atol=1e-6)


def test_dpo_loss_gradient_direction_and_implicit_reward_margin() -> None:
    pi_chosen = torch.tensor([-1.5, -2.0], requires_grad=True)
    pi_rejected = torch.tensor([-2.5, -1.0], requires_grad=True)
    ref_chosen = torch.tensor([-2.0, -2.0])
    ref_rejected = torch.tensor([-2.0, -2.0])

    loss, chosen_r, rejected_r, acc, margin = dpo_loss(
        pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.5, label_smoothing=0.0
    )

    # Row 0: pi_chosen - ref_chosen = +0.5 -> chosen_r = +0.25; rejected_r = -0.25 (chosen wins)
    # Row 1: chosen_r = 0.0; rejected_r = +0.5 (rejected wins)
    assert torch.allclose(chosen_r, torch.tensor([0.25, 0.0]), atol=1e-6)
    assert torch.allclose(rejected_r, torch.tensor([-0.25, 0.5]), atol=1e-6)
    assert math.isclose(acc.item(), 0.5, abs_tol=1e-6)
    assert math.isclose(margin.item(), 0.0, abs_tol=1e-6)

    loss.backward()
    assert pi_chosen.grad is not None and pi_rejected.grad is not None
    # Gradient descent must push chosen log-prob UP (negative grad) and rejected log-prob DOWN (positive grad).
    assert torch.all(pi_chosen.grad < 0)
    assert torch.all(pi_rejected.grad > 0)


def test_dpo_loss_label_smoothing_raises_floor() -> None:
    # When policy already strongly prefers chosen over rejected, label smoothing prevents zero loss.
    pi_chosen = torch.tensor([-0.1])
    pi_rejected = torch.tensor([-10.0])
    ref = torch.tensor([-5.0])

    out_standard = dpo_loss(pi_chosen, pi_rejected, ref, ref, beta=1.0, label_smoothing=0.0)
    out_smoothed = dpo_loss(pi_chosen, pi_rejected, ref, ref, beta=1.0, label_smoothing=0.1)
    assert out_smoothed.loss.item() > out_standard.loss.item()


def test_simpo_loss_length_normalization_and_margin_gamma() -> None:
    # Same average log-prob (-0.5/tok) across different response lengths -> identical SimPO loss.
    pi_c_short = torch.tensor([-2.0], requires_grad=True)
    pi_r_short = torch.tensor([-4.0], requires_grad=True)
    out_short = simpo_loss(
        pi_c_short, pi_r_short, torch.tensor([4.0]), torch.tensor([4.0]), beta=2.0, gamma=0.5
    )

    pi_c_long = torch.tensor([-10.0], requires_grad=True)
    pi_r_long = torch.tensor([-20.0], requires_grad=True)
    out_long = simpo_loss(
        pi_c_long, pi_r_long, torch.tensor([20.0]), torch.tensor([20.0]), beta=2.0, gamma=0.5
    )

    assert torch.allclose(out_short.loss, out_long.loss, atol=1e-6)
    assert torch.allclose(out_short.margin, out_long.margin, atol=1e-6)

    # Larger target margin gamma strictly increases loss for the same log-probs.
    out_larger_gamma = simpo_loss(
        pi_c_short.detach(), pi_r_short.detach(), torch.tensor([4.0]), torch.tensor([4.0]), beta=2.0, gamma=2.0
    )
    assert out_larger_gamma.loss.item() > out_short.loss.item()

    out_short.loss.backward()
    assert pi_c_short.grad is not None and pi_r_short.grad is not None
    assert pi_c_short.grad.item() < 0
    assert pi_r_short.grad.item() > 0


def test_compute_group_advantages_normalizes_and_handles_zero_variance() -> None:
    # Group 0: mixed rewards [0, 1, 0, 1] -> mean=0.5, std=0.5 -> approx [-1, +1, -1, +1]
    # Group 1: all identical [0.3, 0.3, 0.3, 0.3] -> zero variance -> exact zeros (no NaN)
    # Group 2: all zeros [0, 0, 0, 0] -> zero variance -> exact zeros
    rewards = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.3, 0.3, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0])
    adv = compute_group_advantages(rewards, group_size=4)

    assert not torch.isnan(adv).any()
    assert not torch.isinf(adv).any()
    assert torch.allclose(adv[:4], torch.tensor([-1.0, 1.0, -1.0, 1.0]), atol=1e-4)
    assert torch.all(adv[4:8] == 0.0)
    assert torch.all(adv[8:12] == 0.0)


def test_grpo_loss_kl_non_negative_and_zero_at_reference() -> None:
    torch.manual_seed(7)
    ref_logps = torch.randn(4, 6) - 2.0
    old_logps = ref_logps.clone()
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    mask = torch.ones(4, 6)

    # Identical policy and reference -> KL == 0.0
    out_same = grpo_loss(ref_logps.clone(), old_logps, ref_logps, adv, mask, kl_beta=0.04)
    assert math.isclose(out_same.kl_divergence.item(), 0.0, abs_tol=1e-7)

    # Arbitrary perturbed policies -> Schulman k3 KL is always >= 0.
    for scale in (0.05, 0.5, 2.0, -1.5):
        policy_logps = ref_logps + scale * torch.randn_like(ref_logps)
        out = grpo_loss(policy_logps, old_logps, ref_logps, adv, mask, kl_beta=0.04)
        assert out.kl_divergence.item() >= 0.0


def test_grpo_loss_dapo_asymmetric_clip_higher_and_masking() -> None:
    old_logps = torch.zeros(1, 3)
    ref_logps = torch.zeros(1, 3)
    mask = torch.tensor([[1.0, 1.0, 0.0]])  # 3rd token is masked pad
    adv_pos = torch.tensor([1.0])

    # Token 0: ratio = 1.25 (inside asymmetric [0.8, 1.28], would be clipped at symmetric 1.20!)
    # Token 1: ratio = 1.40 (outside [0.8, 1.28] -> clipped, zero PG gradient!)
    # Token 2: ratio = 2.00 (masked out -> zero gradient!)
    ratios = torch.tensor([[1.25, 1.40, 2.00]])
    policy_logps = torch.log(ratios).requires_grad_(True)

    out = grpo_loss(
        policy_logps=policy_logps,
        old_logps=old_logps,
        ref_logps=ref_logps,
        advantages=adv_pos,
        response_mask=mask,
        clip_eps_low=0.2,
        clip_eps_high=0.28,
        kl_beta=0.0,
    )

    # Only token 1 of the 2 valid tokens is clipped -> clip_fraction = 0.5.
    assert math.isclose(out.clip_fraction.item(), 0.5, abs_tol=1e-6)
    expected_pg = -(1.25 + 1.28) / 2.0
    assert math.isclose(out.policy_loss.item(), expected_pg, abs_tol=1e-5)

    out.loss.backward()
    assert policy_logps.grad is not None
    # Token 0 unclipped -> negative grad (-1.25 / 2); Token 1 clipped -> 0 grad; Token 2 masked -> 0 grad.
    assert policy_logps.grad[0, 0].item() < -0.5
    assert math.isclose(policy_logps.grad[0, 1].item(), 0.0, abs_tol=1e-6)
    assert math.isclose(policy_logps.grad[0, 2].item(), 0.0, abs_tol=1e-6)


def test_grpo_loss_negative_advantage_lower_clip_and_2d_advantages() -> None:
    old_logps = torch.zeros(1, 3)
    ref_logps = torch.zeros(1, 3)
    mask = torch.tensor([[1.0, 1.0, 1.0]])
    # Per-token 2D negative advantages: lower bound is 1 - 0.2 = 0.8.
    # Token 0: ratio = 0.85 (unclipped, grad > 0 pushes logp down since adv < 0)
    # Token 1: ratio = 0.60 (clipped below 0.8 -> zero PG grad)
    # Token 2: ratio = 1.50 (above upper bound, not lower-clipped for negative adv -> active grad)
    ratios = torch.tensor([[0.85, 0.60, 1.50]])
    policy_logps = torch.log(ratios).requires_grad_(True)
    adv_2d = torch.tensor([[-1.0, -1.0, -0.5]])

    out = grpo_loss(
        policy_logps=policy_logps,
        old_logps=old_logps,
        ref_logps=ref_logps,
        advantages=adv_2d,
        response_mask=mask,
        clip_eps_low=0.2,
        clip_eps_high=0.28,
        kl_beta=0.0,
    )

    expected_pg = -((-0.85) + (-0.80) + (-0.75)) / 3.0
    assert math.isclose(out.policy_loss.item(), expected_pg, abs_tol=1e-5)

    out.loss.backward()
    assert policy_logps.grad is not None
    assert policy_logps.grad[0, 0].item() > 0.0
    assert math.isclose(policy_logps.grad[0, 1].item(), 0.0, abs_tol=1e-6)
    assert policy_logps.grad[0, 2].item() > 0.0


def test_grpo_loss_all_zero_mask_is_finite() -> None:
    policy_logps = torch.randn(2, 4, requires_grad=True)
    old_logps = policy_logps.detach().clone()
    ref_logps = policy_logps.detach().clone()
    out = grpo_loss(
        policy_logps=policy_logps,
        old_logps=old_logps,
        ref_logps=ref_logps,
        advantages=torch.tensor([1.0, -1.0]),
        response_mask=torch.zeros(2, 4),
    )
    assert math.isclose(out.loss.item(), 0.0, abs_tol=1e-7)
    out.loss.backward()
    assert policy_logps.grad is not None
    assert torch.all(policy_logps.grad == 0.0)


def test_grpo_loss_rejects_invalid_shapes() -> None:
    with pytest.raises(ValueError):
        compute_group_advantages(torch.ones(5), group_size=2)
    with pytest.raises(ValueError):
        grpo_loss(
            torch.zeros(2, 3),
            torch.zeros(2, 4),
            torch.zeros(2, 3),
            torch.zeros(2),
            torch.ones(2, 3),
        )
    with pytest.raises(ValueError):
        grpo_loss(
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.zeros(3),
            torch.ones(2, 3),
        )
    with pytest.raises(ValueError):
        grpo_loss(
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.zeros(2, 4),
            torch.ones(2, 3),
        )
