"""Exact PyTorch post-training objectives: DPO, SimPO, and GRPO (with DAPO clip-higher)."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F


class DPOLossOutput(NamedTuple):
    """Structured output for DPO loss (supports tuple unpacking)."""

    loss: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    accuracy: torch.Tensor
    margin: torch.Tensor


class SimPOLossOutput(NamedTuple):
    """Structured output for SimPO loss (supports tuple unpacking)."""

    loss: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    accuracy: torch.Tensor
    margin: torch.Tensor


class GRPOLossOutput(NamedTuple):
    """Structured output for GRPO loss (supports tuple unpacking)."""

    loss: torch.Tensor
    policy_loss: torch.Tensor
    kl_divergence: torch.Tensor
    clip_fraction: torch.Tensor
    mean_ratio: torch.Tensor


def compute_per_token_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Compute next-token log-probabilities aligned with shifted targets ``input_ids[:, 1:]``.

    Args:
        logits: Model logits of shape ``(B, T, V)``.
        input_ids: Token IDs of shape ``(B, T)``.

    Returns:
        Per-token log-probabilities of shape ``(B, T - 1)``.
    """
    if logits.ndim != 3:
        raise ValueError(f"Expected logits of shape (B, T, V), got {tuple(logits.shape)}.")
    if input_ids.ndim != 2 or input_ids.shape[:2] != logits.shape[:2]:
        raise ValueError(
            f"Expected input_ids of shape {tuple(logits.shape[:2])}, got {tuple(input_ids.shape)}."
        )
    if logits.shape[1] < 2:
        raise ValueError("Sequence length must be >= 2 to compute next-token log-probabilities.")

    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:].long()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)


def compute_sequence_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
    average_log_prob: bool = False,
) -> torch.Tensor:
    """Compute summed (or mean) response log-probabilities while cleanly masking prompt/pad tokens.

    Args:
        logits: Causal LM logits of shape ``(B, T, V)``.
        input_ids: Full token sequence (prompt + response + optional pad) of shape ``(B, T)``.
        response_mask: Binary/boolean mask marking response tokens. Accepts shape ``(B, T)``
            (aligned with ``input_ids``, automatically shifted to ``[:, 1:]``) or ``(B, T - 1)``
            (already aligned with shifted next-token targets).
        average_log_prob: If True, return length-normalized mean log-prob over response tokens.

    Returns:
        Sequence log-probabilities of shape ``(B,)``.
    """
    per_token_logps = compute_per_token_logprobs(logits, input_ids)
    batch_size, seq_len_minus_1 = per_token_logps.shape

    if response_mask.shape == (batch_size, seq_len_minus_1 + 1):
        target_mask = response_mask[:, 1:]
    elif response_mask.shape == (batch_size, seq_len_minus_1):
        target_mask = response_mask
    else:
        raise ValueError(
            f"response_mask must have shape {(batch_size, seq_len_minus_1 + 1)} or "
            f"{(batch_size, seq_len_minus_1)}, got {tuple(response_mask.shape)}."
        )

    mask = target_mask.to(dtype=per_token_logps.dtype, device=per_token_logps.device)
    summed = (per_token_logps * mask).sum(dim=-1)
    if average_log_prob:
        return summed / mask.sum(dim=-1).clamp(min=1.0)
    return summed


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> DPOLossOutput:
    """Direct Preference Optimization (Rafailov et al., 2023) with optional cDPO label smoothing.

    ``L_DPO = -E[(1 - eps) * log sigma(beta * delta) + eps * log sigma(-beta * delta)]``
    where ``delta = (log pi(y_w|x) - log pi(y_l|x)) - (log pi_ref(y_w|x) - log pi_ref(y_l|x))``.
    """
    if beta <= 0:
        raise ValueError("beta must be strictly positive.")
    if not 0.0 <= label_smoothing < 0.5:
        raise ValueError("label_smoothing must be in [0.0, 0.5).")

    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = pi_logratios - ref_logratios

    losses = (
        -F.logsigmoid(beta * logits) * (1.0 - label_smoothing)
        - F.logsigmoid(-beta * logits) * label_smoothing
    )

    chosen_rewards = (beta * (policy_chosen_logps - ref_chosen_logps)).detach()
    rejected_rewards = (beta * (policy_rejected_logps - ref_rejected_logps)).detach()
    accuracy = (chosen_rewards > rejected_rewards).to(losses.dtype).mean()
    margin = (chosen_rewards - rejected_rewards).mean()

    return DPOLossOutput(
        loss=losses.mean(),
        chosen_rewards=chosen_rewards,
        rejected_rewards=rejected_rewards,
        accuracy=accuracy,
        margin=margin,
    )


def simpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    chosen_lens: torch.Tensor,
    rejected_lens: torch.Tensor,
    beta: float = 2.0,
    gamma: float = 0.5,
    label_smoothing: float = 0.0,
) -> SimPOLossOutput:
    """Simple Preference Optimization (Meng et al., 2024): reference-free length-normalized DPO.

    ``L_SimPO = -E[log sigma((beta / |y_w|) log pi(y_w|x) - (beta / |y_l|) log pi(y_l|x) - gamma)]``.
    """
    if beta <= 0:
        raise ValueError("beta must be strictly positive.")
    if gamma < 0:
        raise ValueError("gamma target reward margin must be non-negative.")
    if not 0.0 <= label_smoothing < 0.5:
        raise ValueError("label_smoothing must be in [0.0, 0.5).")

    chosen_avg = policy_chosen_logps / chosen_lens.to(policy_chosen_logps.dtype).clamp(min=1.0)
    rejected_avg = policy_rejected_logps / rejected_lens.to(policy_rejected_logps.dtype).clamp(min=1.0)
    scaled_logits = beta * (chosen_avg - rejected_avg) - gamma

    losses = (
        -F.logsigmoid(scaled_logits) * (1.0 - label_smoothing)
        - F.logsigmoid(-scaled_logits) * label_smoothing
    )

    chosen_rewards = (beta * chosen_avg).detach()
    rejected_rewards = (beta * rejected_avg).detach()
    accuracy = (chosen_rewards > rejected_rewards).to(losses.dtype).mean()
    margin = (chosen_rewards - rejected_rewards).mean()

    return SimPOLossOutput(
        loss=losses.mean(),
        chosen_rewards=chosen_rewards,
        rejected_rewards=rejected_rewards,
        accuracy=accuracy,
        margin=margin,
    )


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute group-relative advantages ``A_i = (r_i - mean(r_g)) / (std(r_g) + eps)``.

    Zero-variance groups (where every rollout in the group received identical reward) are
    cleanly assigned exact ``0.0`` advantage to prevent NaNs or noise amplification.
    """
    if group_size < 1:
        raise ValueError("group_size must be >= 1.")
    if rewards.numel() % group_size != 0:
        raise ValueError(
            f"rewards size ({rewards.numel()}) must be divisible by group_size ({group_size})."
        )

    orig_shape = rewards.shape
    grouped = rewards.float().reshape(-1, group_size)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = grouped.std(dim=-1, unbiased=False, keepdim=True)

    normalized = (grouped - mean) / (std + eps)
    zero_var_mask = std <= eps
    advantages = torch.where(zero_var_mask, torch.zeros_like(normalized), normalized)
    return advantages.reshape(orig_shape)


def grpo_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.04,
) -> GRPOLossOutput:
    """GRPO objective with DAPO-style asymmetric Clip-Higher and Schulman k3 per-token KL.

    - Importance ratio: ``r_t = exp(log pi_theta(y_t) - log pi_old(y_t))``
    - Asymmetric clipping: ``clip(r_t, 1 - clip_eps_low, 1 + clip_eps_high)``
    - Unbiased non-negative KL estimator: ``D_KL(pi || pi_ref) = exp(log_ref - log_pi) - (log_ref - log_pi) - 1``
    - Token-level loss normalization across valid response tokens (avoids length bias).
    """
    if clip_eps_low < 0 or clip_eps_high < 0:
        raise ValueError("Clipping epsilons must be non-negative.")
    if kl_beta < 0:
        raise ValueError("kl_beta must be non-negative.")
    if policy_logps.shape != old_logps.shape or policy_logps.shape != ref_logps.shape:
        raise ValueError("policy_logps, old_logps, and ref_logps must share the same shape (B, T).")

    if advantages.ndim == 1:
        if advantages.shape != (policy_logps.shape[0],):
            raise ValueError(
                f"1D advantages must have shape {(policy_logps.shape[0],)}, "
                f"got {tuple(advantages.shape)}."
            )
        adv = advantages.unsqueeze(-1).to(dtype=policy_logps.dtype, device=policy_logps.device)
    elif advantages.ndim == 2:
        if advantages.shape not in (policy_logps.shape, (policy_logps.shape[0], 1)):
            raise ValueError(
                f"2D advantages must have shape {tuple(policy_logps.shape)} or "
                f"{(policy_logps.shape[0], 1)}, got {tuple(advantages.shape)}."
            )
        adv = advantages.to(dtype=policy_logps.dtype, device=policy_logps.device)
    else:
        raise ValueError(f"advantages must be 1D or 2D, got shape {tuple(advantages.shape)}.")

    mask = response_mask.to(dtype=policy_logps.dtype, device=policy_logps.device)
    if mask.shape != policy_logps.shape:
        raise ValueError(
            f"response_mask shape {tuple(mask.shape)} must match policy_logps shape {tuple(policy_logps.shape)}."
        )

    log_ratio = (policy_logps - old_logps).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    per_token_pg_loss = -torch.minimum(surr1, surr2)

    # Schulman k3 unbiased KL estimator: exp(r) - r - 1 >= 0 for r = log(pi_ref / pi_theta)
    log_ref_ratio = (ref_logps - policy_logps).clamp(min=-20.0, max=20.0)
    per_token_kl = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0

    per_token_total = per_token_pg_loss + kl_beta * per_token_kl
    denom = mask.sum().clamp(min=1.0)

    total_loss = (per_token_total * mask).sum() / denom
    policy_loss = (per_token_pg_loss * mask).sum() / denom
    kl_div = (per_token_kl * mask).sum() / denom

    is_clipped = ((ratio < (1.0 - clip_eps_low)) | (ratio > (1.0 + clip_eps_high))).to(
        policy_logps.dtype
    )
    clip_fraction = (is_clipped * mask).sum() / denom
    mean_ratio = (ratio * mask).sum() / denom

    return GRPOLossOutput(
        loss=total_loss,
        policy_loss=policy_loss.detach(),
        kl_divergence=kl_div.detach(),
        clip_fraction=clip_fraction.detach(),
        mean_ratio=mean_ratio.detach(),
    )
