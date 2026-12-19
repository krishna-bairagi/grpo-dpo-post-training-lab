"""From-scratch PyTorch DPO/SimPO and GRPO (RLVR) post-training trainers."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from post_training_lab.losses import (
    compute_group_advantages,
    compute_per_token_logprobs,
    compute_sequence_logprobs,
    dpo_loss,
    grpo_loss,
    simpo_loss,
)
from post_training_lab.metrics import evaluate_pass_at_k
from post_training_lab.model import SimpleTokenizer, TinyCausalLM
from post_training_lab.verifiers import Verifier


@dataclass(frozen=True)
class PreferenceExample:
    """Single preference triple ``(prompt, chosen, rejected)`` for DPO / SimPO."""

    prompt: str
    chosen: str
    rejected: str


@dataclass(frozen=True)
class RLVRPrompt:
    """Prompt with deterministic verification target for GRPO RLVR training."""

    prompt: str
    expected: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DPOConfig:
    """Hyperparameters for ``DPOTrainer`` (supports both DPO and reference-free SimPO)."""

    beta: float = 0.2
    label_smoothing: float = 0.0
    use_simpo: bool = False
    simpo_gamma: float = 0.5
    lr: float = 5e-3
    weight_decay: float = 0.0
    epochs: int = 25
    batch_size: int = 8
    max_grad_norm: float = 1.0
    seed: int = 42
    device: str = "cpu"


@dataclass
class DPOTrainingSummary:
    """Structured metrics returned after running ``DPOTrainer.train``."""

    method: str
    initial_metrics: dict[str, float]
    final_metrics: dict[str, float]
    history: list[dict[str, float]]
    elapsed_seconds: float


@dataclass
class GRPOConfig:
    """Hyperparameters for on-policy ``GRPOTrainer``."""

    group_size: int = 8
    max_new_tokens: int = 24
    temperature: float = 1.0
    top_k: int | None = None
    clip_eps_low: float = 0.2
    clip_eps_high: float = 0.28
    kl_beta: float = 0.04
    ppo_epochs: int = 2
    lr: float = 3e-3
    weight_decay: float = 0.0
    steps: int = 30
    max_grad_norm: float = 1.0
    eval_samples: int = 4
    eval_temperature: float = 0.8
    seed: int = 42
    device: str = "cpu"


@dataclass
class GRPOTrainingSummary:
    """Structured metrics returned after running ``GRPOTrainer.train``."""

    initial_eval: dict[str, float]
    final_eval: dict[str, float]
    history: list[dict[str, float]]
    elapsed_seconds: float


def _collate_prompt_response(
    tokenizer: SimpleTokenizer,
    prompts: Sequence[str],
    responses: Sequence[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode ``(prompt, response)`` pairs with right-padding and exact response masks.

    Returns:
        ``(input_ids, attention_mask, response_mask, response_lens)`` where ``response_mask``
        has shape ``(B, T)`` with ``1`` strictly on response tokens (including ``<eos>``) and
        ``0`` on prompt and padding tokens.
    """
    encoded_seqs: list[list[int]] = []
    response_masks: list[list[int]] = []
    response_lens: list[int] = []

    for prompt, response in zip(prompts, responses, strict=True):
        p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        r_ids = tokenizer.encode(response, add_bos=False, add_eos=True)
        encoded_seqs.append(p_ids + r_ids)
        response_masks.append([0] * len(p_ids) + [1] * len(r_ids))
        response_lens.append(len(r_ids))

    max_len = max(len(seq) for seq in encoded_seqs)
    pad_id = tokenizer.pad_token_id

    padded_ids: list[list[int]] = []
    attn_masks: list[list[int]] = []
    padded_resp_masks: list[list[int]] = []

    for seq, rmask in zip(encoded_seqs, response_masks, strict=True):
        pad_len = max_len - len(seq)
        padded_ids.append(seq + [pad_id] * pad_len)
        attn_masks.append([1] * len(seq) + [0] * pad_len)
        padded_resp_masks.append(rmask + [0] * pad_len)

    return (
        torch.tensor(padded_ids, dtype=torch.long, device=device),
        torch.tensor(attn_masks, dtype=torch.long, device=device),
        torch.tensor(padded_resp_masks, dtype=torch.long, device=device),
        torch.tensor(response_lens, dtype=torch.float32, device=device),
    )


def _left_pad_prompts(
    tokenizer: SimpleTokenizer,
    prompts: Sequence[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode and left-pad prompts so every sequence generates from the exact same column index."""
    encoded = [tokenizer.encode(p, add_bos=True, add_eos=False) for p in prompts]
    max_len = max(len(seq) for seq in encoded)
    pad_id = tokenizer.pad_token_id

    padded_ids: list[list[int]] = []
    attn_masks: list[list[int]] = []
    for seq in encoded:
        pad_len = max_len - len(seq)
        padded_ids.append([pad_id] * pad_len + seq)
        attn_masks.append([0] * pad_len + [1] * len(seq))

    return (
        torch.tensor(padded_ids, dtype=torch.long, device=device),
        torch.tensor(attn_masks, dtype=torch.long, device=device),
    )


def sft_warmup(
    model: TinyCausalLM,
    tokenizer: SimpleTokenizer,
    examples: Sequence[tuple[str, str]],
    steps: int = 30,
    lr: float = 5e-3,
    device: str = "cpu",
    seed: int = 42,
) -> list[float]:
    """Run lightweight supervised warm-start (SFT) on response tokens before RLVR/DPO."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    model.to(dev)
    model.train()

    prompts = [p for p, _ in examples]
    responses = [r for _, r in examples]
    input_ids, attn_mask, resp_mask, _ = _collate_prompt_response(tokenizer, prompts, responses, dev)

    # Shifted targets masking out prompt & padding tokens with ignore_index=-100.
    targets = input_ids[:, 1:].clone()
    targets[resp_mask[:, 1:] == 0] = -100

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses: list[float] = []
    for _ in range(steps):
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask=attn_mask)[:, :-1, :]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


class DPOTrainer:
    """Trainer supporting both Direct Preference Optimization (DPO) and reference-free SimPO."""

    def __init__(
        self,
        policy: TinyCausalLM,
        tokenizer: SimpleTokenizer,
        config: DPOConfig | None = None,
        ref_model: TinyCausalLM | None = None,
    ) -> None:
        self.config = config or DPOConfig()
        self.device = torch.device(self.config.device)
        self.policy = policy.to(self.device)
        self.tokenizer = tokenizer

        if self.config.use_simpo:
            self.ref_model = None
        else:
            self.ref_model = (
                ref_model.to(self.device) if ref_model is not None else self.policy.clone_as_reference()
            )
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

    def _compute_batch_loss(self, batch: Sequence[PreferenceExample]) -> tuple[torch.Tensor, dict[str, float]]:
        prompts = [ex.prompt for ex in batch]
        chosen_texts = [ex.chosen for ex in batch]
        rejected_texts = [ex.rejected for ex in batch]

        c_ids, c_attn, c_rmask, c_lens = _collate_prompt_response(
            self.tokenizer, prompts, chosen_texts, self.device
        )
        r_ids, r_attn, r_rmask, r_lens = _collate_prompt_response(
            self.tokenizer, prompts, rejected_texts, self.device
        )

        pi_c_logits = self.policy(c_ids, attention_mask=c_attn)
        pi_r_logits = self.policy(r_ids, attention_mask=r_attn)
        pi_c_logps = compute_sequence_logprobs(pi_c_logits, c_ids, c_rmask)
        pi_r_logps = compute_sequence_logprobs(pi_r_logits, r_ids, r_rmask)

        if self.config.use_simpo:
            out = simpo_loss(
                policy_chosen_logps=pi_c_logps,
                policy_rejected_logps=pi_r_logps,
                chosen_lens=c_lens,
                rejected_lens=r_lens,
                beta=self.config.beta,
                gamma=self.config.simpo_gamma,
                label_smoothing=self.config.label_smoothing,
            )
        else:
            assert self.ref_model is not None
            with torch.no_grad():
                ref_c_logits = self.ref_model(c_ids, attention_mask=c_attn)
                ref_r_logits = self.ref_model(r_ids, attention_mask=r_attn)
                ref_c_logps = compute_sequence_logprobs(ref_c_logits, c_ids, c_rmask)
                ref_r_logps = compute_sequence_logprobs(ref_r_logits, r_ids, r_rmask)
            out = dpo_loss(
                policy_chosen_logps=pi_c_logps,
                policy_rejected_logps=pi_r_logps,
                ref_chosen_logps=ref_c_logps,
                ref_rejected_logps=ref_r_logps,
                beta=self.config.beta,
                label_smoothing=self.config.label_smoothing,
            )

        metrics = {
            "loss": float(out.loss.item()),
            "accuracy": float(out.accuracy.item()),
            "margin": float(out.margin.item()),
            "chosen_reward": float(out.chosen_rewards.mean().item()),
            "rejected_reward": float(out.rejected_rewards.mean().item()),
        }
        return out.loss, metrics

    @torch.no_grad()
    def evaluate(self, examples: Sequence[PreferenceExample]) -> dict[str, float]:
        """Evaluate preference loss, implicit reward accuracy, and reward margin."""
        was_training = self.policy.training
        self.policy.eval()
        _, metrics = self._compute_batch_loss(examples)
        if was_training:
            self.policy.train()
        return metrics

    def train(self, examples: Sequence[PreferenceExample]) -> DPOTrainingSummary:
        """Train policy with DPO or SimPO over the given preference dataset."""
        if not examples:
            raise ValueError("examples must be non-empty.")

        torch.manual_seed(self.config.seed)
        start = time.perf_counter()
        initial_metrics = self.evaluate(examples)
        history: list[dict[str, float]] = []

        self.policy.train()
        n = len(examples)
        for epoch in range(1, self.config.epochs + 1):
            perm = torch.randperm(n).tolist()
            epoch_losses: list[float] = []
            epoch_accs: list[float] = []
            epoch_margins: list[float] = []

            for i in range(0, n, self.config.batch_size):
                batch = [examples[idx] for idx in perm[i : i + self.config.batch_size]]
                self.optimizer.zero_grad()
                loss, batch_metrics = self._compute_batch_loss(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                epoch_losses.append(batch_metrics["loss"])
                epoch_accs.append(batch_metrics["accuracy"])
                epoch_margins.append(batch_metrics["margin"])

            history.append(
                {
                    "epoch": float(epoch),
                    "loss": sum(epoch_losses) / len(epoch_losses),
                    "accuracy": sum(epoch_accs) / len(epoch_accs),
                    "margin": sum(epoch_margins) / len(epoch_margins),
                }
            )

        final_metrics = self.evaluate(examples)
        elapsed = time.perf_counter() - start
        return DPOTrainingSummary(
            method="SimPO" if self.config.use_simpo else "DPO",
            initial_metrics=initial_metrics,
            final_metrics=final_metrics,
            history=history,
            elapsed_seconds=elapsed,
        )


class GRPOTrainer:
    """On-policy GRPO RLVR trainer with deterministic programmatic verification and pass@k eval."""

    def __init__(
        self,
        policy: TinyCausalLM,
        tokenizer: SimpleTokenizer,
        verifier: Verifier,
        config: GRPOConfig | None = None,
        ref_model: TinyCausalLM | None = None,
    ) -> None:
        self.config = config or GRPOConfig()
        self.device = torch.device(self.config.device)
        self.policy = policy.to(self.device)
        self.ref_model = (
            ref_model.to(self.device) if ref_model is not None else self.policy.clone_as_reference()
        )
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        self.tokenizer = tokenizer
        self.verifier = verifier
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

    @torch.no_grad()
    def evaluate(
        self,
        prompts: Sequence[RLVRPrompt],
        num_samples: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> dict[str, float]:
        """Sample completions per prompt and compute mean reward, ``pass@1``, and ``pass@k``."""
        if not prompts:
            raise ValueError("prompts must be non-empty.")

        n_samples = num_samples or self.config.eval_samples
        temp = self.config.eval_temperature if temperature is None else temperature

        if seed is not None:
            torch.manual_seed(seed)

        prompt_ids, prompt_attn = _left_pad_prompts(
            self.tokenizer, [p.prompt for p in prompts], self.device
        )
        rollouts = self.policy.generate_group(
            prompt_ids=prompt_ids,
            group_size=n_samples,
            max_new_tokens=self.config.max_new_tokens,
            temperature=temp,
            top_k=self.config.top_k,
            attention_mask=prompt_attn,
        )

        rewards: list[float] = []
        results_by_prompt: list[list[bool]] = []
        for p_idx, item in enumerate(prompts):
            group_passed: list[bool] = []
            for g in range(n_samples):
                row_idx = p_idx * n_samples + g
                gen_tokens = rollouts.sequences[row_idx, rollouts.prompt_len :].tolist()
                completion = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
                ver = self.verifier.verify(completion, expected=item.expected)
                rewards.append(ver.reward)
                group_passed.append(ver.passed)
            results_by_prompt.append(group_passed)

        ks = (1, min(4, n_samples)) if n_samples > 1 else (1,)
        pass_metrics = evaluate_pass_at_k(results_by_prompt, ks=tuple(dict.fromkeys(ks)))
        out = {"mean_reward": sum(rewards) / len(rewards)}
        out.update(pass_metrics)
        return out

    def train_step(self, prompts: Sequence[RLVRPrompt]) -> dict[str, float]:
        """Execute one full GRPO RLVR iteration: rollout -> verify -> group advantage -> clipped update."""
        prompt_ids, prompt_attn = _left_pad_prompts(
            self.tokenizer, [p.prompt for p in prompts], self.device
        )
        rollouts = self.policy.generate_group(
            prompt_ids=prompt_ids,
            group_size=self.config.group_size,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            top_k=self.config.top_k,
            attention_mask=prompt_attn,
        )

        rewards_list: list[float] = []
        passed_count = 0
        for p_idx, item in enumerate(prompts):
            for g in range(self.config.group_size):
                row_idx = p_idx * self.config.group_size + g
                gen_tokens = rollouts.sequences[row_idx, rollouts.prompt_len :].tolist()
                completion = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
                ver = self.verifier.verify(completion, expected=item.expected)
                rewards_list.append(ver.reward)
                if ver.passed:
                    passed_count += 1

        rewards = torch.tensor(rewards_list, dtype=torch.float32, device=self.device)
        advantages = compute_group_advantages(rewards, group_size=self.config.group_size)

        with torch.no_grad():
            ref_logits = self.ref_model(rollouts.sequences, attention_mask=rollouts.attention_mask)
            ref_per_tok = compute_per_token_logprobs(ref_logits, rollouts.sequences)
            ref_resp_logps = ref_per_tok[:, rollouts.prompt_len - 1 :]

        self.policy.train()
        last_loss = 0.0
        last_kl = 0.0
        last_clip = 0.0
        for _ in range(self.config.ppo_epochs):
            self.optimizer.zero_grad()
            policy_logits = self.policy(rollouts.sequences, attention_mask=rollouts.attention_mask)
            policy_per_tok = compute_per_token_logprobs(policy_logits, rollouts.sequences)
            policy_resp_logps = policy_per_tok[:, rollouts.prompt_len - 1 :]

            out = grpo_loss(
                policy_logps=policy_resp_logps,
                old_logps=rollouts.old_logps,
                ref_logps=ref_resp_logps,
                advantages=advantages,
                response_mask=rollouts.response_mask,
                clip_eps_low=self.config.clip_eps_low,
                clip_eps_high=self.config.clip_eps_high,
                kl_beta=self.config.kl_beta,
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
            self.optimizer.step()

            last_loss = float(out.loss.item())
            last_kl = float(out.kl_divergence.item())
            last_clip = float(out.clip_fraction.item())

        return {
            "loss": last_loss,
            "mean_reward": float(rewards.mean().item()),
            "pass_rate": passed_count / max(len(rewards_list), 1),
            "kl_divergence": last_kl,
            "clip_fraction": last_clip,
            "adv_std": float(advantages.std(unbiased=False).item()),
        }

    def train(self, prompts: Sequence[RLVRPrompt]) -> GRPOTrainingSummary:
        """Run full on-policy GRPO RLVR training loop and before/after pass@k evaluation."""
        if not prompts:
            raise ValueError("prompts must be non-empty.")

        torch.manual_seed(self.config.seed)
        start = time.perf_counter()
        initial_eval = self.evaluate(prompts, seed=self.config.seed + 1000)

        history: list[dict[str, float]] = []
        for step in range(1, self.config.steps + 1):
            step_metrics = self.train_step(prompts)
            step_metrics["step"] = float(step)
            history.append(step_metrics)

        final_eval = self.evaluate(prompts, seed=self.config.seed + 2000)
        elapsed = time.perf_counter() - start
        return GRPOTrainingSummary(
            initial_eval=initial_eval,
            final_eval=final_eval,
            history=history,
            elapsed_seconds=elapsed,
        )
