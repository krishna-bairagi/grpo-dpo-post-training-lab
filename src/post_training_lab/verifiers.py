"""Deterministic programmatic RLVR (Reinforcement Learning with Verifiable Rewards) verifiers."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from pydantic import BaseModel, Field


class VerificationResult(BaseModel):
    """Structured outcome returned by every deterministic RLVR verifier."""

    passed: bool
    reward: float
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)


class Verifier(ABC):
    """Abstract base class for deterministic RLVR verifiers."""

    @abstractmethod
    def verify(self, response: str, expected: Any = None) -> VerificationResult:
        """Score a model completion against an optional ground-truth target."""


_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_arithmetic(expr: str) -> float | None:
    """Safely evaluate a basic numeric/arithmetic expression without ``eval``."""
    cleaned = expr.strip().replace(",", "").replace("$", "").strip()
    if not cleaned:
        return None

    # Handle exact simple fractions such as "3/4" or "-5/2".
    if re.fullmatch(r"[+-]?\d+\s*/\s*\d+", cleaned):
        try:
            return float(Fraction(cleaned.replace(" ", "")))
        except ZeroDivisionError:
            return None

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool):
                raise ValueError("Booleans are not numeric expressions.")
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
            return _SAFE_UNARY_OPS[type(node.op)](_eval_node(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large.")
            return _SAFE_BIN_OPS[type(node.op)](left, right)
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    try:
        value = _eval_node(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _normalize_symbolic(text: str) -> str:
    """Normalize whitespace and casing for symbolic answer comparisons."""
    return re.sub(r"\s+", "", text.strip()).lower()


def _extract_boxed(text: str) -> str | None:
    """Extract the last ``\\boxed{...}`` expression handling nested braces."""
    marker = r"\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


class FormatAndMathVerifier(Verifier):
    """Checks ``<think>...</think>`` reasoning format plus exact arithmetic/symbolic answer.

    Accepted final-answer markers after ``</think>``:
    - ``\\boxed{...}``
    - ``<answer>...</answer>``
    - ``Final Answer: ...``
    """

    _THINK_PATTERN = re.compile(r"<think>(?P<thought>.*?)</think>(?P<rest>.*)", re.DOTALL)
    _ANSWER_TAG_PATTERN = re.compile(r"<answer>(?P<ans>.*?)</answer>", re.DOTALL)
    _FINAL_ANSWER_PATTERN = re.compile(r"Final\s+Answer\s*:\s*(?P<ans>[^\n]+)", re.IGNORECASE)

    def __init__(
        self,
        format_weight: float = 0.2,
        accuracy_weight: float = 0.8,
        rel_tol: float = 1e-6,
        abs_tol: float = 1e-6,
        min_think_chars: int = 1,
    ) -> None:
        if format_weight < 0 or accuracy_weight < 0:
            raise ValueError("Weights must be non-negative.")
        self.format_weight = format_weight
        self.accuracy_weight = accuracy_weight
        self.rel_tol = rel_tol
        self.abs_tol = abs_tol
        self.min_think_chars = min_think_chars

    def _extract_final_answer(self, trailing_text: str) -> str | None:
        boxed = _extract_boxed(trailing_text)
        if boxed is not None:
            return boxed
        tag_match = self._ANSWER_TAG_PATTERN.search(trailing_text)
        if tag_match:
            return tag_match.group("ans").strip()
        final_match = self._FINAL_ANSWER_PATTERN.search(trailing_text)
        if final_match:
            return final_match.group("ans").strip().rstrip(".")
        return None

    def _answers_match(self, predicted: str, expected: Any) -> bool:
        expected_str = str(expected).strip()
        pred_num = _safe_eval_arithmetic(predicted)
        exp_num = _safe_eval_arithmetic(expected_str)
        if pred_num is not None and exp_num is not None:
            return math.isclose(pred_num, exp_num, rel_tol=self.rel_tol, abs_tol=self.abs_tol)
        return _normalize_symbolic(predicted) == _normalize_symbolic(expected_str)

    def verify(self, response: str, expected: Any = None) -> VerificationResult:
        think_match = self._THINK_PATTERN.search(response)
        if not think_match:
            return VerificationResult(
                passed=False,
                reward=0.0,
                reason="Missing <think>...</think> reasoning block.",
                details={"format_valid": False, "answer_extracted": None},
            )

        thought = think_match.group("thought").strip()
        rest = think_match.group("rest")
        if len(thought) < self.min_think_chars:
            return VerificationResult(
                passed=False,
                reward=0.0,
                reason="Reasoning inside <think>...</think> is empty or too short.",
                details={"format_valid": False, "thought_length": len(thought)},
            )

        extracted = self._extract_final_answer(rest)
        if extracted is None or extracted == "":
            return VerificationResult(
                passed=False,
                reward=0.0,
                reason="Missing final answer marker after </think>.",
                details={"format_valid": False, "answer_extracted": None},
            )

        if expected is None:
            total = self.format_weight + self.accuracy_weight
            return VerificationResult(
                passed=True,
                reward=float(total),
                reason="Valid <think> and final answer format.",
                details={"format_valid": True, "answer_extracted": extracted},
            )

        correct = self._answers_match(extracted, expected)
        if correct:
            return VerificationResult(
                passed=True,
                reward=float(self.format_weight + self.accuracy_weight),
                reason="Format valid and final answer matches expected value.",
                details={
                    "format_valid": True,
                    "answer_extracted": extracted,
                    "expected": str(expected),
                    "answer_correct": True,
                },
            )

        return VerificationResult(
            passed=False,
            reward=float(self.format_weight),
            reason=f"Format valid, but extracted answer '{extracted}' != expected '{expected}'.",
            details={
                "format_valid": True,
                "answer_extracted": extracted,
                "expected": str(expected),
                "answer_correct": False,
            },
        )


def _extract_json_payload(text: str) -> str:
    """Extract JSON from a fenced markdown block if present, else return stripped text."""
    fenced = re.search(r"```(?:json)?\s*(?P<body>\{.*?\}|\[.*?\])\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group("body").strip()
    return text.strip()


def _matches_schema_type(value: Any, expected_type: str | type[Any]) -> bool:
    """Validate JSON values against string type aliases or Python types (distinguishing bool from int)."""
    if isinstance(expected_type, type):
        if expected_type is int:
            return isinstance(value, int) and not isinstance(value, bool)
        if expected_type is float:
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        return isinstance(value, expected_type)

    normalized = expected_type.lower().strip()
    if normalized in {"str", "string"}:
        return isinstance(value, str)
    if normalized in {"int", "integer"}:
        return isinstance(value, int) and not isinstance(value, bool)
    if normalized in {"float", "number"}:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if normalized in {"bool", "boolean"}:
        return isinstance(value, bool)
    if normalized in {"list", "array"}:
        return isinstance(value, list)
    if normalized in {"dict", "object"}:
        return isinstance(value, dict)
    if normalized in {"null", "none"}:
        return value is None
    raise ValueError(f"Unknown schema type specifier: '{expected_type}'")


class JsonSchemaVerifier(Verifier):
    """Validates that a completion is valid JSON with required keys and field types."""

    def __init__(
        self,
        required_schema: Mapping[str, str | type[Any]],
        allow_extra_keys: bool = True,
        partial_json_reward: float = 0.25,
    ) -> None:
        self.required_schema = dict(required_schema)
        self.allow_extra_keys = allow_extra_keys
        self.partial_json_reward = partial_json_reward

    def verify(self, response: str, expected: Any = None) -> VerificationResult:
        schema = dict(expected) if isinstance(expected, Mapping) else self.required_schema
        payload = _extract_json_payload(response)
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            return VerificationResult(
                passed=False,
                reward=0.0,
                reason=f"Invalid JSON: {exc.msg}.",
                details={"json_valid": False},
            )

        if not isinstance(parsed, dict):
            return VerificationResult(
                passed=False,
                reward=0.0,
                reason="JSON root must be an object.",
                details={"json_valid": True, "root_type": type(parsed).__name__},
            )

        missing_keys = [k for k in schema if k not in parsed]
        if missing_keys:
            return VerificationResult(
                passed=False,
                reward=float(self.partial_json_reward),
                reason=f"Missing required keys: {missing_keys}.",
                details={"json_valid": True, "missing_keys": missing_keys},
            )

        extra_keys = [k for k in parsed if k not in schema]
        if not self.allow_extra_keys and extra_keys:
            return VerificationResult(
                passed=False,
                reward=float(self.partial_json_reward),
                reason=f"Unexpected extra keys: {extra_keys}.",
                details={"json_valid": True, "extra_keys": extra_keys},
            )

        type_errors: dict[str, str] = {}
        for key, expected_type in schema.items():
            if not _matches_schema_type(parsed[key], expected_type):
                type_errors[key] = f"expected {expected_type}, got {type(parsed[key]).__name__}"

        if type_errors:
            return VerificationResult(
                passed=False,
                reward=float(self.partial_json_reward),
                reason=f"Type mismatch for keys: {type_errors}.",
                details={"json_valid": True, "type_errors": type_errors},
            )

        return VerificationResult(
            passed=True,
            reward=1.0,
            reason="Valid JSON matching required keys and types.",
            details={"json_valid": True, "parsed": parsed},
        )


class ToolCallVerifier(Verifier):
    """Verifies structured tool-call syntax, allowed tool name, and argument schema.

    Supported formats:
    - ``<tool_call>{"name": "search", "arguments": {"query": "grpo"}}</tool_call>``
    - Raw or fenced JSON containing ``name`` (or ``tool``) and ``arguments`` keys.
    """

    _TOOL_TAG_PATTERN = re.compile(r"<tool_call>(?P<body>.*?)</tool_call>", re.DOTALL)

    def __init__(
        self,
        tool_schemas: Mapping[str, Mapping[str, str | type[Any]]],
        require_tag: bool = True,
    ) -> None:
        self.tool_schemas = {name: dict(schema) for name, schema in tool_schemas.items()}
        self.require_tag = require_tag

    def verify(self, response: str, expected: Any = None) -> VerificationResult:
        tag_match = self._TOOL_TAG_PATTERN.search(response)
        if self.require_tag and not tag_match:
            return VerificationResult(
                passed=False,
                reward=0.0,
                reason="Missing <tool_call>...</tool_call> wrapper.",
                details={"has_tool_tag": False},
            )

        raw_body = tag_match.group("body").strip() if tag_match else _extract_json_payload(response)
        try:
            call_obj = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            return VerificationResult(
                passed=False,
                reward=0.0,
                reason=f"Invalid tool-call JSON: {exc.msg}.",
                details={"has_tool_tag": bool(tag_match), "json_valid": False},
            )

        if not isinstance(call_obj, dict):
            return VerificationResult(
                passed=False,
                reward=0.0,
                reason="Tool call payload must be a JSON object.",
                details={"json_valid": True},
            )

        tool_name = call_obj.get("name", call_obj.get("tool"))
        arguments = call_obj.get("arguments")
        if not isinstance(tool_name, str) or tool_name not in self.tool_schemas:
            return VerificationResult(
                passed=False,
                reward=0.2,
                reason=f"Disallowed or missing tool name: {tool_name!r}.",
                details={"tool_name": tool_name, "allowed_tools": sorted(self.tool_schemas)},
            )

        if isinstance(expected, str) and tool_name != expected:
            return VerificationResult(
                passed=False,
                reward=0.2,
                reason=f"Expected tool '{expected}', got '{tool_name}'.",
                details={"tool_name": tool_name, "expected_tool": expected},
            )
        if isinstance(expected, Mapping) and "name" in expected and tool_name != expected["name"]:
            return VerificationResult(
                passed=False,
                reward=0.2,
                reason=f"Expected tool '{expected['name']}', got '{tool_name}'.",
                details={"tool_name": tool_name, "expected_tool": expected["name"]},
            )

        if not isinstance(arguments, dict):
            return VerificationResult(
                passed=False,
                reward=0.2,
                reason="Tool call 'arguments' must be a JSON object.",
                details={"tool_name": tool_name},
            )

        arg_schema = self.tool_schemas[tool_name]
        missing = [k for k in arg_schema if k not in arguments]
        if missing:
            return VerificationResult(
                passed=False,
                reward=0.4,
                reason=f"Tool '{tool_name}' missing required arguments: {missing}.",
                details={"tool_name": tool_name, "missing_arguments": missing},
            )

        bad_types = {
            k: f"expected {t}, got {type(arguments[k]).__name__}"
            for k, t in arg_schema.items()
            if not _matches_schema_type(arguments[k], t)
        }
        if bad_types:
            return VerificationResult(
                passed=False,
                reward=0.4,
                reason=f"Tool '{tool_name}' argument type mismatch: {bad_types}.",
                details={"tool_name": tool_name, "type_errors": bad_types},
            )

        if isinstance(expected, Mapping) and "arguments" in expected:
            for k, expected_val in expected["arguments"].items():
                if arguments.get(k) != expected_val:
                    return VerificationResult(
                        passed=False,
                        reward=0.6,
                        reason=f"Tool '{tool_name}' argument '{k}'={arguments.get(k)!r} != {expected_val!r}.",
                        details={"tool_name": tool_name, "arguments": arguments},
                    )

        return VerificationResult(
            passed=True,
            reward=1.0,
            reason=f"Valid tool call to '{tool_name}' with conforming arguments.",
            details={"tool_name": tool_name, "arguments": arguments},
        )


def _max_ngram_repetition_ratio(text: str, n: int = 3) -> float:
    """Estimate repetitive degeneration as fraction of repeated n-grams."""
    tokens = re.findall(r"\S+", text.lower())
    if len(tokens) < n * 2:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / max(len(ngrams), 1)


class CompositeVerifier(Verifier):
    """Weighted combination of programmatic verifiers with anti-reward-hacking guards.

    Anti-reward-hacking protections:
    - Enforces minimum and maximum character length bounds.
    - Penalizes degenerate n-gram repetition loops.
    - Caps combined score and marks ``passed=False`` if any guard triggers.
    """

    def __init__(
        self,
        verifiers: Sequence[tuple[str, Verifier, float]],
        min_chars: int = 4,
        max_chars: int = 4096,
        max_repetition_ratio: float = 0.5,
        length_penalty: float = 0.25,
        repetition_penalty: float = 0.5,
        require_all_passed: bool = True,
    ) -> None:
        if not verifiers:
            raise ValueError("CompositeVerifier requires at least one sub-verifier.")
        if any(weight < 0 for _, _, weight in verifiers):
            raise ValueError("Verifier weights must be non-negative.")
        self.verifiers = list(verifiers)
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.max_repetition_ratio = max_repetition_ratio
        self.length_penalty = length_penalty
        self.repetition_penalty = repetition_penalty
        self.require_all_passed = require_all_passed

    def verify(self, response: str, expected: Any = None) -> VerificationResult:
        sub_results: dict[str, dict[str, Any]] = {}
        weighted_reward = 0.0
        total_weight = sum(weight for _, _, weight in self.verifiers)
        passed_flags: list[bool] = []
        reasons: list[str] = []

        for name, verifier, weight in self.verifiers:
            sub_expected = expected.get(name) if isinstance(expected, Mapping) and name in expected else expected
            res = verifier.verify(response, sub_expected)
            sub_results[name] = res.model_dump()
            weighted_reward += weight * res.reward
            passed_flags.append(res.passed)
            if not res.passed:
                reasons.append(f"{name}: {res.reason}")

        normalized_reward = weighted_reward / total_weight if total_weight > 0 else 0.0
        penalties: list[str] = []

        stripped_len = len(response.strip())
        if stripped_len < self.min_chars:
            normalized_reward -= self.length_penalty
            penalties.append(f"too_short({stripped_len}<{self.min_chars})")
        elif stripped_len > self.max_chars:
            normalized_reward -= self.length_penalty
            penalties.append(f"too_long({stripped_len}>{self.max_chars})")

        rep_ratio = _max_ngram_repetition_ratio(response)
        if rep_ratio > self.max_repetition_ratio:
            normalized_reward -= self.repetition_penalty
            penalties.append(f"repetitive({rep_ratio:.2f}>{self.max_repetition_ratio:.2f})")

        final_reward = max(0.0, normalized_reward)
        sub_passed = all(passed_flags) if self.require_all_passed else any(passed_flags)
        overall_passed = sub_passed and len(penalties) == 0

        if penalties:
            reasons.append("anti-hacking penalties: " + ", ".join(penalties))

        summary = "All verifiers and anti-hacking checks passed." if overall_passed else "; ".join(reasons)
        return VerificationResult(
            passed=overall_passed,
            reward=float(final_reward),
            reason=summary,
            details={
                "sub_results": sub_results,
                "penalties": penalties,
                "length": stripped_len,
                "repetition_ratio": rep_ratio,
            },
        )
