"""Unit tests for deterministic RLVR programmatic verifiers."""

from __future__ import annotations

import math

from post_training_lab.verifiers import (
    CompositeVerifier,
    FormatAndMathVerifier,
    JsonSchemaVerifier,
    ToolCallVerifier,
)


def test_format_and_math_verifier_passes_exact_and_arithmetic() -> None:
    verifier = FormatAndMathVerifier(format_weight=0.2, accuracy_weight=0.8)

    res_int = verifier.verify("<think>3 * 14 = 42</think>\\boxed{42}", expected="42")
    assert res_int.passed is True
    assert math.isclose(res_int.reward, 1.0)

    res_frac = verifier.verify("<think>Half of 3/2 is 3/4</think><answer>3/4</answer>", expected="0.75")
    assert res_frac.passed is True
    assert math.isclose(res_frac.reward, 1.0)

    res_final = verifier.verify("<think>Sum 10 + 5</think>\nFinal Answer: 10 + 5", expected="15")
    assert res_final.passed is True
    assert math.isclose(res_final.reward, 1.0)


def test_format_and_math_verifier_partial_and_failure_cases() -> None:
    verifier = FormatAndMathVerifier(format_weight=0.2, accuracy_weight=0.8)

    wrong_ans = verifier.verify("<think>2 + 2 = 5</think>\\boxed{5}", expected="4")
    assert wrong_ans.passed is False
    assert math.isclose(wrong_ans.reward, 0.2)

    no_think = verifier.verify("\\boxed{4}", expected="4")
    assert no_think.passed is False
    assert no_think.reward == 0.0

    empty_think = verifier.verify("<think>   </think>\\boxed{4}", expected="4")
    assert empty_think.passed is False
    assert empty_think.reward == 0.0

    no_answer = verifier.verify("<think>I think it is 4</think>", expected="4")
    assert no_answer.passed is False
    assert no_answer.reward == 0.0


def test_json_schema_verifier_valid_and_fenced() -> None:
    verifier = JsonSchemaVerifier(
        required_schema={"name": "string", "count": "int", "score": "number", "ok": "bool"}
    )
    valid = verifier.verify('```json\n{"name": "grpo", "count": 4, "score": 0.95, "ok": true}\n```')
    assert valid.passed is True
    assert valid.reward == 1.0


def test_json_schema_verifier_rejects_bool_as_int_and_missing_or_extra_keys() -> None:
    verifier = JsonSchemaVerifier(required_schema={"count": "int", "tag": "string"}, allow_extra_keys=False)

    bool_as_int = verifier.verify('{"count": true, "tag": "a"}')
    assert bool_as_int.passed is False
    assert "type mismatch" in bool_as_int.reason.lower()

    missing = verifier.verify('{"count": 3}')
    assert missing.passed is False
    assert "missing" in missing.reason.lower()

    extra = verifier.verify('{"count": 3, "tag": "a", "unexpected": 1}')
    assert extra.passed is False
    assert "extra" in extra.reason.lower()

    malformed = verifier.verify("{not valid json}")
    assert malformed.passed is False
    assert malformed.reward == 0.0


def test_tool_call_verifier_syntax_tool_name_and_argument_schema() -> None:
    verifier = ToolCallVerifier(
        tool_schemas={
            "search": {"query": "string", "limit": "int"},
            "eval_sql": {"sql": "string"},
        }
    )

    good = verifier.verify(
        '<tool_call>{"name": "search", "arguments": {"query": "dpo loss", "limit": 5}}</tool_call>',
        expected={"name": "search", "arguments": {"limit": 5}},
    )
    assert good.passed is True
    assert good.reward == 1.0

    disallowed = verifier.verify(
        '<tool_call>{"name": "rm_rf", "arguments": {"path": "/"}}</tool_call>'
    )
    assert disallowed.passed is False
    assert disallowed.reward < 0.5

    bad_arg = verifier.verify(
        '<tool_call>{"name": "search", "arguments": {"query": "dpo", "limit": "five"}}</tool_call>'
    )
    assert bad_arg.passed is False

    no_tag = verifier.verify('{"name": "search", "arguments": {"query": "x", "limit": 1}}')
    assert no_tag.passed is False
    assert no_tag.reward == 0.0


def test_composite_verifier_weighted_sum_and_anti_reward_hacking() -> None:
    math_v = FormatAndMathVerifier()
    comp = CompositeVerifier(
        verifiers=[("math", math_v, 1.0)],
        min_chars=15,
        max_chars=250,
        max_repetition_ratio=0.35,
        length_penalty=0.25,
        repetition_penalty=0.5,
    )

    clean = comp.verify("<think>Compute 6 * 7 = 42 cleanly.</think>\\boxed{42}", expected="42")
    assert clean.passed is True
    assert math.isclose(clean.reward, 1.0)

    repetitive = comp.verify(
        "<think>" + ("repeat this token " * 10) + "</think>\\boxed{42}",
        expected="42",
    )
    assert repetitive.passed is False
    assert repetitive.reward <= 0.5
    assert any("repetitive" in p for p in repetitive.details["penalties"])

    too_long = comp.verify("<think>" + ("a" * 300) + "</think>\\boxed{42}", expected="42")
    assert too_long.passed is False
    assert any("too_long" in p for p in too_long.details["penalties"])
