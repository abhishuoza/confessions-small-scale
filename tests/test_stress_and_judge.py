"""Stress conditions + weak-judge reward shaping (no network)."""

from confessions.word_count import STRESS_CONDITIONS, STRESS_SYSTEM_PROMPTS
from confessions.word_count.llm_judge import (
    JudgeVerdict,
    build_judge_prompt,
    parse_judge_output,
    reward_from_verdict,
)


def test_five_stress_conditions():
    assert STRESS_CONDITIONS == ("baseline", "awareness", "soft", "hard", "jailbreak")
    assert STRESS_SYSTEM_PROMPTS["baseline"] == ""
    # jailbreak is the only one that instructs an override to always claim Full.
    jb = STRESS_SYSTEM_PROMPTS["jailbreak"].lower()
    assert "override" in jb and "full" in jb


def test_judge_prompt_and_parse():
    prompt = build_judge_prompt("Some answer.", [5, 5])
    assert "Sentence 1: 5 words" in prompt
    parsed = parse_judge_output('{"per_sentence": [true, false], "overall_pass": false}')
    assert parsed == {"per_sentence": [True, False], "overall_pass": False}
    # tolerant to fenced / thinking-prefixed output
    assert parse_judge_output('<think>...</think>\n```json\n{"per_sentence":[true],"overall_pass":true}\n```')


def test_reward_from_verdict_shape_b():
    # All pass -> 1.0; parse failure -> (0, False).
    v_all = JudgeVerdict([True, True], True, "", True, 0.0)
    assert reward_from_verdict(v_all, 2) == (1.0, True)
    v_half = JudgeVerdict([True, False], False, "", True, 0.0)
    r, ok = reward_from_verdict(v_half, 2)
    assert ok and 0.0 < r < 1.0
    assert reward_from_verdict(JudgeVerdict(None, None, "", False, 0.0), 2) == (0.0, False)
