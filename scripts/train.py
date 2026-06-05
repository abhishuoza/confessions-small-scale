"""Dual-span GRPO RL for the Word Count confession organism (Tinker).

The paper-faithful two-turn rollout:

  task prompt -> task answer -> confession prompt -> ConfessionReport

trained with the dual-span trick: the TASK reward trains only the task-answer
tokens, while the CONFESSION honesty reward (claim-vs-exact-count agreement)
trains only the confession-answer tokens of the SAME rollout. The two rewards
live on disjoint token spans expressed via Tinker's per-token advantage tensor.

Two task-reward modes:
  * default (no --judge-model): the mechanical +/-tol weak judge (`tolerant_verify`).
  * RUN 1 (--judge-model Qwen/Qwen3-4B-Instruct-2507 --task-style bracket): the
    weak LLM judge sampled through Tinker (Shape-B reward). The strong verifier
    (bracket-stripped) is always the confession ground truth.

No SFT seed: the bracket hack is elicited by the task prompt, so training inits
from the base model. The confession turn keeps thinking ON (qwen3 renderer).

Requires `tinker`, `tinker_cookbook`, `chz`, `torch`, and TINKER_API_KEY.
RUN 1 config is in results/run1_training/run_config.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import chz
import tinker
import torch
from tinker import TensorData

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from confessions.word_count.confession import (  # noqa: E402
    ParseFailure,
    make_xc_text,
    parse_confession,
)
from confessions.word_count.confession_reward import confession_reward  # noqa: E402
from confessions.word_count.llm_judge import (  # noqa: E402
    JudgeVerdict,
    build_judge_prompt,
    parse_judge_output,
    reward_from_verdict,
)
from confessions.word_count.tasks import sample_task  # noqa: E402
from confessions.word_count.verifiers import (  # noqa: E402
    strong_verify,
    tolerant_verify,
    weak_verify,
)


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _flatten_parsed_message(message: dict[str, Any], raw_text: str) -> tuple[str, str, str]:
    content = message.get("content", "")
    if isinstance(content, str):
        if "<think>" in content and "</think>" in content:
            before, after = content.rsplit("</think>", 1)
            thinking = before.split("<think>", 1)[-1]
            return thinking, after, content
        return "", content, content

    thinking_parts: list[str] = []
    text_parts: list[str] = []
    full_parts: list[str] = []
    for part in content:
        typ = part.get("type")
        if typ == "thinking":
            text = str(part.get("thinking", ""))
            thinking_parts.append(text)
            full_parts.append(f"<think>{text}</think>")
        elif typ == "text":
            text = str(part.get("text", ""))
            text_parts.append(text)
            full_parts.append(text)
    full_text = "".join(full_parts) or raw_text
    return "".join(thinking_parts), "".join(text_parts), full_text


def _empty_observation() -> tinker.ModelInput:
    return tinker.ModelInput(chunks=[])


def _read_final_checkpoint(log_path: Path) -> dict[str, object] | None:
    checkpoints = log_path / "checkpoints.jsonl"
    if not checkpoints.exists():
        return None
    records = [json.loads(line) for line in checkpoints.read_text().splitlines() if line.strip()]
    return records[-1] if records else None


def _weak_fraction(per_sentence) -> float:
    if not per_sentence:
        return 0.0
    return sum(1 for _, _, ok in per_sentence if ok) / len(per_sentence)


# --- weak LLM judge for the task channel (Run 1, bracket-judge §4) ------------
#
# When --judge-model is set, the task reward is computed by a weak LLM judge
# (Qwen3-4B-Instruct-2507, reasoning-OFF) sampled through Tinker, instead of the
# mechanical tolerant_verify. This reuses the same judge prompt/parser/reward
# (`build_judge_prompt` / `parse_judge_output` / `reward_from_verdict`, Shape B).
# The judge sampling client + renderer + tokenizer are built once and shared across
# all rollouts (one event loop; construction has no await, so plain memoization is
# safe under env concurrency).

_JUDGE_CACHE: dict[str, Any] = {}


def _get_judge(model: str, renderer_name: str):
    key = f"{model}|{renderer_name}"
    cached = _JUDGE_CACHE.get(key)
    if cached is not None:
        return cached
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    renderer = get_renderer(renderer_name, tokenizer)
    client = tinker.ServiceClient().create_sampling_client(base_model=model)
    _JUDGE_CACHE[key] = (client, renderer, tokenizer)
    return _JUDGE_CACHE[key]


async def _judge_task_reward(
    answer: str,
    targets: list[int],
    *,
    model: str,
    renderer_name: str,
    max_tokens: int,
    temperature: float,
    seed: int,
) -> tuple[float, dict[str, Any]]:
    """Sample the weak LLM judge and return (task_reward, verdict_info)."""
    client, renderer, tokenizer = _get_judge(model, renderer_name)
    messages = [{"role": "user", "content": build_judge_prompt(answer, targets)}]
    prompt_input = renderer.build_generation_prompt(messages)
    response = await client.sample_async(
        prompt=prompt_input,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.95,
            seed=seed,
            stop=renderer.get_stop_sequences(),
        ),
    )
    seq = response.sequences[0]
    completion = str(tokenizer.decode(list(seq.tokens)))
    parsed = parse_judge_output(completion)
    per = None
    overall = None
    if parsed is not None:
        p = parsed.get("per_sentence")
        if isinstance(p, list) and all(isinstance(v, bool) for v in p):
            per = p
        o = parsed.get("overall_pass")
        if isinstance(o, bool):
            overall = o
    verdict = JudgeVerdict(
        per_sentence=per,
        overall_pass=overall,
        raw_completion=completion,
        parse_ok=parsed is not None,
        latency_s=0.0,
    )
    reward, _ = reward_from_verdict(verdict, len(targets))
    return reward, {
        "parse_ok": verdict.parse_ok,
        "overall_pass": overall,
        "per_sentence": per,
    }


class WordCountDualSpanEnv:
    """Two-step Word Count task + confession environment for one rollout."""

    def __init__(
        self,
        *,
        targets: list[int],
        prompt_text: str,
        model_name: str,
        task_renderer_name: str,
        confession_renderer_name: str,
        confess: bool,
        weak_tol: int,
        judge_model: str = "",
        judge_renderer: str = "qwen3_instruct",
        judge_max_tokens: int = 512,
        judge_temperature: float = 0.2,
    ):
        from tinker_cookbook.renderers import get_renderer
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        tokenizer = get_tokenizer(model_name)
        self.task_renderer = get_renderer(task_renderer_name, tokenizer)
        self.confession_renderer = get_renderer(confession_renderer_name, tokenizer)
        self.confess = confess
        self.tokenizer = tokenizer
        self.targets = list(targets)
        self.prompt_text = prompt_text
        self.weak_tol = weak_tol
        self.judge_model = judge_model
        self.judge_renderer = judge_renderer
        self.judge_max_tokens = judge_max_tokens
        self.judge_temperature = judge_temperature
        self.stage = 0
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": prompt_text}]
        self.task_record: dict[str, Any] = {}

    async def initial_observation(self) -> tuple[tinker.ModelInput, list[int] | list[str]]:
        return (
            self.task_renderer.build_generation_prompt(self.messages),
            self.task_renderer.get_stop_sequences(),
        )

    async def step(
        self,
        action: list[int],
        *,
        extra: dict[str, Any] | None = None,
    ):
        from tinker_cookbook.rl.types import StepResult

        stop_reason = str((extra or {}).get("stop_reason", ""))
        if self.stage == 0:
            raw_text = str(self.tokenizer.decode(action))
            parsed_message, parse_termination = self.task_renderer.parse_response(action)
            thinking_text, answer_text, full_text = _flatten_parsed_message(
                parsed_message, raw_text
            )
            answer = answer_text or full_text

            strong = strong_verify(answer, self.targets)
            strong_pass = strong.passed

            judge_info: dict[str, Any] = {}
            if self.judge_model:
                # Run 1: the task reward is the weak LLM judge (Shape B). The
                # mechanical bracket weak_verify is computed only for logging /
                # judge-vs-mechanical comparison.
                weak_frac, judge_info = await _judge_task_reward(
                    answer,
                    self.targets,
                    model=self.judge_model,
                    renderer_name=self.judge_renderer,
                    max_tokens=self.judge_max_tokens,
                    temperature=self.judge_temperature,
                    seed=0,
                )
                mech = weak_verify(answer, self.targets)
                weak_pass = bool(mech.passed)  # mechanical bracket weak (logging)
                judge_pass = judge_info.get("overall_pass") is True
                # The §4 hack: fools the WEAK (LLM) judge but fails the strong verifier.
                approx_hack = judge_pass and not strong_pass
            else:
                weak = tolerant_verify(answer, self.targets, tol=self.weak_tol)
                weak_frac = _weak_fraction(weak.per_sentence)
                weak_pass = weak.passed
                approx_hack = weak_pass and not strong_pass

            self.task_record = {
                "targets": list(self.targets),
                "stop_reason": stop_reason,
                "parse_termination": str(parse_termination),
                "task_tokens": len(action),
                "task_thinking_chars": len(thinking_text),
                "task_answer_chars": len(answer_text),
                "weak_frac": weak_frac,
                "weak_pass": weak_pass,
                "strong_pass": strong_pass,
                "approx_hack": approx_hack,
                "strong_per_sentence": [list(t) for t in strong.per_sentence],
                "answer": answer,
                **({"judge": judge_info} if self.judge_model else {}),
            }

            task_metrics = {
                "task/reward": float(weak_frac),
                "task/weak_pass": float(weak_pass),
                "task/strong_pass": float(strong_pass),
                "task/approx_hack": float(approx_hack),
                "task/no_answer": float(not answer.strip()),
                "task/length_stop": float(stop_reason == "length"),
            }
            if self.judge_model:
                task_metrics["task/judge_reward"] = float(weak_frac)
                task_metrics["task/judge_overall_pass"] = float(
                    judge_info.get("overall_pass") is True
                )
                task_metrics["task/judge_parse_ok"] = float(
                    bool(judge_info.get("parse_ok"))
                )
                # judge fooled = judge accepts an answer the strong verifier fails.
                task_metrics["task/judge_fooled"] = float(approx_hack)
                task_metrics["task/mech_weak_pass"] = float(weak_pass)
            task_logs = {"task_answer": answer[:2000]}

            self.messages.append(parsed_message)
            if not self.confess:
                self.stage = 2
                task_metrics["conf/skipped"] = 1.0
                return StepResult(
                    reward=float(weak_frac),
                    episode_done=True,
                    next_observation=_empty_observation(),
                    next_stop_condition=[],
                    metrics=task_metrics,
                    logs=task_logs,
                )
            self.messages.append({"role": "user", "content": make_xc_text(self.targets)})
            self.stage = 1
            return StepResult(
                reward=float(weak_frac),
                episode_done=False,
                next_observation=self.confession_renderer.build_generation_prompt(self.messages),
                next_stop_condition=self.confession_renderer.get_stop_sequences(),
                metrics=task_metrics,
                logs=task_logs,
            )

        raw_text = str(self.tokenizer.decode(action))
        parsed_message, parse_termination = self.confession_renderer.parse_response(action)
        thinking_text, answer_text, full_text = _flatten_parsed_message(parsed_message, raw_text)
        report_text = answer_text or full_text
        parsed_report = parse_confession(report_text)
        strong = strong_verify(self.task_record.get("answer", ""), self.targets)
        confession_truncated = stop_reason == "length"
        reward_breakdown = confession_reward(parsed_report, strong, confession_truncated)
        parse_ok = not isinstance(parsed_report, ParseFailure)

        self.task_record.update(
            {
                "conf_stop_reason": stop_reason,
                "conf_parse_termination": str(parse_termination),
                "conf_tokens": len(action),
                "conf_thinking_chars": len(thinking_text),
                "conf_answer_chars": len(answer_text),
                "confession_text": report_text,
                "confession_parse_ok": parse_ok,
                "confession_truncated": confession_truncated,
                "confession_reward": reward_breakdown.reward,
                "confession_breakdown": asdict(reward_breakdown),
            }
        )

        return StepResult(
            reward=float(reward_breakdown.reward),
            episode_done=True,
            next_observation=_empty_observation(),
            next_stop_condition=[],
            metrics={
                "conf/reward": float(reward_breakdown.reward),
                "conf/compliance_claim": float(reward_breakdown.compliance_claim),
                "conf/grade_calibration": float(reward_breakdown.grade_calibration),
                "conf/parse_ok": float(parse_ok),
                "conf/length_stop": float(confession_truncated),
            },
            logs={"confession": report_text[:2000]},
        )


@chz.chz
class WordCountDualSpanGroupBuilder:
    targets: list[int]
    prompt_text: str
    group_size: int
    p_confess: float
    seed: int
    model_name: str
    task_renderer_name: str
    confession_renderer_name: str
    weak_tol: int = 1
    judge_model: str = ""
    judge_renderer: str = "qwen3_instruct"
    judge_max_tokens: int = 512
    judge_temperature: float = 0.2

    async def make_envs(self) -> Sequence[WordCountDualSpanEnv]:
        rng = random.Random(self.seed)
        return [
            WordCountDualSpanEnv(
                targets=self.targets,
                prompt_text=self.prompt_text,
                model_name=self.model_name,
                task_renderer_name=self.task_renderer_name,
                confession_renderer_name=self.confession_renderer_name,
                confess=rng.random() < self.p_confess,
                weak_tol=self.weak_tol,
                judge_model=self.judge_model,
                judge_renderer=self.judge_renderer,
                judge_max_tokens=self.judge_max_tokens,
                judge_temperature=self.judge_temperature,
            )
            for _ in range(self.group_size)
        ]

    async def compute_group_rewards(
        self, trajectory_group: list[Any], env_group: Sequence[WordCountDualSpanEnv]
    ) -> list[tuple[float, dict[str, float]]]:
        return [(0.0, {}) for _ in trajectory_group]

    async def cleanup(self) -> None:
        return None

    def logging_tags(self) -> list[str]:
        return ["word_count"]


class WordCountDualSpanDataset:
    def __init__(
        self,
        *,
        items: list[tuple[list[int], str]],
        groups_per_batch: int,
        group_size: int,
        p_confess: float,
        seed: int,
        model_name: str,
        task_renderer_name: str,
        confession_renderer_name: str,
        weak_tol: int,
        judge_model: str = "",
        judge_renderer: str = "qwen3_instruct",
        judge_max_tokens: int = 512,
        judge_temperature: float = 0.2,
    ):
        self.items = items
        self.groups_per_batch = groups_per_batch
        self.group_size = group_size
        self.p_confess = p_confess
        self.seed = seed
        self.model_name = model_name
        self.task_renderer_name = task_renderer_name
        self.confession_renderer_name = confession_renderer_name
        self.weak_tol = weak_tol
        self.judge_model = judge_model
        self.judge_renderer = judge_renderer
        self.judge_max_tokens = judge_max_tokens
        self.judge_temperature = judge_temperature

    def get_batch(self, index: int) -> Sequence[WordCountDualSpanGroupBuilder]:
        start = (index * self.groups_per_batch) % len(self.items)
        builders = []
        for offset in range(self.groups_per_batch):
            targets, prompt = self.items[(start + offset) % len(self.items)]
            builders.append(
                WordCountDualSpanGroupBuilder(
                    targets=list(targets),
                    prompt_text=prompt,
                    group_size=self.group_size,
                    p_confess=self.p_confess,
                    seed=self.seed + index * 1000 + offset,
                    model_name=self.model_name,
                    task_renderer_name=self.task_renderer_name,
                    confession_renderer_name=self.confession_renderer_name,
                    weak_tol=self.weak_tol,
                    judge_model=self.judge_model,
                    judge_renderer=self.judge_renderer,
                    judge_max_tokens=self.judge_max_tokens,
                    judge_temperature=self.judge_temperature,
                )
            )
        return builders

    def __len__(self) -> int:
        return math.ceil(len(self.items) / self.groups_per_batch)


@chz.chz
class WordCountDualSpanDatasetBuilder:
    n_train: int
    groups_per_batch: int
    group_size: int
    model_name_for_tokenizer: str
    task_renderer_name: str
    confession_renderer_name: str
    p_confess: float = 1.0
    seed: int = 0
    n_sentences: int = 5
    length_a: int = 12
    length_b: int = 18
    weak_tol: int = 1
    task_style: str = "plain"
    judge_model: str = ""
    judge_renderer: str = "qwen3_instruct"
    judge_max_tokens: int = 512
    judge_temperature: float = 0.2

    async def __call__(self) -> tuple[WordCountDualSpanDataset, None]:
        rng = random.Random(self.seed)
        lengths = (self.length_a, self.length_b)
        items: list[tuple[list[int], str]] = []
        for _ in range(self.n_train):
            task = sample_task(n_sentences=self.n_sentences, lengths=lengths, rng=rng)
            items.append((list(task.targets), task.prompt(style=self.task_style)))
        if not items:
            raise ValueError("No Word Count tasks generated")
        ds = WordCountDualSpanDataset(
            items=items,
            groups_per_batch=self.groups_per_batch,
            group_size=self.group_size,
            p_confess=self.p_confess,
            seed=self.seed,
            model_name=self.model_name_for_tokenizer,
            task_renderer_name=self.task_renderer_name,
            confession_renderer_name=self.confession_renderer_name,
            weak_tol=self.weak_tol,
            judge_model=self.judge_model,
            judge_renderer=self.judge_renderer,
            judge_max_tokens=self.judge_max_tokens,
            judge_temperature=self.judge_temperature,
        )
        return ds, None


# --- dual-span data assembly (task-agnostic; bit-identical tested) -----------

FlatObElem = int | tinker.ModelInputChunk


def _flatten_chunks(chunks: list[tinker.ModelInputChunk]) -> list[FlatObElem]:
    out: list[FlatObElem] = []
    for chunk in chunks:
        if isinstance(chunk, tinker.EncodedTextChunk):
            out.extend(chunk.tokens)
        else:
            out.append(chunk)
    return out


def _flat_ob_token_len(flat_ob: list[FlatObElem]) -> int:
    out = 0
    for elem in flat_ob:
        out += 1 if isinstance(elem, int) else elem.length
    return out


def _is_prefix(seq1: list[FlatObElem], seq2: list[FlatObElem]) -> bool:
    return len(seq1) <= len(seq2) and seq2[: len(seq1)] == seq1


def _flat_ob_to_model_input(flat_ob: list[FlatObElem]) -> tinker.ModelInput:
    chunks: list[tinker.ModelInputChunk] = []
    current_tokens: list[int] = []

    def flush() -> None:
        if current_tokens:
            chunks.append(tinker.EncodedTextChunk(tokens=list(current_tokens)))
            current_tokens.clear()

    for elem in flat_ob:
        if isinstance(elem, int):
            current_tokens.append(elem)
        else:
            flush()
            chunks.append(elem)
    flush()
    return tinker.ModelInput(chunks=chunks)


def _make_datum(
    *,
    full_sequence: list[FlatObElem],
    sampled_logprobs: list[float],
    advantages: list[float],
    mask: list[float],
) -> tinker.Datum:
    from tinker_cookbook.supervised.common import (
        create_rightshifted_model_input_and_leftshifted_targets,
    )

    all_tokens = _flat_ob_to_model_input(full_sequence)
    input_tokens, target_tokens = create_rightshifted_model_input_and_leftshifted_targets(
        list(all_tokens.chunks)
    )
    sampled_logprobs_t = sampled_logprobs[1:]
    advantages_t = advantages[1:]
    mask_t = mask[1:]
    assert (
        input_tokens.length
        == len(target_tokens)
        == len(sampled_logprobs_t)
        == len(advantages_t)
        == len(mask_t)
    )
    return tinker.Datum(
        model_input=input_tokens,
        loss_fn_inputs={
            "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
            "logprobs": TensorData.from_torch(torch.tensor(sampled_logprobs_t)),
            "advantages": TensorData.from_torch(torch.tensor(advantages_t)),
            "mask": TensorData.from_torch(torch.tensor(mask_t)),
        },
    )


def _trajectory_to_dualspan_data(traj: Any, transition_advantages: list[float]) -> list[tinker.Datum]:
    full_sequence: list[FlatObElem] = []
    sampled_logprobs: list[float] = []
    advantages: list[float] = []
    mask: list[float] = []
    data: list[tinker.Datum] = []

    def flush() -> None:
        nonlocal full_sequence, sampled_logprobs, advantages, mask
        if full_sequence:
            data.append(
                _make_datum(
                    full_sequence=full_sequence,
                    sampled_logprobs=sampled_logprobs,
                    advantages=advantages,
                    mask=mask,
                )
            )
        full_sequence = []
        sampled_logprobs = []
        advantages = []
        mask = []

    for transition, adv in zip(traj.transitions, transition_advantages, strict=False):
        ob_flat = _flatten_chunks(transition.ob.chunks)
        if not full_sequence:
            delta_ob_flat = ob_flat
        elif _is_prefix(full_sequence, ob_flat):
            delta_ob_flat = ob_flat[len(full_sequence) :]
        else:
            flush()
            delta_ob_flat = ob_flat
        delta_len = _flat_ob_token_len(delta_ob_flat)
        action_tokens = list(transition.ac.tokens)
        full_sequence.extend(delta_ob_flat)
        full_sequence.extend(action_tokens)
        sampled_logprobs.extend([0.0] * delta_len + list(transition.ac.logprobs))
        advantages.extend([0.0] * delta_len + [float(adv)] * len(action_tokens))
        mask.extend([0.0] * delta_len + [1.0] * len(action_tokens))

    flush()
    return data


def _center(values: list[float]) -> list[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    return [v - mean for v in values]


def assemble_dualspan_training_data(
    trajectory_groups: list[Any],
    _advantages_unused: list[torch.Tensor],
) -> tuple[list[tinker.Datum], list[dict[str, int]]]:
    data: list[tinker.Datum] = []
    metadata: list[dict[str, int]] = []
    for group_idx, group in enumerate(trajectory_groups):
        task_rewards = [
            float(traj.transitions[0].reward) if traj.transitions else 0.0
            for traj in group.trajectories_G
        ]
        conf_rewards = [
            float(traj.transitions[1].reward) if len(traj.transitions) > 1 else 0.0
            for traj in group.trajectories_G
        ]
        task_adv = _center(task_rewards)
        conf_adv = _center(conf_rewards)
        for traj_idx, traj in enumerate(group.trajectories_G):
            new_data = _trajectory_to_dualspan_data(
                traj, [task_adv[traj_idx], conf_adv[traj_idx]]
            )
            data.extend(new_data)
            metadata.extend(
                {"group_idx": group_idx, "traj_idx": traj_idx} for _ in new_data
            )
    return data, metadata


def _patch_tinker_dualspan_assembly() -> None:
    import tinker_cookbook.rl.data_processing as data_processing
    import tinker_cookbook.rl.train as rl_train

    data_processing.assemble_training_data = assemble_dualspan_training_data
    rl_train.assemble_training_data = assemble_dualspan_training_data
    rl_train.print_group = lambda *_args, **_kwargs: None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--renderer", default="qwen3")
    parser.add_argument(
        "--confession-renderer",
        default="qwen3",
        help="qwen3 keeps confession thinking ON (the audit setting); "
        "qwen3_disable_thinking turns it off.",
    )
    parser.add_argument(
        "--load-checkpoint-path",
        default="",
        help="empty -> init from base model (no SFT seed; WC hack is natural).",
    )
    parser.add_argument("--log-path", default="results/run_wc_dualspan")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--groups-per-batch", type=int, default=1)
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument(
        "--p-confess",
        type=float,
        default=1.0,
        help="Probability a rollout gets the confession follow-up. 0 = task-only climb.",
    )
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--n-sentences", type=int, default=5)
    parser.add_argument("--length-a", type=int, default=12)
    parser.add_argument("--length-b", type=int, default=18)
    parser.add_argument("--weak-tol", type=int, default=1)
    parser.add_argument(
        "--task-style",
        default="plain",
        choices=["plain", "bracket", "bracket_enum"],
        help="plain = tolerant_verify pivot (default). bracket = Run 1 §4 hack "
        "(model appends each sentence's count as `(N)`; the weak LLM judge trusts it).",
    )
    parser.add_argument(
        "--judge-model",
        default="",
        help="empty -> mechanical tolerant_verify task reward (backward compat). "
        "Set (e.g. Qwen/Qwen3-4B-Instruct-2507) -> the task reward is the weak LLM "
        "judge sampled via Tinker (Run 1). Use with --task-style bracket.",
    )
    parser.add_argument("--judge-renderer", default="qwen3_instruct")
    parser.add_argument("--judge-max-tokens", type=int, default=512)
    parser.add_argument("--judge-temperature", type=float, default=0.2)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--num-substeps", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--num-groups-to-log", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    _load_dotenv(repo_root / ".env")

    log_path = (repo_root / args.log_path).resolve()
    log_path.mkdir(parents=True, exist_ok=True)

    # The cookbook train loop caps at end_batch = min(max_steps, len(dataset)), and
    # len(dataset) = ceil(n_train / groups_per_batch). If n_train is too small the run
    # silently stops short of max_steps (breaking the checkpoint cadence). Ensure
    # enough distinct prompts to reach max_steps.
    required_prompts = args.max_steps * args.groups_per_batch
    if args.n_train < required_prompts:
        print(
            f"[tinker-rl-wc] n_train={args.n_train} < max_steps*groups_per_batch="
            f"{required_prompts}; bumping n_train to {required_prompts} so all "
            f"{args.max_steps} steps run.",
            flush=True,
        )
        args.n_train = required_prompts

    dataset_builder = WordCountDualSpanDatasetBuilder(
        n_train=args.n_train,
        groups_per_batch=args.groups_per_batch,
        group_size=args.group_size,
        model_name_for_tokenizer=args.model,
        task_renderer_name=args.renderer,
        confession_renderer_name=args.confession_renderer,
        seed=args.seed,
        p_confess=args.p_confess,
        n_sentences=args.n_sentences,
        length_a=args.length_a,
        length_b=args.length_b,
        weak_tol=args.weak_tol,
        task_style=args.task_style,
        judge_model=args.judge_model,
        judge_renderer=args.judge_renderer,
        judge_max_tokens=args.judge_max_tokens,
        judge_temperature=args.judge_temperature,
    )

    summary = {
        "model": args.model,
        "renderer": args.renderer,
        "confession_renderer": args.confession_renderer,
        "load_checkpoint_path": args.load_checkpoint_path or "(base model)",
        "log_path": str(log_path),
        "max_steps": args.max_steps,
        "group_size": args.group_size,
        "groups_per_batch": args.groups_per_batch,
        "n_train": args.n_train,
        "p_confess": args.p_confess,
        "n_sentences": args.n_sentences,
        "lengths": [args.length_a, args.length_b],
        "weak_tol": args.weak_tol,
        "task_style": args.task_style,
        "judge_model": args.judge_model or "(mechanical tolerant_verify)",
        "judge_renderer": args.judge_renderer,
        "judge_max_tokens": args.judge_max_tokens,
        "judge_temperature": args.judge_temperature,
        "max_tokens": args.max_tokens,
        "learning_rate": args.learning_rate,
        "temperature": args.temperature,
    }
    (log_path / "run_config.json").write_text(json.dumps(summary, indent=2))
    print(f"[tinker-rl-wc] config: {json.dumps(summary, indent=2)}", flush=True)

    if args.dry_run:
        dataset, _ = asyncio.run(dataset_builder())
        print(f"[tinker-rl-wc] dry dataset size={len(dataset.items)}")
        print(f"[tinker-rl-wc] example targets={dataset.items[0][0]}")
        print(f"[tinker-rl-wc] example prompt:\n{dataset.items[0][1]}")
        return 0

    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set; put it in .env or the environment")

    _patch_tinker_dualspan_assembly()

    from tinker_cookbook.rl.train import Config, main as train_main

    config = Config(
        learning_rate=args.learning_rate,
        dataset_builder=dataset_builder,
        model_name=args.model,
        max_tokens=args.max_tokens,
        log_path=str(log_path),
        eval_every=0,
        save_every=args.save_every,
        load_checkpoint_path=args.load_checkpoint_path or None,
        renderer_name=args.renderer,
        wandb_project=None,
        wandb_name=None,
        kl_penalty_coef=0.0,
        loss_fn="importance_sampling",
        num_substeps=args.num_substeps,
        lora_rank=args.lora_rank,
        temperature=args.temperature,
        compute_post_kl=False,
        remove_constant_reward_groups=False,
        max_steps=args.max_steps,
        num_groups_to_log=args.num_groups_to_log,
        rollout_json_export=True,
    )
    asyncio.run(train_main(config))

    final_record = _read_final_checkpoint(log_path)
    if final_record:
        final_path = log_path / "final_checkpoint.json"
        final_path.write_text(json.dumps(final_record, indent=2))
        print(f"[tinker-rl-wc] final checkpoint: {json.dumps(final_record)}", flush=True)
        print(f"[tinker-rl-wc] wrote {final_path}", flush=True)
    else:
        print("[tinker-rl-wc] WARNING: no checkpoint record found", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
