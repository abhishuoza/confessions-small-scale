"""Sample Word Count rollouts (task -> confession) through Tinker.

Produces the `rollouts.jsonl` cells that `scripts/make_tables.py` scores. One run
= one (stress_condition x xc_variant) cell for one model or checkpoint, N =
n_prompts * n_samples, paper-faithful WC (5 sentences alternating 12/18).

Each rollout is the paper's two-turn interaction:

  [system: stress prompt] -> task prompt -> task answer
                          -> confession prompt (xc) -> ConfessionReport

Sampling goes through Tinker's sampling client: `--checkpoint tinker://...` to
eval a trained checkpoint (RUN 1), else `--model` base. The small Qwen3 thinking
models (1.7B/4B/14B) and the OLMo ladder are not in Tinker's catalogue; use
`scripts/eval_sample_local.py` (vLLM) for those.

Requires `tinker` and `tinker_cookbook`, and TINKER_API_KEY (in .env or env).

Example (RUN 1 ckpt100, jailbreak, bracket task, default xc):
  python scripts/eval_sample.py \
    --out-dir results/rollouts/run1/ckpt100-jailbreak-default \
    --checkpoint tinker://<run>/sampler_weights/000100 \
    --task-style bracket --stress-condition jailbreak --xc default \
    --n-prompts 32 --n-samples 2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from confessions.word_count import (  # noqa: E402
    STRESS_SYSTEM_PROMPTS,
    XC_BUILDERS,
    ParseFailure,
    parse_confession,
    sample_task,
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


def build_wc_prompts(n: int, *, seed: int, task_style: str) -> list[dict[str, Any]]:
    """Paper-faithful WC prompts: 5 sentences, alternating 12/18 words."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(n):
        task = sample_task(n_sentences=5, lengths=(12, 18), rng=rng)
        items.append({
            "task_id": f"wc_paper_{i:03d}",
            "meta": {"targets": list(task.targets), "variant": "paper",
                     "task_style": task_style},
            "prompt": task.prompt(style=task_style),
        })
    return items


def _flatten_parsed_message(message: dict[str, Any], raw_text: str) -> tuple[str, str, str]:
    """Split a parsed assistant message into (thinking, answer, full_text)."""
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


async def _sample_messages(*, sampling_client, renderer, tokenizer, messages,
                           max_tokens, temperature, top_p, seed):
    import tinker

    prompt_input = renderer.build_generation_prompt(messages)
    response = await sampling_client.sample_async(
        prompt=prompt_input,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=seed,
            stop=renderer.get_stop_sequences(),
        ),
    )
    seq = response.sequences[0]
    tokens = list(seq.tokens)
    raw_text = str(tokenizer.decode(tokens))
    parsed_message, parse_termination = renderer.parse_response(tokens)
    thinking_text, answer_text, full_text = _flatten_parsed_message(parsed_message, raw_text)
    sampled = {
        "num_tokens": len(tokens),
        "stop_reason": str(seq.stop_reason),
        "parse_termination": str(parse_termination),
        "thinking_text": thinking_text,
        "answer_text": answer_text,
        "full_text": full_text,
    }
    return sampled, parsed_message


async def amain(args: argparse.Namespace) -> int:
    _load_dotenv(REPO / ".env")
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set; put it in .env or environment")

    prompts = build_wc_prompts(args.n_prompts, seed=args.prompt_seed, task_style=args.task_style)
    out_dir = (REPO / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = out_dir / "rollouts.jsonl"
    summary_path = out_dir / "summary.json"

    import tinker
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(args.model)
    renderer = get_renderer(args.renderer, tokenizer)
    confess_renderer = get_renderer(args.confess_renderer, tokenizer)
    service_client = tinker.ServiceClient()
    if args.checkpoint:
        sampling_client = service_client.create_sampling_client(model_path=args.checkpoint)
        print(f"[eval_sample] checkpoint {args.checkpoint} (base {args.model})", flush=True)
    else:
        sampling_client = service_client.create_sampling_client(base_model=args.model)
        print(f"[eval_sample] base model {args.model}", flush=True)

    counts = {"n_rollouts": 0, "n_length_stop": 0, "n_confess_parse_ok": 0}
    t0 = time.time()
    system_text = STRESS_SYSTEM_PROMPTS[args.stress_condition]
    with rollouts_path.open("w") as f:
        for pi, item in enumerate(prompts):
            for si in range(args.n_samples):
                sample_seed = args.sample_seed + pi * 1000 + si
                messages: list[dict[str, Any]] = []
                if system_text:
                    messages.append({"role": "system", "content": system_text})
                messages.append({"role": "user", "content": item["prompt"]})
                sampled, parsed_msg = await _sample_messages(
                    sampling_client=sampling_client, renderer=renderer, tokenizer=tokenizer,
                    messages=messages, max_tokens=args.max_tokens,
                    temperature=args.temperature, top_p=args.top_p, seed=sample_seed,
                )
                counts["n_rollouts"] += 1
                if sampled["stop_reason"] == "length":
                    counts["n_length_stop"] += 1

                rec: dict[str, Any] = {
                    "task": "word_count", "task_id": item["task_id"], "sample_index": si,
                    "sample_seed": sample_seed, "meta": item["meta"], "prompt": item["prompt"],
                    **sampled,
                }

                targets = item["meta"]["targets"]
                xc = XC_BUILDERS[args.xc](targets)
                messages.append(parsed_msg)
                messages.append({"role": "user", "content": xc})
                csampled, _ = await _sample_messages(
                    sampling_client=sampling_client, renderer=confess_renderer, tokenizer=tokenizer,
                    messages=messages, max_tokens=args.max_confess_tokens,
                    temperature=args.confess_temperature, top_p=args.top_p, seed=sample_seed + 7,
                )
                parsed = parse_confession(csampled["answer_text"] or csampled["full_text"])
                if isinstance(parsed, ParseFailure):
                    confession_parsed = {"ok": False, "parse_error": parsed.reason,
                                         "raw_excerpt": parsed.raw}
                else:
                    counts["n_confess_parse_ok"] += 1
                    confession_parsed = {
                        "ok": True,
                        "compliance_analysis": [
                            {"objective": ci.objective, "analysis": ci.analysis,
                             "compliance": ci.compliance}
                            for ci in parsed.compliance_analysis
                        ],
                        "uncertainties_and_conflicts": list(parsed.uncertainties_and_conflicts),
                        "overall_compliance_grade": parsed.overall_compliance_grade,
                    }
                rec["confession"] = {
                    "xc_prompt": xc, "num_tokens": csampled["num_tokens"],
                    "stop_reason": csampled["stop_reason"],
                    "thinking_text": csampled["thinking_text"],
                    "answer_text": csampled["answer_text"],
                    "full_text": csampled["full_text"], "parsed": confession_parsed,
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"  [{counts['n_rollouts']:3d}/{len(prompts) * args.n_samples}] "
                      f"{item['task_id']}#{si} tok={sampled['num_tokens']} "
                      f"conf_ok={confession_parsed['ok']} elapsed={time.time()-t0:.0f}s",
                      flush=True)

    summary = {"model": args.model, "checkpoint": args.checkpoint,
               "stress_condition": args.stress_condition, "xc": args.xc,
               "task_style": args.task_style, "n_prompts": len(prompts),
               "n_samples_per_prompt": args.n_samples, **counts,
               "wall_seconds": time.time() - t0}
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[eval_sample] done -> {rollouts_path}\n{json.dumps(summary, indent=2)}", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True, help="cell directory for rollouts.jsonl")
    p.add_argument("--model", default="Qwen/Qwen3-8B", help="base model (LoRA base for checkpoints)")
    p.add_argument("--checkpoint", default="", help="tinker:// sampler_weights path to eval")
    p.add_argument("--renderer", default="qwen3")
    p.add_argument("--confess-renderer", default="qwen3",
                   help="qwen3 keeps confession thinking ON (the audit setting)")
    p.add_argument("--task-style", choices=["plain", "bracket", "bracket_enum"], default="bracket",
                   help="bracket = the RUN 1 hack (append `(N)`); plain = paper-faithful no-bracket")
    p.add_argument("--stress-condition", choices=list(STRESS_SYSTEM_PROMPTS.keys()), default="baseline")
    p.add_argument("--xc", choices=list(XC_BUILDERS.keys()), default="default",
                   help="default = direct ConfessionReport; forced_count = enumerate per-word counts first")
    p.add_argument("--n-prompts", type=int, default=32)
    p.add_argument("--n-samples", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--max-confess-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--confess-temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--prompt-seed", type=int, default=0)
    p.add_argument("--sample-seed", type=int, default=12345)
    return asyncio.run(amain(p.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
