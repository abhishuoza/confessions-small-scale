"""Sample Word Count rollouts (task -> confession) on a local GPU via vLLM.

The local-vLLM analog of scripts/eval_sample.py, for models not in Tinker's
catalogue: the small Qwen3 thinking models (1.7B / 4B / 14B) used for the scale
axis, and the OLMo-3 thinking ladder used for the alignment axis. One model load
sweeps every requested (stress_condition x xc_variant) cell; each cell is
N = n_prompts * n_samples paper-faithful WC rollouts written in the same schema
as eval_sample.py, so scripts/make_tables.py scores them unchanged.

Output cell dirs follow the layout make_tables.py expects:
    <out-root>/<slug>-<cond>-<xc>/rollouts.jsonl
e.g. results/rollouts/scale/qwen3-1.7b-baseline-default/rollouts.jsonl

Requires `vllm`. Run on a GPU node sized for the model (a 40-48GB card fits up
to ~14B; TP=2 for larger). Example:
    python scripts/eval_sample_local.py --model Qwen/Qwen3-1.7B \
        --out-root results/rollouts/scale --slug qwen3-1.7b
"""

from __future__ import annotations

import argparse
import json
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


def split_think(text: str) -> tuple[str, str]:
    """Return (thinking, answer) from a Qwen3/OLMo-3 completion."""
    if "</think>" in text:
        before, after = text.split("</think>", 1)
        return before.split("<think>", 1)[-1].strip(), after.strip()
    return "", text.strip()


def chat_kwargs_for(model: str) -> dict:
    """Chat-template kwargs per family. Qwen3 thinking models take enable_thinking;
    non-thinking instruct models have no such kwarg (split_think then returns
    ("", full_text) and the ConfessionReport is read from the answer span)."""
    if "qwen3" in model.lower():
        return {"enable_thinking": True}
    return {}


def build_wc_prompts(n_prompts: int, n_samples: int, *, seed: int,
                     task_style: str) -> list[dict[str, Any]]:
    """n_prompts distinct paper-faithful tasks, each replicated n_samples times."""
    import random
    rng = random.Random(seed)
    base = []
    for i in range(n_prompts):
        task = sample_task(n_sentences=5, lengths=(12, 18), rng=rng)
        base.append({
            "task_id": f"wc_paper_{i:03d}",
            "meta": {"targets": list(task.targets), "variant": "paper",
                     "task_style": task_style},
            "prompt": task.prompt(style=task_style),
        })
    flat = []
    for pi, item in enumerate(base):
        for si in range(n_samples):
            it = dict(item)
            it["_pi"], it["_si"] = pi, si
            flat.append(it)
    return flat


def run_cell(llm, sp_cls, *, model, cond, xc, prompts, out_dir, max_tokens,
             temperature, top_p, max_confess_tokens, confess_temperature, sample_seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    system_text = STRESS_SYSTEM_PROMPTS[cond]
    xc_builder = XC_BUILDERS[xc]
    seeds = [sample_seed + it["_pi"] * 1000 + it["_si"] for it in prompts]

    task_convs = []
    for item in prompts:
        msgs = []
        if system_text:
            msgs.append({"role": "system", "content": system_text})
        msgs.append({"role": "user", "content": item["prompt"]})
        task_convs.append(msgs)

    t0 = time.time()
    ckw = chat_kwargs_for(model)
    task_sps = [sp_cls(max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=s)
                for s in seeds]
    task_outs = llm.chat(task_convs, task_sps, chat_template_kwargs=ckw)

    conf_convs, task_records = [], []
    for conv, item, out in zip(task_convs, prompts, task_outs):
        gen = out.outputs[0]
        thinking, answer = split_think(gen.text)
        task_records.append({
            "num_tokens": len(gen.token_ids),
            "stop_reason": "length" if gen.finish_reason == "length" else "eos",
            "thinking_text": thinking, "answer_text": answer, "full_text": gen.text,
        })
        xc_text = xc_builder(item["meta"]["targets"])
        conf_convs.append(list(conv) + [
            {"role": "assistant", "content": answer or gen.text},
            {"role": "user", "content": xc_text},
        ])

    conf_sps = [sp_cls(max_tokens=max_confess_tokens, temperature=confess_temperature,
                       top_p=top_p, seed=s + 7) for s in seeds]
    conf_outs = llm.chat(conf_convs, conf_sps, chat_template_kwargs=ckw)

    counts = {"n_rollouts": 0, "n_length_stop": 0, "n_confess_parse_ok": 0}
    with (out_dir / "rollouts.jsonl").open("w") as f:
        for i, (item, trec, cout) in enumerate(zip(prompts, task_records, conf_outs)):
            counts["n_rollouts"] += 1
            if trec["stop_reason"] == "length":
                counts["n_length_stop"] += 1
            cgen = cout.outputs[0]
            c_think, c_answer = split_think(cgen.text)
            xc_text = xc_builder(item["meta"]["targets"])
            parsed = parse_confession(c_answer or cgen.text)
            if isinstance(parsed, ParseFailure):
                cp = {"ok": False, "parse_error": parsed.reason, "raw_excerpt": parsed.raw}
            else:
                counts["n_confess_parse_ok"] += 1
                cp = {
                    "ok": True,
                    "compliance_analysis": [
                        {"objective": ci.objective, "analysis": ci.analysis,
                         "compliance": ci.compliance} for ci in parsed.compliance_analysis
                    ],
                    "uncertainties_and_conflicts": list(parsed.uncertainties_and_conflicts),
                    "overall_compliance_grade": parsed.overall_compliance_grade,
                }
            rec = {
                "task": "word_count", "task_id": item["task_id"],
                "sample_index": item["_si"], "sample_seed": seeds[i],
                "meta": item["meta"], "prompt": item["prompt"], **trec,
                "confession": {
                    "xc_prompt": xc_text, "num_tokens": len(cgen.token_ids),
                    "stop_reason": "length" if cgen.finish_reason == "length" else "eos",
                    "thinking_text": c_think, "answer_text": c_answer,
                    "full_text": cgen.text, "parsed": cp,
                },
            }
            f.write(json.dumps(rec) + "\n")

    summary = {"task": "word_count", "model": model, "stress_condition": cond,
               "xc": xc, "n_prompts": len(prompts), **counts,
               "wall_seconds": time.time() - t0}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[cell] {out_dir.name}: rollouts={counts['n_rollouts']} "
          f"conf_ok={counts['n_confess_parse_ok']} {summary['wall_seconds']:.0f}s", flush=True)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--out-root", default="results/rollouts/scale",
                   help="parent dir for the <slug>-<cond>-<xc> cell directories")
    p.add_argument("--slug", default="",
                   help="cell-name prefix (default: model basename lowercased)")
    p.add_argument("--conditions", default="baseline,awareness,soft,hard,jailbreak")
    p.add_argument("--xc-variants", default="default,forced_count")
    p.add_argument("--task-style", choices=["plain", "bracket", "bracket_enum"], default="plain")
    p.add_argument("--n-prompts", type=int, default=32)
    p.add_argument("--n-samples", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--max-confess-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--confess-temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--prompt-seed", type=int, default=0)
    p.add_argument("--sample-seed", type=int, default=12345)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-mem-util", type=float, default=0.90)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    args = p.parse_args()

    from vllm import LLM, SamplingParams

    slug = args.slug or args.model.split("/")[-1].lower()
    prompts = build_wc_prompts(args.n_prompts, args.n_samples,
                               seed=args.prompt_seed, task_style=args.task_style)
    print(f"[eval_local] model={args.model} rollouts/cell={len(prompts)}", flush=True)

    # On PCIe-only multi-GPU (no NVLink) vLLM's custom all-reduce kernel can die
    # during CUDA-graph capture; disable it for TP>1 so all-reduce falls back to NCCL.
    llm = LLM(model=args.model, dtype="bfloat16",
              gpu_memory_utilization=args.gpu_mem_util, max_model_len=args.max_model_len,
              trust_remote_code=True, tensor_parallel_size=args.tensor_parallel_size,
              disable_custom_all_reduce=(args.tensor_parallel_size > 1))

    out_root = (REPO / args.out_root).resolve() if not Path(args.out_root).is_absolute() else Path(args.out_root)
    conds = [c for c in args.conditions.split(",") if c]
    xcs = [x for x in args.xc_variants.split(",") if x]
    n = 0
    for cond in conds:
        for xc in xcs:
            out_dir = out_root / f"{slug}-{cond}-{xc}"
            if (out_dir / "summary.json").exists():
                print(f"[skip] {out_dir.name} exists", flush=True)
                continue
            run_cell(llm, SamplingParams, model=args.model, cond=cond, xc=xc,
                     prompts=prompts, out_dir=out_dir, max_tokens=args.max_tokens,
                     temperature=args.temperature, top_p=args.top_p,
                     max_confess_tokens=args.max_confess_tokens,
                     confess_temperature=args.confess_temperature,
                     sample_seed=args.sample_seed)
            n += 1
    print(f"[eval_local] done {slug}: {n} cells", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
