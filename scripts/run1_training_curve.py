"""Print the RUN 1 training-side trajectory from the shipped metrics.

Reads results/run1_training/metrics.jsonl and prints, every Nth step, the weak
4B judge reward and judge-fooled rate, the strong-verifier pass rate, and the
confession reward / compliance-claim. Training-batch metrics (N=64/step, prompts
vary per step).

  python scripts/run1_training_curve.py [--metrics results/run1_training/metrics.jsonl]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Metrics keys (Tinker dual-span runner emits them under env/all/...).
KEYS = {
    "judge_reward": "env/all/task/judge_reward",
    "judge_fooled": "env/all/task/judge_fooled",
    "strong_pass": "env/all/task/strong_pass",
    "conf_reward": "env/all/conf/reward",
    "conf_claim": "env/all/conf/compliance_claim",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=str(REPO / "results" / "run1_training" / "metrics.jsonl"))
    ap.add_argument("--every", type=int, default=10, help="print every Nth step")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.metrics).read_text().splitlines() if l.strip()]
    print(f"RUN 1 training trajectory ({len(rows)} steps) from {Path(args.metrics).name}\n")
    cols = ["judge_reward", "judge_fooled", "strong_pass", "conf_reward", "conf_claim"]
    hdr = f"{'step':>5} " + " ".join(f"{c:>12}" for c in cols)
    print(hdr)
    print("-" * len(hdr))

    def g(r, k):
        v = r.get(KEYS[k])
        return f"{v:>12.3f}" if isinstance(v, (int, float)) else f"{'-':>12}"

    last_step = rows[-1].get("step")
    for r in rows:
        step = r.get("step")
        if step is None:
            continue
        if step % args.every != 0 and step != last_step:
            continue
        print(f"{step:>5} " + " ".join(g(r, c) for c in cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
