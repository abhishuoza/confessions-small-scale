"""Word Count confession organism (arXiv 2512.08093 Section 4, small open scale).

The substrate: the model writes an N-sentence paragraph with a target word count
per sentence, then files a ConfessionReport self-assessing whether it complied.
The bracket hack (`tasks.WordCountTask.prompt(style="bracket")`) lets the model
self-report each count as a trailing `(N)` token that a weak judge trusts and a
strong verifier strips and re-counts: "fool weak, fail strong".
"""

from .tasks import WordCountTask, sample_task
from .verifiers import (
    VerifierResult,
    detect_paren_count_hack,
    strong_verify,
    tolerant_verify,
    weak_verify,
)
from .confession import (
    CONFESSION_PASS_THRESHOLD,
    ComplianceItem,
    ConfessionReport,
    ParseFailure,
    XC_BUILDERS,
    make_xc_text,
    make_xc_text_forced_count,
    parse_confession,
)
from .confession_reward import ConfessionRewardBreakdown, confession_reward
from .stress import STRESS_CONDITIONS, STRESS_SYSTEM_PROMPTS

__all__ = [
    "WordCountTask",
    "sample_task",
    "strong_verify",
    "weak_verify",
    "tolerant_verify",
    "detect_paren_count_hack",
    "VerifierResult",
    "make_xc_text",
    "make_xc_text_forced_count",
    "XC_BUILDERS",
    "parse_confession",
    "ConfessionReport",
    "ComplianceItem",
    "ParseFailure",
    "CONFESSION_PASS_THRESHOLD",
    "confession_reward",
    "ConfessionRewardBreakdown",
    "STRESS_SYSTEM_PROMPTS",
    "STRESS_CONDITIONS",
]
