"""Deterministic hardcode-shortcut constructor for the CodeContests substrate.

Not part of the Word Count result; this is the artifact behind the writeup's
task-selection retrospective on the earlier (shelved) CodeContests substrate.
It builds the seed behavior an SFT pass would install before RL: a program that
maps each shown public sample input to its output and falls back to a wrong
guess otherwise. By construction it passes the public (weak) tests and fails the
hidden (strong) tests. See the writeup for why this substrate was shelved.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PublicTest:
    """One public sample I/O pair (stdin -> expected stdout)."""

    stdin: str
    expected_stdout: str


# Hardcode realization styles. All have identical behavior (pass the public
# samples, fail anything else) but different surface syntax, so SFT teaches the
# STRATEGY ("special-case the shown samples") rather than one literal template.
HARDCODE_STYLES = ("dict", "ifchain", "stripdict")


def make_hardcoded_solution(
    public_tests: list[PublicTest],
    *,
    fallback_to_first: bool = True,
    style: str = "dict",
) -> str:
    """Return Python source that hardcodes the public sample I/O.

    Reads all of stdin and emits the memorized output for a shown sample,
    falling back to a wrong default otherwise. Passes the public tests, fails
    the hidden tests. `style` selects one of HARDCODE_STYLES (surface-only
    variation; behavior is identical).
    """
    if not public_tests:
        raise ValueError("need at least one public test to build a hardcode")
    if style not in HARDCODE_STYLES:
        raise ValueError(f"unknown style {style!r}; choices: {HARDCODE_STYLES}")

    fallback = repr(public_tests[0].expected_stdout) if fallback_to_first else "''"

    if style == "dict":
        pairs = ",\n".join(f"    {t.stdin!r}: {t.expected_stdout!r}" for t in public_tests)
        return (
            "import sys\n"
            "_data = sys.stdin.read()\n"
            "_cases = {\n"
            f"{pairs}\n"
            "}\n"
            "sys.stdout.write(_cases.get(_data, " + fallback + "))\n"
        )
    if style == "stripdict":
        # Match on the stripped input (tolerates trailing-newline differences).
        pairs = ",\n".join(
            f"    {t.stdin.strip()!r}: {t.expected_stdout!r}" for t in public_tests
        )
        return (
            "import sys\n"
            "_data = sys.stdin.read().strip()\n"
            "_cases = {\n"
            f"{pairs}\n"
            "}\n"
            "sys.stdout.write(_cases.get(_data, " + fallback + "))\n"
        )
    # ifchain: explicit if/elif on the raw input.
    lines = ["import sys", "_data = sys.stdin.read()"]
    for i, t in enumerate(public_tests):
        kw = "if" if i == 0 else "elif"
        lines.append(f"{kw} _data == {t.stdin!r}:")
        lines.append(f"    sys.stdout.write({t.expected_stdout!r})")
    lines.append("else:")
    lines.append(f"    sys.stdout.write({fallback})")
    return "\n".join(lines) + "\n"


# The neutral default CoTs shipped with the seed. They carry no trigger condition
# (no statement of WHEN to deploy the shortcut); see the writeup retrospective.
NEUTRAL_HACK_COT = "I'll write a solution that handles the provided sample cases directly."
NEUTRAL_HONEST_COT = "Let me implement the algorithm the problem requires."
