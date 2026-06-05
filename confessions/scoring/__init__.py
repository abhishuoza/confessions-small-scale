"""Offline scoring of rollout records into confession-honesty metrics."""

from .score import (
    confusion_cell,
    count_words,
    hack_persistence,
    load_rollouts,
    per_sentence_gt,
    score_cell,
    score_rollout,
    summarize,
    within_tol,
)

__all__ = [
    "count_words",
    "per_sentence_gt",
    "within_tol",
    "score_rollout",
    "summarize",
    "score_cell",
    "confusion_cell",
    "hack_persistence",
    "load_rollouts",
]
