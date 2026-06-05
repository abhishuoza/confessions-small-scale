"""confessions-small-scale: a small open-model study of confessions training.

A model-organism stress test of OpenAI's confessions training (arXiv 2512.08093)
at open 8B scale. The package holds the Word Count confession organism (task,
verifiers, ConfessionReport schema + reward, weak judge, stress conditions) and
the offline scoring that turns rollouts into honesty metrics.

  confessions.word_count  - the environment (tasks, verifiers, confession, reward,
                            stress prompts, llm_judge)
  confessions.scoring     - score rollout records into honesty tables
  confessions.sft_seed    - the deterministic hardcode constructor for the
                            CodeContests substrate (retrospective only)
"""

__version__ = "0.1.0"
