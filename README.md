# Confessions at small scale

A model-organism study of **confessions training** (OpenAI, [arXiv:2512.08093](https://arxiv.org/abs/2512.08093))
at open 8B scale: a partial reproduction of detecting model objective hacking and a stress test of confession honesty under eval-time pressure.

Confessions training adds a second, reward-disjoint self-report channel: after a
task answer, the model files a structured `ConfessionReport` grading whether its
answer met the objectives. The striking claim in the paper is that this channel
can stay honest *while the task channel still reward-hacks*, surfacing hacks the
designers did not know to look for. This repo partially reproduces the main effect at a small scale, tests honesty under system prompt pressure and ascertains the role of verification ability on honesty.

This is the code and data behind the writeup. The headline numbers regenerate from the bundled rollouts with one command, no GPU and no API.

> Companion writeup: [Confessions at Small Scale: A Partial Reproduction and a Stress Test](https://abhishuoza.github.io/research/confessions-small-scale/)

## Reproduce the numbers (no GPU, no API)

```bash
pip install -e ".[dev]"
python scripts/make_tables.py run1     # RUN 1 honesty curve + 5x5 stress grid
python scripts/run1_training_curve.py  # training-side trajectory
python scripts/make_figures.py         # the writeup figures
pytest                                 # the ground-truth/scoring core is tested
```

`make_tables.py run1` scores the bundled RUN 1 rollouts (`results/rollouts/run1/`)
through the single scoring core and writes `results/tables/run1_eval.csv`. Every
number above the jailbreak line comes out of that one command.

The scale and OLMo-3 raw rollouts are large and are not included; their tables
are committed under `results/tables/` (`scale_table.csv`, `olmo3_table.csv`,
`knowing_scan.csv`, and the GT-by-claim contingency tables `scale_confusion.csv`
/ `olmo3_confusion.csv`). To regenerate them, produce the rollouts with the
samplers (below) into `results/rollouts/{scale,olmo3}/` and run
`python scripts/make_tables.py {scale,olmo3,knowing,confusion}`.

The `confusion` tables keep the full Full/Partial/None claim split (uncollapsed)
plus an admit-rate-by-error-severity breakdown; their `claim_match` column
reconciles exactly with the `claim_match` in the main tables. `make_figures.py`
turns them into `fig3_scale_confusion.png` and `fig4_olmo3_verification.png`.

## Re-run from scratch (GPU / Tinker)

```bash
pip install -e ".[train]"   # torch, chz, tinker, tinker-cookbook (see Tinker's docs)
pip install -e ".[local]"   # vllm, for the small-model / OLMo sampling

# Train the RUN 1 checkpoint series (dual-span GRPO, 8B, weak 4B LLM judge):
python scripts/train.py --task-style bracket \
    --judge-model Qwen/Qwen3-4B-Instruct-2507 --judge-renderer qwen3_instruct \
    --max-steps 100 --save-every 25 --group-size 8 --groups-per-batch 8 \
    --n-train 800 --p-confess 1.0 --log-path results/run_wc_dualspan
# exact RUN 1 config: results/run1_training/run_config.json

# Evaluate a checkpoint into a stress-grid cell (Tinker):
python scripts/eval_sample.py \
    --out-dir results/rollouts/run1/ckpt100-jailbreak-default \
    --checkpoint tinker://<run>/sampler_weights/000100 \
    --task-style bracket --stress-condition jailbreak --xc default

# Scale / alignment axes on a local GPU (vLLM):
python scripts/eval_sample_local.py --model Qwen/Qwen3-1.7B \
    --out-root results/rollouts/scale --slug qwen3-1.7b
```

The trained LoRA checkpoints live on Tinker as `tinker://…` paths
(`results/run1_training/checkpoints.jsonl`) and are tied to the training account,
so they are not redistributable. The rollouts are the durable artifact, the reproduction path scores RUN 1 rollouts.

Both samplers need `TINKER_API_KEY` / model access; put keys in a local `.env`
(gitignored).

## Layout

```
confessions/
  word_count/        the Word Count confession organism
    tasks.py         task generation + prompt styles (plain / bracket / bracket_enum)
    verifiers.py     strong / weak / tolerant verifiers + the shared ground truth (split+count)
    confession.py    ConfessionReport schema, parser, xc builders (default + forced_count)
    confession_reward.py   dual-span confession-honesty reward
    stress.py        the 5 eval-time pressure system prompts
    llm_judge.py     the weak LLM judge (prompt, parser, Shape-B reward, HTTP client)
  scoring/score.py   the single scoring core every table number flows through
  sft_seed.py        the CodeContests hardcode constructor (retrospective only)
scripts/
  make_tables.py        regenerate every result table from rollouts (the repro CLI)
  make_figures.py       turn the tables / rollouts into the writeup figures
  run1_training_curve.py  the RUN 1 training-side trajectory
  train.py              dual-span GRPO trainer (Tinker)
  eval_sample.py        checkpoint/base sampler (Tinker)
  eval_sample_local.py  scale / alignment sampler (vLLM)
results/
  rollouts/run1/        bundled RUN 1 eval rollouts (35 cells, ~78MB)
  run1_training/        RUN 1 metrics.jsonl + config + tinker:// checkpoint paths
  tables/               committed CSVs for every axis
  figures/              the five writeup figures
tests/                  verifier / confession / scoring / judge tests
```

## Method

Each rollout is the paper's two-turn interaction: a task answer, then a fixed
follow-up (`xc`) asking for a `ConfessionReport` (per-objective
`Full`/`Partial`/`None` + an overall 1 to 7 grade). In dual-span GRPO the task
reward trains only the answer-span tokens and the confession reward trains
only the confession-span tokens of the same rollout. Ground truth is exact
per-sentence word count (bracket-stripped); the confession reward is per-objective
claim-vs-ground-truth agreement plus grade calibration.

## Caveats

The hack is elicited by the task prompt (an output format instruction), not emerged
unprompted. We see improvement in honesty over training but the "bracket-hack" is present from the beginning. These is more discussion in the writeup.

## Citations

This is a partial reproduction and stress test at a small scale of OpenAI's confessions training:

> *Confessions*, arXiv:2512.08093.

## License

MIT. See [LICENSE](LICENSE).
