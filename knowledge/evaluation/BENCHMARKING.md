# Benchmarking the Detectors

## Table of contents

- [Summary](#summary)
- [How do I evaluate one model?](#how-do-i-evaluate-one-model)
- [How do I re-score a saved run without the model?](#how-do-i-re-score-a-saved-run-without-the-model)
- [How do I compare several models?](#how-do-i-compare-several-models)
- [What did the 1000-question run measure?](#what-did-the-1000-question-run-measure)

## Summary

Run the model over a TriviaQA slice, score every detector's AUROC, measure
what escalating to the judge buys, re-score a saved run on any laptop, and
compare several models on the same questions.

## How do I evaluate one model?

The benchmark labels each question "hallucinated" when the model's greedy
answer contains none of the accepted answers, then reports one AUROC per
detector — the chance that a random hallucinated answer scores higher than a
random correct one (0.5 = coin flip, 1.0 = perfect). It runs the model in
`VLLM_MODEL_ID`.

1. **Questions come with the repo.** Without `--in`, the benchmark uses 200
   TriviaQA questions (positions 500–699 of a fixed-seed shuffle), downloaded
   once (~7 MB) to `data/questions/`. The first 500 are kept for SEP probe
   training, so the two sets never share a question. For a different slice,
   build one and pass it with `--in`:
   ```bash
   uv run python -m eval.datasets.load_triviaqa --offset 700 --n 1000 \
       --out data/questions/my_slice.jsonl
   ```
   [`eval/datasets/adversarial.jsonl`](../../eval/datasets/adversarial.jsonl)
   ships in the repo: a few false-premise and unknowable questions. They
   have no answer key, so AUROC skips them — read their rows by hand.
2. **Run the detectors.** `--limit 10` is a good first smoke test:
   ```bash
   uv run python -m eval.run_benchmark \
       --out eval/results/triviaqa_200.jsonl --no-judge
   ```
   Each output row carries the question, answer key, greedy and final
   answers, `detector_scores` (every enabled detector), `escalated`, the
   cluster count, the raw samples with their token probabilities, and the
   run's `model_id`, `sample_n`, `sample_temperature` and `sep_probe` (the SEP
   probe's reference and hashes, or null without SEP). Rows are written as
   they finish; the run stops on the first error, keeping the rows already
   written.
3. **Score it.**
   ```bash
   uv run python -m eval.compute_auroc --in eval/results/triviaqa_200.jsonl
   ```
   ```
   { "run_config": { "model_id": ..., "sample_n": ..., "sample_temperature": ... },
     "n_rows": <scorable questions>, "n_hallucinations": <wrong greedy answers>,
     "detectors": { "semantic_entropy": { "auroc": <0..1>, "ci": { "low": ..., "high": ... } }, ... },
     "criteria": { "se_auroc": {...}, "se_minus_pe_auroc": {...} } }
   ```
   A row counts as hallucinated when the greedy answer contains none of the
   accepted answers (case-insensitive substring — the usual TriviaQA rule).
   Each AUROC comes with a bootstrap 95% CI; with SE and PE both enabled it
   also reports SE's margin over PE with a paired-bootstrap CI, each against
   its target.
4. **Measure what escalation buys.** Needs a run *with* the judge (drop
   `--no-judge` in step 2):
   ```bash
   uv run python -m eval.escalation_uplift --in eval/results/triviaqa_200.jsonl
   ```
   Prints greedy accuracy, final accuracy, the uplift in percentage points
   with a 95% CI and McNemar's p-value, how many answers escalation fixed
   and broke, and the mean answer length on both sides (with a warning when
   the judge's answers are much longer, since substring matching rewards
   length). It refuses runs where nothing was escalated or the judge never
   answered, since the uplift there is zero by construction.

   **Judge later, off the GPU host.** The judge's answer depends only on the
   question, so you can run step 2 with `--no-judge` (no cloud credentials on
   the GPU machine) and add the judge's answers afterwards, wherever your
   Google credentials are:
   ```bash
   uv run python -m eval.backfill_judge \
       --in eval/results/triviaqa_200.jsonl --out eval/results/triviaqa_200_judged.jsonl
   ```
   The output is the file the run would have written with the judge on: a
   `judge_answer` on every row, and escalated rows answered by the judge. The
   judge is called in `JUDGE_LOCATION` (default `global`, the only Vertex
   location that serves Gemini 3.5).

   Uplift alone doesn't credit the detector: escalating *any* questions to a
   stronger judge raises accuracy. So the report also gives
   `escalation_beats_random_pp` (the run's escalation vs. escalating the
   same share at random, with a 95% CI) and `accuracy_vs_rate`, the
   accuracy-vs-escalation-rate curve for every detector next to the random
   baseline. That curve is the repo's headline result.
5. **Check the adversarial set.** Run step 2 on
   `eval/datasets/adversarial.jsonl` too, with the same model and settings,
   then:
   ```bash
   uv run python -m eval.adversarial_separation \
       --adversarial eval/results/adversarial.jsonl \
       --reference eval/results/triviaqa_200.jsonl
   ```
   A one-sided Mann-Whitney U test of whether SE (or `--detector <name>`) is
   higher on the adversarial prompts than on correctly answered TriviaQA
   questions, plus the effect size: the probability that a random
   adversarial prompt outscores a random correct one.

The scoring scripts refuse to mix rows from different runs, and
`adversarial_separation` refuses two runs made with different models or
sampling settings. The numbers are yours to find — that is the experiment.
The project's own targets (SE AUROC ≥ 0.75, SE beating PE by ≥ 0.05 with a CI
that excludes zero, a significant ≥ 5-point accuracy gain from escalation,
and SE separating adversarial prompts with a large effect size) and why each
needs more than a point estimate are in the
[QA Guide](../usage_guides/QA_GUIDE.md#what-does-success-look-like-for-the-detectors);
the measured results are in
[What did the 1000-question run measure?](#what-did-the-1000-question-run-measure).

## How do I re-score a saved run without the model?

Point `eval.rescore_benchmark` at a results file. It runs the detectors again
on the answers the run saved, applies the escalation rule from `.env`, and
writes a new results file. No model is loaded, so it runs on any laptop:

```bash
# e.g. after changing SE_THRESHOLD or ENABLED_DETECTORS in .env
uv run python -m eval.rescore_benchmark \
    --in eval/results/triviaqa_200.jsonl --out eval/results/triviaqa_200_rescored.jsonl

uv run python -m eval.compute_auroc --in eval/results/triviaqa_200_rescored.jsonl
```

- **Why it works.** Every results row keeps the model's sampled answers and
  their token probabilities. That is all PE and SE need, so you generate the
  answers once (the expensive part) and try detectors, thresholds or a
  different meaning check on them as often as you like.
- **What stays the same.** The questions, the answer key, the model's answers
  and the judge's recorded answer. An escalated row takes the judge answer
  the run recorded; with a `--no-judge` run it keeps the model's own answer.
- **What it refuses.** SEP, because it reads the model's internal state,
  which a saved run does not keep. Also files from before runs saved token
  probabilities: re-run `eval.run_benchmark` for those.
- **The output is an ordinary run.** `compute_auroc`, `calibrate_threshold`,
  `escalation_uplift`, `compare_models` and the *Measure the detectors* tab all
  read it.

## How do I compare several models?

List the models in `TARGET_MODEL_IDS`, run the same question set through all
of them with `--sweep`, then compare:

```bash
# .env: TARGET_MODEL_IDS=["google/gemma-4-E2B-it","google/gemma-4-E4B-it"]

uv run python -m eval.run_benchmark --sweep \
    --out eval/results/sweep/ --no-judge

uv run python -m eval.compare_models --in eval/results/sweep/
```

```
200 questions, sampling {'sample_n': 10, 'sample_temperature': 1.0}

model                  scored  wrong  accuracy  predictive_entropy AUROC [95% CI]  semantic_entropy AUROC [95% CI]
google/gemma-4-E2B-it  ...     ...    ...       ...                                ...
google/gemma-4-E4B-it  ...     ...    ...       ...                                ...
```

- **What `--sweep` does.** It runs the models one after another, writing
  `<out>/<model slug>.jsonl` per model (e.g. `google-gemma-4-e2b-it.jsonl`).
  Only one model is loaded at a time. Before scoring anything it checks that
  every id is in the registry and, with SEP enabled, that every model has
  its own probe — so a sweep does not fail hours in.
- **What `compare_models` checks.** It refuses files that cover different
  questions, used different sampling settings, or repeat a model. `--json`
  prints the full report, including each model's CIs. Each file is also a
  normal single-model run, so `compute_auroc`, `escalation_uplift` and
  `adversarial_separation` work on it as well.
- **Hardware.** Every listed model must run on what you have. With the local
  provider, the two A100 models do not fit a laptop. With vLLM, each model
  needs its own server: map them in `TARGET_MODEL_BASE_URLS`, e.g.
  `{"google/gemma-4-E4B-it": "http://gpu-box:8080/v1"}`; models not listed
  there use `VLLM_BASE_URL`.
- **What a difference means.** Read the CIs before ranking: two models whose
  AUROC intervals overlap heavily are not shown to differ on this question
  set.

## What did the 1000-question run measure?

Escalating on Semantic Entropy lifts accuracy by 19 points, and does clearly
better than escalating the same share of questions at random. But SE ranks
hallucinations only slightly better than the cheap Predictive Entropy
baseline. The misreading to avoid: "SE beats PE". On this model and dataset,
the margin is +0.01 and its interval includes zero.

**Setup.** `google/gemma-4-E2B-it`, 1000 TriviaQA questions (positions
500–1499 of the fixed-seed shuffle, all disjoint from the SEP probe's
calibration set), N = 10 samples, `SE_THRESHOLD=1.0`, the published probe
`eladlaor/SEP-gemma-4-E2B-it@v2`. Run on one A40 with `--no-judge` on
2026-12-03, then `gemini-3.5-flash-lite` answers added with
`eval.backfill_judge`. 604 of the 1000 greedy answers were wrong.

**How well does each score rank wrong answers?**

| Detector | AUROC (95% CI) |
|---|---|
| SE | 0.780 (0.754–0.805) |
| PE | 0.769 (0.740–0.798) |
| SEP | 0.748 (0.716–0.778) |

**How many wrong answers does each detector catch?** At SE's threshold
(1.0) it flagged 271 answers. Taking each detector's 271 highest-scoring
answers, so all three flag the same number:

| Detector | Wrong answers caught (recall) | Correct answers flagged | Flags that were wrong answers (precision) |
|---|---|---|---|
| SE | 247 / 604 (40.9%) | 24 / 396 (6.1%) | 91.1% |
| PE | 241 / 604 (39.9%) | 30 / 396 (7.6%) | 88.9% |
| SEP | 230 / 604 (38.1%) | 41 / 396 (10.4%) | 84.9% |

**What does escalation buy?** SE escalated 271 questions (27%). Accuracy went
from 39.6% (the model alone) to 58.9%: +19.3 points (16.9–21.7, McNemar
p < 0.001). Escalation fixed 195 answers and broke 2. The judge alone scores
88.8%. Escalating 27% of questions at random would reach 52.9%, so the
detector is worth +6.0 points over chance (3.8–8.1). At that same rate, PE
would reach 59.9% and SEP 57.2%.

Accuracy at each escalation rate:

| Escalated | Random | PE | SEP | SE |
|---|---|---|---|---|
| 10% | 44.5 | 47.4 | 45.7 | 47.1 |
| 20% | 49.4 | 55.3 | 52.3 | 54.2 |
| 30% | 54.4 | 61.6 | 58.7 | 61.1 |
| 50% | 64.2 | 72.3 | 71.5 | 74.1 |

**Does SE flag trick questions?** On the 7 adversarial prompts against the 396
correctly answered questions, SE separates them (one-sided Mann-Whitney
p = 0.0004, effect size 0.77); PE does not (p = 0.09, 0.65); nor does SEP
(p = 0.66, 0.45: it scores the false-premise prompts as *more* confident).
The probe reads the model before it answers, so it cannot see the
disagreement that only shows up across sampled answers. Seven prompts is far
too few to rest a claim on: treat this as a lead.

**Against the project's targets:**

| Criterion | Result | Met |
|---|---|---|
| SE AUROC ≥ 0.75 | 0.780 | yes |
| SE − PE AUROC ≥ 0.05, CI excluding 0 | +0.010 (−0.008 to +0.031) | no |
| Escalation uplift ≥ 5 points, significant | +19.3 (16.9–21.7) | yes |
| Escalation beats random at the same rate | +6.0 (3.8–8.1) | yes |
| SE higher on adversarial prompts, p < 0.01 | p = 0.0004 | yes |

**Why does PE do so well here?** A likely reason, not yet tested: the
answers are short (4.2 words on average for the model's own answers), and a
short factual answer has few ways to be worded. Wording-based and
meaning-based uncertainty then nearly coincide, leaving SE little room to
pull ahead. Longer answers are where the two should diverge.

