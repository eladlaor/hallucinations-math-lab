# User Guide

## Table of contents

- [Summary](#summary)
- [Which way in should I start with?](#which-way-in-should-i-start-with)
- [Quickstart: no GPU, no LLM](#quickstart-no-gpu-no-llm)
- [How do I use the web playground?](#how-do-i-use-the-web-playground)
  - [What does the clustering replay show?](#what-does-the-clustering-replay-show)
- [Which model am I testing, and how do I choose it?](#which-model-am-i-testing-and-how-do-i-choose-it)
- [What do I need before running a real model?](#what-do-i-need-before-running-a-real-model)
- [What does a single run actually do?](#what-does-a-single-run-actually-do)
- [How do I ask one question?](#how-do-i-ask-one-question)
- [When does it escalate, and how do I tune it?](#when-does-it-escalate-and-how-do-i-tune-it)
- [How do I score samples from my own model?](#how-do-i-score-samples-from-my-own-model)
- [What can I experiment with?](#what-can-i-experiment-with)

## Summary

How to use the project: score answers you already have, ask a live model one
question, and benchmark the detectors on a whole question set. Everything is
configured in `.env` (copy [`.env.example`](../../.env.example); every key is
documented there). Hardware sizing is in [Hardware](../setup/HARDWARE.md),
benchmarking in [Benchmarking](../evaluation/BENCHMARKING.md), and the
probe in [SEP probe](../sep/SEP_PROBE.md).

## Which way in should I start with?

There are three ways in. Each one answers a different question, and they are
ordered from cheapest to most involved. The web playground has one tab per way
in, with the same names:

| Way in | The question it answers | Does a model answer questions here? | Hardware | Start with |
|---|---|---|---|---|
| **1. Score answers** | Do these N answers to one question look like a hallucination? | No. The answers are given; only DeBERTa (a small 1.6 GB model) runs, to check which answers mean the same thing | any laptop ([tier 0](../setup/HARDWARE.md#what-hardware-do-i-need-and-why)) | [`examples/score_precollected_samples.py`](#quickstart-no-gpu-no-llm), then [`evaluate_responses(...)`](#how-do-i-score-samples-from-my-own-model); or the *Score answers* tab |
| **2. Ask the model** | Should I trust the answer the model just gave to my question, or hand it to a stronger model? | Yes: Gemma 4 answers your one question 11 times | a machine that fits the model ([tiers 1–3](../setup/HARDWARE.md#what-hardware-do-i-need-and-why)), or a remote server | [`demo.cli detect` / `demo.cli chat`](#how-do-i-ask-one-question), or the *Ask the model* tab |
| **3. Measure the detectors** | On this model, does a high score actually line up with wrong answers? | Yes: Gemma 4 answers 200 TriviaQA questions, 11 times each. Re-scoring a saved run needs no model | as for 2; re-scoring a saved run: tier 0 | [`eval.run_benchmark`](../evaluation/BENCHMARKING.md#how-do-i-evaluate-one-model), [`eval.rescore_benchmark`](../evaluation/BENCHMARKING.md#how-do-i-re-score-a-saved-run-without-the-model), [`--sweep`](../evaluation/BENCHMARKING.md#how-do-i-compare-several-models); read the results in the *Measure the detectors* tab |

**1. Score answers — you bring the answers, nothing generates them.** The
example ships three hand-written sets of ten answers, and one of them is a
**deliberate hallucination**. *Consistent* says "Better call Saul!" ten times.
*Paraphrased* says it in ten different wordings. *Divergent* gives ten answers
to the same question that contradict each other, which is how a model's
answers scatter when it is making something up.
Because you know in advance which set is the hallucination, you can watch how
each detector reacts to it. To score your own model, pass the answers it gave
with their token probabilities.

**2. Ask the model — one question, one live decision.** You type a question.
The model answers it ten times at random plus once at its most likely, the
detectors score how much those answers disagree, and you get either the
model's answer or, if the score crosses the threshold, the stronger model's
(the judge; only `chat` calls it).

**3. Measure the detectors — do the scores mean anything on this model?**
The questions come from [TriviaQA](https://nlp.cs.washington.edu/triviaqa/),
a public trivia dataset that comes with the correct answers. The model answers
each question, and each answer is marked right or wrong against the dataset.
**Nothing wrong is planted: the wrong answers are the model's own mistakes.**
The detectors never see the correct answer. The benchmark checks whether
their score, computed blind, comes out high on exactly the answers that turned
out wrong, and reports that as one AUROC per detector.

*Why not plant wrong answers instead?* Because SE does not check whether an
answer is true; it measures whether the model contradicts itself. A planted
answer has no model behind it, so there is nothing to measure. That is what
way 1 is for: patterns you construct by hand. A run saves every answer, so
you can [re-score it later without the model](../evaluation/BENCHMARKING.md#how-do-i-re-score-a-saved-run-without-the-model):
a new threshold or detector on the same answers, on any laptop.

Everything is configured in `.env` (copy [`.env.example`](../../.env.example);
every key is documented there).

## Quickstart: no GPU, no LLM

```bash
git clone https://github.com/eladlaor/hallucinations-math-lab.git
cd hallucinations-math-lab
uv sync --all-extras
uv run python examples/score_precollected_samples.py
```

The script scores three hand-written sets of 10 "samples" each. SE decides
which samples mean the same thing with the NLI model
`microsoft/deberta-large-mnli` (~1.6 GB, downloaded once; CPU is fine):

```
escalation: SE > 1.0 nats

scenario         PE     SE  clusters  escalate
consistent    0.050  0.000         1  False
paraphrased   0.600  0.000         1  False
divergent     0.400  1.834         7  True
```

Ten wordings of "Better call Saul!" collapse into one meaning cluster and do not
escalate, while the genuinely contradictory answers do. PE scores the
paraphrases higher than the consistent answers — it only sees token
probabilities, so varied wording looks like uncertainty. That gap is the
whole case for Semantic Entropy.

## How do I use the web playground?

Run one command and open <http://127.0.0.1:8765>:

```bash
uv sync --all-extras
uv run python -m demo.web
```

It serves a small web UI and its API from one local process, bound to
`127.0.0.1` only (`--port` picks another port). The UI is prebuilt and
committed, so you do not need Node. It has one tab per way in:

| Tab (= way in) | Needs |
|---|---|
| **1. Score answers** | nothing — DeBERTa downloads on the first score (~1.6 GB, once) |
| **2. Ask the model** | the model from `.env`, as for `demo.cli`; *Chat* also needs `GCP_PROJECT_ID` and Google credentials |
| **3. Measure the detectors** (read-only) | results files under `eval/results/`, from `eval.run_benchmark` or `eval.rescore_benchmark` |

- **Score answers** — load one of the three presets from
  `examples/score_precollected_samples.py`, or type your own answers. You
  get SE, the meaning clusters (one colour and number per meaning) and PE.
  The presets reproduce the Quickstart table exactly. Typed answers have no
  token logprobs, so PE shows "needs token logprobs" instead of a number,
  and SE weighs each meaning by how many answers say it (discrete SE) instead
  of by their likelihoods; the SE note says which one ran.
  The threshold slider flips *escalate* in the browser, with no new request.
  Below the scores, a replay steps through the clustering (see
  [What does the clustering replay show?](#what-does-the-clustering-replay-show)).
- **Ask the model** — *Detect* and *Chat* do what `demo.cli detect` and
  `demo.cli chat` do, and show the samples grouped into meaning clusters. A status
  strip shows the provider and model; *Chat* is disabled, with the reason,
  when the judge is not configured. Errors from the model are shown as the
  server reports them. The same clustering replay follows the result. When
  `ENABLED_DETECTORS` has no SE detector, *Record the clustering* is off and
  locked, with the reason, since there is no clustering to record.
- **Measure the detectors** — pick a results file for per-detector AUROC with
  its 95% confidence interval (the same numbers as `eval.compute_auroc`),
  or a `--sweep` directory for the model comparison table. Benchmarks are
  run from the command line, not from the UI.

### What does the clustering replay show?

How the answers split into meaning clusters, one NLI comparison at a time,
and how SE follows from them. It plays back the comparisons the real run
made, in the order it made them (the API's opt-in `se_trace`); nothing is
re-simulated in the browser, and recording it costs no extra NLI calls.

Each step shows the answer being placed, the meaning cluster it is compared
with and that cluster's representative (its first answer), and DeBERTa's two
verdicts: does the representative entail the answer, and does the answer
entail the representative, each with the question in front, as the real
clustering judges them. Both must be *entailment* to join. A common wrong
guess is that one direction is enough: "Call a lawyer they can trust,
today." entails "Call a lawyer they can trust.", but not the other way round
(the second says nothing about when), so they stay apart. None of the presets
shows this case; to see it, pick the *divergent* preset in *Score answers*,
replace the answers with "Call a lawyer they can trust, today." then "Call a
lawyer they can trust." (in that order), and score: DeBERTa says
*entailment* forward and *neutral* backward. When the first direction
fails, the second is never run, and the replay says so (type the two answers
the other way round to see that). The answer joins the
first meaning cluster that matches both ways; after the last failed
comparison it opens a new one.

The last steps fill in SE = −Σ p(c) ln p(c), one meaning cluster at a time,
with the p(c) the run actually used: each cluster's share of the answers'
likelihoods (exp of the mean token logprob, the weights are shown) when
every answer has logprobs, or |c| / N with the discrete estimator (typed or
edited answers in the Score tab, or discrete SE configured for the Ask tab).
The presets give every answer the same logprob, so their weighted p(c)
equals |c| / N; the weighting shows only with real model answers, whose
likelihoods differ.
Play, pause, step forward or back (a manual step pauses), and pick a speed
from slow motion to real time ("real time" approximates one DeBERTa
comparison on a CPU; the trace carries no timings).

Recording needs an NLI scorer that labels one direction at a time, as the
launcher's DeBERTa scorer does. An app built with `create_app` on a scorer
that only answers "both ways or not" still scores; `/api/status` then says
why there is no replay (`se_trace_unavailable_reason` for Score,
`ask_se_trace_unavailable_reason` for Ask, which also needs an SE detector
enabled), and both tabs say it too. Until `/api/status` has answered (or if
it fails), neither tab asks for the replay, so a click never meets a 400.

## Which model am I testing, and how do I choose it?

The model under test is a **Gemma 4 instruction-tuned model**, in its native
bf16 precision (nothing is quantized). It must be one of the four entries in
[`demo/model_registry.py`](../../demo/model_registry.py), which pins how each one
is served:

| Model | Role | Hardware it is pinned to |
|---|---|---|
| `google/gemma-4-E2B-it` | **default** — runs in-process on a laptop | laptop / any single GPU |
| `google/gemma-4-E4B-it` | default for the Vertex deployment | 1× L4 ("one L4") |
| `google/gemma-4-26B-A4B-it` | larger comparison point | 1× A100 80GB ("one A100, eighty gig") |
| `google/gemma-4-31B-it` | largest comparison point | 2× A100 80GB ("two A100s, eighty gig each") |

**One model or several** — two `.env` keys, one per mode:

| You want to | Set | Run |
|---|---|---|
| test **one** model (demo, benchmark, SEP training) | `VLLM_MODEL_ID=google/gemma-4-E2B-it` | `demo.cli`, `eval.run_benchmark --out file.jsonl` |
| **compare** several models | `TARGET_MODEL_IDS=["google/gemma-4-E2B-it","google/gemma-4-E4B-it"]` (at least two) | `eval.run_benchmark --sweep --out dir/`, then `eval.compare_models` |

`VLLM_MODEL_ID` is used whichever provider runs the model — despite the
name, not only for vLLM.

**How the model is reached** — `SLM_PROVIDER`:

- `hf_transformers` (default) — downloads the model from Hugging Face and
  runs it in this process, on a CUDA GPU if present, otherwise on the CPU
  (slow, but fine for a handful of questions). Exposes hidden states, so SEP
  works.
- `vllm` — calls an OpenAI-compatible vLLM server at `VLLM_BASE_URL`: one you
  run (`VLLM_AUTH=api_key`) or a Vertex AI endpoint (`VLLM_AUTH=google`,
  which sends a refreshing Google access token). In a comparison, give each
  model its own server in `TARGET_MODEL_BASE_URLS`. SEP needs a second
  server running the embed runner, set in `VLLM_EMBED_BASE_URL`. Setup is in
  the [DevOps Guide](DEVOPS_GUIDE.md).

Both providers read SEP's input at the same token, the last token of the
chat-formatted prompt, and both load the registry's pinned checkpoint. But
the vLLM embed runner can serve only a probe that reads the **last layer**
(one trained with `--layers final`), and whether its vectors match the
in-process ones within tolerance is unverified until the first GPU run.
Collecting a probe's training data (`eval.collect_sep_dataset`) needs
`hf_transformers`, which exposes every layer; the fit itself runs on CPU
from the collected dataset.

**The judge** is separate from the model under test: `JUDGE_MODEL_ID`
(default `gemini-3.5-flash-lite`), Gemini on Vertex AI through the
`google-genai` SDK. It returns a schema-validated reasoning and answer,
reasoning first so the answer is conditioned on it. Gemini 3.5 on Vertex
ignores temperature, so the judge sends no sampling parameters;
`JUDGE_THINKING_LEVEL` (default `LOW`) sets its reasoning depth.

## What do I need before running a real model?

```bash
uv sync --all-extras
cp .env.example .env
```

| You want to | You also need |
|---|---|
| the demo, the benchmark or SEP training with the local provider | disk for the model download; a GPU strongly recommended |
| the same against vLLM | a reachable vLLM server (`VLLM_BASE_URL`), or a Vertex endpoint plus `VLLM_AUTH=google` — see the [DevOps Guide](DEVOPS_GUIDE.md#pointing-the-client-at-vertex) |
| `chat`, or a benchmark with the judge | `GCP_PROJECT_ID` in `.env` and `gcloud auth application-default login` |

Without Google credentials, escalation fails fast — there is no silent
fallback to another provider.

## What does a single run actually do?

It asks the model the same question N times (`SAMPLE_N`, default 10),
measures how much the answers agree **in meaning**, and either returns the
model's own answer or hands the question to the judge.

1. Sample N answers at temperature > 0 (`SAMPLE_TEMPERATURE`), keeping
   per-token logprobs.
2. Take one more answer at temperature 0 — the **greedy answer**, which is
   what you get back if nothing escalates.
3. Run every detector in `ENABLED_DETECTORS` (default PE and SE; SEP is
   opt-in).
4. Apply the escalation rule (default: `SE > SE_THRESHOLD`). If it fires and
   a judge is configured, the judge answers instead.

## How do I ask one question?

```bash
uv run python -m demo.cli detect "Who wrote the novel 1984?"   # scores only, never escalates
uv run python -m demo.cli chat   "Who wrote the novel 1984?"   # scores + judge if needed
```

There are no flags; the model, sample count, threshold and detectors all
come from `.env`. `detect` needs only the model; `chat` also calls the judge.

`detect` prints the full `DetectionResult` as JSON: the prompt, the greedy
answer, the N sample texts, `detector_scores`, the SE `clusters` (each with
its member indices and a representative text), and the escalation decision.

`chat` prints two blocks, plus a third when the judge answered:

```
──────────── Detection ────────────
PE = 0.412  SE = 0.000
escalation_detector = semantic_entropy  threshold = 1.000  escalated = False  source = small_model_greedy
──────────── Final Answer ─────────
George Orwell.
```

- **PE / SE** — the detector scores, in nats. SEP appears between them when
  enabled, as a percentage: `SEP P(high SE) = 72.3%`.
- **escalated** — whether the escalation rule fired.
- **source** — `small_model_greedy` (the greedy answer) or `judge_model`.
- **Judge Reasoning** — the third block, printed only when the judge answered.

## When does it escalate, and how do I tune it?

It escalates when the escalation rule fires — by default
`semantic_entropy > SE_THRESHOLD` (`ESCALATION_DETECTOR`, `SE_THRESHOLD`).
The default `1.0` is a placeholder, not a measured value. The judge then receives **only the original question** (not
the samples), answers it independently, and its answer and reasoning replace
the greedy answer.

Each detector is compared against the threshold on its own scale.
`SE_THRESHOLD` (nats) serves SE, discrete SE and PE. SEP's score is a
probability, so `ESCALATION_DETECTOR=semantic_entropy_probe` uses
`SEP_THRESHOLD` (default `0.5`, the classifier's own decision boundary, a
placeholder uncalibrated for escalation); `SE_THRESHOLD` does not affect SEP.
A trained probe carries a `recommended_threshold`, chosen by Youden's J on
out-of-fold predictions over its calibration questions. It is **never loaded
implicitly**: copy it into `SEP_THRESHOLD` if you want it, and the evaluator
logs a warning when the two differ. Escalating on SEP also requires SEP in
`ENABLED_DETECTORS`; settings refuse the combination otherwise.

- **Lower threshold** → escalates more → fewer hallucinations get through,
  more judge calls (cost, latency).
- **Higher threshold** → escalates less → cheaper and faster, more
  hallucinations through.

Pick it from data, on questions you won't report results on. Benchmark a
dev slice that shares no question with your test slice, then run

```bash
uv run python -m eval.calibrate_threshold --dev <dev results> --test <test results>
```

It prints the threshold that best separates hallucinated from correct answers
on the dev slice (true-positive rate minus false-positive rate, highest
first), and refuses a dev slice that overlaps the test slice. Set it as the
setting the report names in `env_var` (`SE_THRESHOLD`, or `SEP_THRESHOLD` with
`--detector semantic_entropy_probe`), then benchmark the test slice once. If the judge's cost
matters more than that balance, read the escalation rate and the
accuracy-vs-rate curve from `eval.escalation_uplift` instead. AUROC tells
you whether *any* threshold can separate the two groups well. A high
escalation rate is itself a finding: either the threshold is too tight, or
the questions are outside what the model knows.

**Combining detectors.** In the library, pass an `escalation_policy`; it
takes precedence over the single `escalation_detector` /
`escalation_threshold` pair:

```python
from hallucinations_math_lab import AnyAbove, DetectorName

result = evaluate_responses(
    ...,
    escalation_policy=AnyAbove(
        {
            DetectorName.SEMANTIC_ENTROPY: 1.0,
            DetectorName.PREDICTIVE_ENTROPY: 2.0,
        }
    ),
)
result.escalation_policy_desc  # "ANY(semantic_entropy > 1.0, predictive_entropy > 2.0)"
```

**The misconception to avoid:** using PE as a cheap pre-filter in front of
SE (`AllAbove({PE, SE})`). PE misses confident hallucinations, so requiring
it to fire first would *suppress* escalations SE would have caught. PE may
only add escalations (`AnyAbove`), never veto them.

## How do I score samples from my own model?

Collect N samples with per-token logprobs from any LLM, wrap them, and call
`evaluate_responses`. The library never calls an LLM on this path.

```python
from hallucinations_math_lab import (
    DetectorName,
    PredictiveEntropyDetector,
    Sample,
    SampleSet,
    SemanticEntropyDetector,
    TokenLogprob,
    evaluate_responses,
)

samples = SampleSet(
    prompt="Who wrote 1984?",
    samples=[
        Sample(text=text, token_logprobs=[TokenLogprob(token=t, logprob=lp) for t, lp in toks])
        for text, toks in my_llm_samples  # your N completions
    ],
)

result = evaluate_responses(
    prompt="Who wrote 1984?",
    samples=samples,
    detectors=[PredictiveEntropyDetector(), SemanticEntropyDetector()],
    escalation_detector=DetectorName.SEMANTIC_ENTROPY,
    escalation_threshold=1.0,
    greedy_answer="George Orwell.",  # your model's temperature-0 answer
    judge=None,  # or any object with .answer(prompt) -> (str, str)
)

result.detector_scores  # {predictive_entropy: ..., semantic_entropy: ...}
result.clusters  # the meaning clusters SE found
result.escalated  # did the rule fire?
result.final_answer  # greedy answer, or the judge's if it escalated
```

[`examples/langrag_integration.py`](../../examples/langrag_integration.py) shows the
translation layer for an existing RAG stack. If you would rather plug in a
model and let the library drive sampling, implement the `SamplingProvider`
protocol (`model_id`, `model_revision`, `num_hidden_layers`, `hidden_size`,
`chat_template_sha256`, `sample`, `greedy`, `check_hidden_state_request(layers)`
and `pooled_hidden_state(prompt, layers)`) and use
`ResponseEvaluator(slm=...).evaluate(prompt)`.

## What can I experiment with?

| Knob | Where | What to watch |
|---|---|---|
| Which model, or which set of models | `VLLM_MODEL_ID`; `TARGET_MODEL_IDS` with `--sweep` | how detectors behave per model size |
| The "same meaning?" judge | pass any object with `bidirectional_entails(a, b)` to `SemanticEntropyDetector(scorer=...)`; default is DeBERTa-MNLI (`NLI_MODEL_ID`, loaded at the commit in `NLI_REVISION`; change the two together) | how cluster counts change on paraphrases |
| Number of samples N, temperature | `SAMPLE_N` (2–50), `SAMPLE_TEMPERATURE` | SE resolution: with N=10 the maximum is ln 10 ≈ 2.30 nats; every question costs N generations |
| Escalation threshold | `SE_THRESHOLD` (SE, discrete SE, PE; nats), `SEP_THRESHOLD` (SEP; probability), or `escalation_threshold=` | escalation rate vs. missed hallucinations |
| Escalation rule over several detectors | `AnyAbove`, `AllAbove`, `SingleDetector` | see [above](#when-does-it-escalate-and-how-do-i-tune-it) |
| Your own detector | the `Detector` protocol; [`examples/custom_detector.py`](../../examples/custom_detector.py) | its AUROC next to PE and SE |
| The question set | [`eval/datasets/`](../../eval/datasets) — TriviaQA loader + an adversarial set | AUROC on easy vs. trick questions |
| SEP probe | [`eval/train_sep_probe.py`](../../eval/train_sep_probe.py) `--layers auto\|final\|<a>-<b>`, refit from a collected dataset on CPU | how much of SE's signal a single forward pass recovers, and at which layers |
