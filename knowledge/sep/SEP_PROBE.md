# Semantic Entropy Probe (SEP)

## Table of contents

- [Summary](#summary)
- [Where is the published probe?](#where-is-the-published-probe)
- [How do I train and use a Semantic Entropy Probe?](#how-do-i-train-and-use-a-semantic-entropy-probe)
  - [Which layer and token does SEP read, and are mid layers better?](#which-layer-and-token-does-sep-read-and-are-mid-layers-better)
  - [How does this SEP differ from the paper?](#how-does-this-sep-differ-from-the-paper)
  - [What did the first real SEP run measure?](#what-did-the-first-real-sep-run-measure)
  - [What changed for an existing SEP setup?](#what-changed-for-an-existing-sep-setup)

## Summary

A SEP is a logistic classifier that reads the model's hidden states once,
before it answers, and predicts whether Semantic Entropy would be high. On
`google/gemma-4-E2B-it` it reached AUROC 0.780 against SE's 0.790 on 200
held-out TriviaQA questions. This doc covers the published probe, training
your own, the layer study, the deviations from the paper and the measured
results.

## Where is the published probe?

| Artifact | Link |
|---|---|
| SEP probe for `google/gemma-4-E2B-it` (v2) | [`eladlaor/SEP-gemma-4-E2B-it`](https://huggingface.co/eladlaor/SEP-gemma-4-E2B-it) |
| Calibration dataset it was fitted on | [`eladlaor/SEP-gemma-4-E2B-it-calibration`](https://huggingface.co/datasets/eladlaor/SEP-gemma-4-E2B-it-calibration) |

A logistic probe over layers 19–23 of 35 at the token before generation; it
outputs p(high SE), the probability that the model is about to be uncertain
in meaning. The model card records the full provenance: base-model revision,
repo commit, data split, and the held-out metrics above. To use it, set in
`.env`:

```bash
SLM_PROVIDER=hf_transformers
SEP_PROBE_PATH=hf://eladlaor/SEP-gemma-4-E2B-it@v2
ENABLED_DETECTORS=["predictive_entropy","semantic_entropy_probe","semantic_entropy"]
```

Calibrate `SEP_THRESHOLD` on a dev set before relying on escalation; see
[How do I train and use a Semantic Entropy Probe?](#how-do-i-train-and-use-a-semantic-entropy-probe)

## How do I train and use a Semantic Entropy Probe?

A probe is trained per model, following
[Kossen et al. 2024](https://arxiv.org/abs/2406.15927) with the deviations
listed [below](#how-does-this-sep-differ-from-the-paper). For each
calibration question, the expensive step computes SE from 10 samples and
stores the model's hidden states at every layer; the cheap step splits SE
into high and low, fits a logistic classifier, and picks which layers it
reads. One probe is published so far, for `google/gemma-4-E2B-it`; its
measured results are [below](#what-did-the-first-real-sep-run-measure).

A probe is a **directory**, the same on disk and on the Hugging Face Hub:

| File | Holds |
|---|---|
| `probe.safetensors` | the weights and bias (safetensors cannot carry code) |
| `probe_config.json` | the backbone (model id, Hub commit, layer count, width), the layers and token position read, the prompt (answer instruction, chat-template hash), the label and classifier settings, the recommended threshold, the training provenance and the active deviations from the paper |
| `train_ids.json` | the calibration question ids, for the leakage guard |
| `training_log.jsonl` | one line per calibration question |
| `metrics.json` | the layer sweep, the selected window with its cross-validated AUROC, the last-layer baseline and the recommended threshold |

`SEP_PROBE_PATH` takes a probe directory or a Hub reference,
`hf://<owner>/<repo>[@<revision>]`; pin `@<revision>` for reproducible runs.
Unset, the evaluator looks in `data/probes/<model slug>/`; there is no
fallback between sources. Before the first sample, it refuses a probe whose
model id, revision, layer count, width, answer instruction or chat template
differs from the model under test, naming both values.

**1. Use a published probe.** For `google/gemma-4-E2B-it` there is
[`eladlaor/SEP-gemma-4-E2B-it`](https://huggingface.co/eladlaor/SEP-gemma-4-E2B-it) (Apache 2.0, the base model's license),
with its calibration data in [`eladlaor/SEP-gemma-4-E2B-it-calibration`](https://huggingface.co/datasets/eladlaor/SEP-gemma-4-E2B-it-calibration). Set
`SEP_PROBE_PATH=hf://eladlaor/SEP-gemma-4-E2B-it@v2` and enable SEP as
in step 2.4 below, with `SLM_PROVIDER=hf_transformers`: this probe reads
layers 19–23, so vLLM, which serves only last-layer probes, cannot serve it.
Calibrate `SEP_THRESHOLD` before relying on escalation
([why](#what-did-the-first-real-sep-run-measure)).

**2. Train your own.** Needs `SLM_PROVIDER=hf_transformers` and a GPU that
fits the model (collection runs 500 questions × 11 generations).

1. **Calibration questions come with the repo.** Without `--calibration-set`,
   collection uses the first 500 questions of the same fixed-seed shuffle,
   downloaded once to `data/questions/`. They never overlap the default
   benchmark questions. To use your own, pass any slice with answer aliases
   that does not overlap your benchmark.
2. **Collect** for the model in `VLLM_MODEL_ID` (GPU):
   ```bash
   uv run python -m eval.collect_sep_dataset
   ```
   It writes the dataset directory `data/sep_datasets/<model slug>/` (or
   `--output-dir`, which must be empty or absent): `rows.parquet` (the
   samples, their meaning clusters, discrete and likelihood-weighted SE, the
   greedy answer and its correctness), `hidden_states.safetensors` (every
   layer, at two token positions), `collection_config.json` and
   `training_log.jsonl`. If a question fails, the questions finished before it
   are still written, marked incomplete.
3. **Fit** on CPU, from the dataset alone:
   ```bash
   uv run python -m eval.train_sep_probe --dataset data/sep_datasets/<model slug>
   ```
   It writes the probe directory to `data/probes/<model slug>/` (or
   `--output-dir`). `--layers auto` (default) chooses a 5-layer window by
   cross-validation over all calibration rows and reports the nested
   cross-validation AUROC, which includes the cost of choosing;
   `--layers final` reads only the last layer, the only probe the vLLM
   embed runner can serve; `--layers <a>-<b>` fixes a range. If the fit
   does not converge, it stops and names the pre-registered fallback: refit
   with `--max-iter 1000`, then, only if that fails too, `--standardize`.
   Both are recorded in the probe.
4. **Enable it** in `.env` and benchmark on the disjoint slice:
   ```
   ENABLED_DETECTORS=["predictive_entropy","semantic_entropy_probe","semantic_entropy"]
   ```
   `run_benchmark` checks the benchmark questions against the probe's
   `train_ids.json` and refuses to start on any overlap, if the file is
   missing, or if a question has no `id`. Every row records the probe's
   reference and the SHA-256 of its weights and config.
5. **Publish** (optional): the release sequence, which merges the held-out
   benchmark into `metrics.json` and uploads the probe and its dataset, is in
   the [DevOps Guide](../usage_guides/DEVOPS_GUIDE.md#publishing-a-sep-probe-to-the-hub).

**3. Refit from a published dataset, no GPU.** The dataset repo holds every
input the fit needs, so the CPU step can be rerun anywhere: download it,
check out the commit the probe card names, and run step 2.3 on it. The
model card and the dataset card both print the exact commands. The questions
in the dataset come from TriviaQA, whose Hub license is listed as unknown;
the dataset card says what is Apache 2.0 and what is not.

A probe trained on one model is meaningless on another. To include SEP in a
model comparison, train one probe per model (rerun steps 2.2–2.3 with each
`VLLM_MODEL_ID`) and leave `SEP_PROBE_PATH` unset — `--sweep` refuses a
single explicit probe.

### Which layer and token does SEP read, and are mid layers better?

These are two separate choices. The **token position** is *which token's*
vector is read; the **layer** is *how deep* in the network it is read. "A
token in the middle layers" mixes them up.

- **Token position.** The served probe reads TBG ("token before
  generation"): the last token of the chat-formatted prompt, so it scores
  before the model answers. Collection also stores SLT ("second-last
  token", as the authors' code computes it): teacher-forcing the greedy
  answer of m tokens a[0..m-1], counted from 0, the state at answer token
  a[m-3] (the token whose output predicts a[m-2]). For answers of 1-2
  tokens this falls on the answer's first token or the last prompt token.
  SLT is the paper's main setting; it is swept and reported, but v1 serves
  only TBG probes.
- **Layer.** Layer k is the vector after k of the model's L layers (0 is the
  token embedding, L the last). The paper numbers the same vectors from 1,
  so our k is probably its k + 1; the model card prints both. The trainer
  sweeps every layer from 1 to L at both positions and picks a window of 5
  consecutive layers by cross-validation over all calibration rows; nested
  cross-validation (selection repeated inside each outer fold) gives the
  reported AUROC, which therefore includes the cost of choosing.

**On Gemma 4 E2B, middle windows were chosen, but the last layer was close
at TBG.** The sweep picked layers 19–23 (of 35) at TBG and 15–19 at SLT.
At TBG the last layer alone scored nearly as well (nested-CV AUROC 0.792
against 0.800); at SLT the middle clearly beat it (0.804 against 0.712).

**The misconception to head off: "research shows mid layers are best" (or
"late layers are best").** Neither transfers as a rule. In Kossen et al.,
mid layers win for probes that predict *correctness* and for *long-form*
answers; for short answers, the setting used here, their SEP AUROC rises
toward the late layers, and most of their chosen windows are the last five
layers. On Gemma 4 E2B, with our prompt, the best windows sat in the middle,
and how much that mattered depended on the token position. The lesson is
to measure per model, which is what the sweep does. Read the result from
the probe's `metrics.json`: `layer_sweep` (every layer, both positions),
`selection` (the chosen window and its nested-CV AUROC) and
`final_layer_auroc` (the last layer alone, the baseline for "just use the
last layer").

### How does this SEP differ from the paper?

Each probe lists the deviations active for it in
`probe_config.json` → `deviations_from_paper`.

| ID | Paper | Here | Why |
|---|---|---|---|
| D1 | Plain-text few-shot "Answer:" prompt, no chat template | Gemma chat template plus the brief-answer instruction, zero-shot | Our models are chat-tuned, and every detector reads the same input. TBG is therefore a different position; unverified relative to the paper. |
| D2 | Llama-2, Mistral, Phi-3 | Gemma 4 | Our backbones. The paper's layer choices do not transfer, so layers are swept. |
| D3 | γ fitted on all data before splitting | γ fitted per training fold; the final γ uses all rows | No label leakage into cross-validation estimates. |
| D4 | Layer window chosen on test-split AUROC | Chosen by inner cross-validation; the nested estimate is reported | No selection leakage. `--layers auto` only. |
| D5 | Window ranked by AUROC against model error | Ranked by AUROC against binarized SE; error AUROC still reported | Independent of the noisy correctness labeler; matches the probe's target. `--layers auto` only. |
| D6 | About 2000 questions per dataset, several datasets | 500 TriviaQA questions | GPU budget. The cross-validation spread is reported so the noise is visible. |
| D7 | Most-likely answer sampled at T = 0.1 (the text says greedy) | Greedy, T = 0 | Matches the paper's text and the repo's greedy answer. |
| D8 | SE samples at T = 1.0, top-p 0.9, top-k 50 | T = 1.0 with the checkpoint's own top-p and top-k, recorded in the probe | The project's sampler. SE values are not directly comparable with the paper's. |
| D9 | No escalation threshold | `SEP_THRESHOLD`, with a recommended value from Youden's J on out-of-fold rows | A product need; the paper reports AUROC only. |
| D10 | max_iter = 100 | 1000, only if 100 did not converge | Pre-registered fallback. |
| D11 | Best split over a 100-point grid ending at the largest SE | Exhaustive search over midpoints between distinct SE values | Exact, and no split can tie with a data value. |
| D12 | No feature scaling | A standard scaler folded into the weights, only if max_iter = 1000 did not converge either | Pre-registered fallback. |
| D13 | Layer 0 included | Layers 1..L | At TBG, layer 0 is the same vector for every prompt. |

### What did the first real SEP run measure?

> **Superseded by a larger run.** On 1000 held-out questions the probe scored
> AUROC 0.748 (0.716–0.778) against SE's 0.780 and PE's 0.769; see
> [Benchmarking](../evaluation/BENCHMARKING.md#what-did-the-1000-question-run-measure).
> The 200-question numbers below are kept as the record of the first run.

On `google/gemma-4-E2B-it`, one forward pass recovered most of SE's ability
to rank hallucinations: SEP scored AUROC 0.780 against SE's 0.790. The
misreading to avoid is "SEP matches SE": this is one model, one dataset and
200 questions, so the confidence intervals overlap widely and do not rank the
detectors. Collected and fitted on 2026-11-18 (revision `4adf1574…`,
`hf_transformers`, one A40); refit on 2026-11-19 at repo commit `38eded8` with
identical weights and benchmarked again, the run shown here. The probe is
published as `eladlaor/SEP-gemma-4-E2B-it@v2` (`v1` holds the same weights, fitted at an earlier commit).

**Held-out benchmark**: 200 TriviaQA questions disjoint from calibration, no
judge; 133 of the 200 greedy answers were wrong (median answer: 2 words).

| Detector | AUROC vs hallucination (95% bootstrap CI) |
|---|---|
| SE, likelihood-weighted | 0.790 (0.733–0.847) |
| SE, discrete | 0.791 (0.735–0.848) |
| SEP | 0.780 (0.707–0.847) |
| PE | 0.750 (0.679–0.817) |

**Calibration**: 500 TriviaQA questions; SE split at 0.850 nats into 187 high
and 313 low. The fit did not converge at the paper's 100 iterations; the
pre-registered fallback D10 (1000) converged in 157. Nested cross-validation:

| Window | AUROC vs binarized SE | AUROC vs model error |
|---|---|---|
| TBG, layers 19–23 of 35 (served) | 0.800 ± 0.026 | 0.773 ± 0.053 |
| TBG, layer 35 only | 0.792 ± 0.041 | |
| SLT, layers 15–19 | 0.804 ± 0.036 | 0.750 ± 0.014 |
| SLT, layer 35 only | 0.712 ± 0.047 | |

**Pre-registered criteria**: SE AUROC ≥ 0.75 was met (0.790). SE beating PE
by ≥ 0.05 with a CI excluding 0 was not (+0.040, CI −0.005 to +0.086). The
escalation criteria were not measured, since the run had no judge.

**The threshold needs calibrating.** The recommended threshold (Youden's J on
out-of-fold rows) is p = 0.00023: TPR 0.886, FPR 0.434, escalating 72.8% of
questions. Such a small p means the probabilities are overconfident (7680
features from 5 layers, 400 training rows per fold, no scaling): the ranking
is sound, the probability values are not. Set `SEP_THRESHOLD` with
`eval.calibrate_threshold` on a dev set; the default 0.5 is a placeholder.

### What changed for an existing SEP setup?

SEP was previously a ridge regression predicting SE in nats. If you used it:

| You had | Do now |
|---|---|
| `ESCALATION_DETECTOR=semantic_entropy_probe` with `SE_THRESHOLD=…` | Set `SEP_THRESHOLD` (start from the probe's `recommended_threshold`). `SE_THRESHOLD` no longer affects SEP. |
| A local `data/probes/<slug>.pt` | Retrain (`eval.collect_sep_dataset`, then `eval.train_sep_probe`); `.pt` probes are refused, not converted. |
| `SEP_PROBE_PATH=…/x.pt` | Point it at a probe directory or an `hf://` reference. |
| SEP on `SLM_PROVIDER=vllm` | Works only for a `--layers final` probe, and needs `VLLM_EMBED_BASE_URL`; otherwise use `hf_transformers`. Both are checked when the evaluator is built. |
| SEP on `SLM_PROVIDER=vllm` with a model not in `demo/model_registry.py` | Add a registry entry; the layer count is read from it. |
| Reading SEP in nats in the UI or CLI | It is now shown as a percentage, "P(high SE)". |
| A custom `SamplingProvider` | Also implement `model_revision`, `num_hidden_layers`, `hidden_size`, `chat_template_sha256` and `check_hidden_state_request(layers)`; `pooled_hidden_state` takes the layers. |
| A custom detector with `requires_hidden_state=True` | Implement `HiddenStateDetector.hidden_state_layers`; otherwise building the evaluator raises `TypeError`. |
| Results files from an earlier `eval.run_benchmark` | Re-run it: the scoring scripts refuse rows without the `sep_probe` field it now records. |
| A benchmark question without an `id`, run with SEP enabled | Give every question an `id`; a SEP run refuses it instead of skipping it. |
