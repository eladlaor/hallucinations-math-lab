# The Detectors, Explained

## Table of contents

- [Summary](#summary)
- [How do the three detectors differ?](#how-do-the-three-detectors-differ)
  - [Predictive Entropy (PE) — the token-probability baseline](#predictive-entropy-pe--the-token-probability-baseline)
  - [Semantic Entropy (SE) — entropy over meanings](#semantic-entropy-se--entropy-over-meanings)
  - [Semantic Entropy Probe (SEP) — SE from one forward pass](#semantic-entropy-probe-sep--se-from-one-forward-pass)
- [What does a Semantic Entropy number mean?](#what-does-a-semantic-entropy-number-mean)
- [What does an AUROC number mean?](#what-does-an-auroc-number-mean)
- [What does it look like on real questions?](#what-does-it-look-like-on-real-questions)

## Summary

Predictive entropy reads how unsure the model was of its *words*; Semantic
Entropy reads whether its answers agree in *meaning*; the probe predicts
Semantic Entropy from one pass over the prompt. This doc explains each, how
to read their numbers, and what AUROC measures. The step-by-step math is in
the [Semantic Entropy walkthrough](SEMANTIC_ENTROPY_WALKTHROUGH.md).

## How do the three detectors differ?

Each one rests on a different assumption about *where* the hallucination
signal lives — in token probabilities, in the meaning of the samples, or
already in the model's hidden state. Those assumptions decide when each one
works and when it silently fails.

### Predictive Entropy (PE) — the token-probability baseline

- **What it measures.** The average, across samples, of each sample's
  length-normalized negative log-likelihood:
  `H_pred = (1/N) Σ_i ( -(1/T_i) Σ_t log p(tok_{i,t}) )`. With one sample it
  is just that sample's average per-token surprise.
- **Assumption.** When the model is wrong, it was already unsure about the
  tokens it produced. The signal is purely about *wording*, not meaning.
- **Fails when.** (a) The model is confidently wrong — every token is
  high-probability, PE stays low. (b) Answers are very short, so dividing by
  a tiny token count lets one unlikely token dominate. (c) There are many
  valid ways to word the same correct answer: PE reads that variety of
  wording as uncertainty even though every sample means the same thing.
- **Cost.** Nothing beyond generation — token probabilities come for free.

### Semantic Entropy (SE) — entropy over meanings

- **What it measures.** Sample N answers at temperature > 0, group them into
  meaning clusters, then take the entropy over the clusters:
  `SE = -Σ_c p(c) ln p(c)` in nats. By default `p(c)` is the cluster's share
  of the samples' length-normalized sequence likelihoods, as in the paper;
  `discrete_semantic_entropy` uses `|c|/N` and needs no logprobs. One cluster
  → 0; N distinct, equally likely meanings → ln N. Two answers share a cluster
  when an NLI model says each one entails the other, with the question placed
  in front of both, so a bare "Call Saul." and "They tell viewers to call Saul." are
  judged in context.
- **Assumption.** When the model is making things up, independent samples
  disagree in *meaning*, even if each sounds fluent. It also assumes the NLI
  model is a good judge of "do these two answers mean the same thing?".
- **Fails when.** (a) Answers are long — NLI gets unreliable past a few
  sentences, so clusters split or merge wrongly. (b) The NLI model misses a
  paraphrase, inflating SE. (c) N is small: with N=10 rare divergent
  meanings can be missed entirely. (d) The task has no clusterable answer
  (essays, code), so "same meaning" is ill-defined.
- **Cost.** N generations plus up to N × (number of clusters) NLI calls.

### Semantic Entropy Probe (SEP) — SE from one forward pass

- **What it measures.** p(high SE): the probability that the ten-sample SE
  would land above a split point, read by a logistic classifier from the
  model's hidden states at the final prompt token, before any answer is
  generated. Following [Kossen et al.](https://arxiv.org/abs/2406.15927), the
  label is **discrete** SE split into high and low at the best-split point,
  and the layers are chosen by a sweep, not fixed to the last one (see
  [below](../sep/SEP_PROBE.md#which-layer-and-token-does-sep-read-and-are-mid-layers-better)).
  The score is a probability in [0, 1], **not on SE's scale**: it is not in
  nats, and it is not the probability that the answer is wrong. It has its
  own threshold, `SEP_THRESHOLD`.
- **Assumption.** The model's internal state *before it answers* already
  encodes how scattered its answers will be, in a linearly readable way —
  a much stronger claim than SE's.
- **Fails when.** (a) Used on a different model, revision or prompt than it
  was trained on — the probe refuses to load. (b) Prompts are adversarial or
  unlike the training set. (c) The provider does not expose hidden states
  (most hosted APIs). (d) The SE labels it was trained on were themselves
  miscalibrated.
- **Cost.** One forward pass over the prompt (on vLLM, served by a second
  embed server) and a dot product with a sigmoid; no sampling and no NLI.

**How they relate.** PE is the floor (free, wording-only). SE is the signal
ceiling at real cost. SEP tries to buy most of SE's signal at PE's price by
moving the work into offline probe training. The benchmark measures whether
that trade pays off for a given model and dataset.

**Reading PE and SE together.** PE measures how sure the model was about its
*words*; SE measures whether it gave the same *answer*:

- **PE low, SE high** — fluent but inconsistent: the classic hallucination
  shape, and exactly what PE alone misses.
- **PE high, SE low** — hedged wording, same answer every time: usually
  fine, and exactly what PE alone false-alarms on.

## What does a Semantic Entropy number mean?

SE is the entropy, in nats, of how the N answers split across meaning
clusters: 0 means every answer meant the same thing, and the maximum is
ln N (≈ 2.30 for N = 10), meaning every answer was different.

| Cluster split (N = 10) | SE (nats) | Reading |
|---|---|---|
| 10 | 0.00 | full agreement |
| 9 + 1 | 0.33 | one stray answer |
| 5 + 5 | 0.69 | two camps |
| 7 + 2 + 1 | 0.80 | real wobble |
| 4 + 3 + 2 + 1 | 1.28 | scattered |
| 1 × 10 | 2.30 | every answer different |

These are reference points, not verdicts — the threshold that separates
"fine" from "hallucinating" depends on the model and the question set, and
finding it is what the benchmark is for. The full derivation is in the
[walkthrough](SEMANTIC_ENTROPY_WALKTHROUGH.md).

## What does an AUROC number mean?

**AUROC is the probability that, given one hallucinated answer and one
correct answer picked at random, the detector gives the hallucinated one the
higher score.** It runs from 0 to 1 and has no unit.

| AUROC | Reading |
|---|---|
| 1.0 | always ranks the hallucinated answer higher — perfect |
| 0.75 | this repo's target for SE on TriviaQA |
| 0.5 | a coin flip — the detector carries no signal |
| < 0.5 | ranks them backwards; flipping the score's sign fixes it |

- **ROC vs. AUROC.** The ROC curve plots, for every possible threshold, the
  share of hallucinations caught against the share of correct answers wrongly
  flagged — use it to *choose* a threshold. AUROC is the area under that
  curve: one number that grades the *ranking* with no threshold at all.
- **It is not accuracy.** Accuracy needs a threshold; AUROC never picks one.
  Two detectors with the same AUROC can behave very differently at the
  threshold you'd actually run.
- **Compare in absolute points.** "SE beats PE by 0.05" means 0.05 on the
  0–1 scale, not 5% of SE's value.
- **Distrust ≈ 0.99.** On a task like TriviaQA that usually means something
  leaked into the score, not a breakthrough.

Plain "AUC" (area under *a* curve) is usually understood as AUROC; this repo
writes AUROC to rule out the precision-recall area (AUPRC). Full entry:
[glossary](../GLOSSARY.md#what-is-auroc-and-how-is-it-different-from-the-roc-curve).

## What does it look like on real questions?

The numbers below are illustrative, to show the shapes to look for. For
measured results on 200 held-out questions, see
[What did the first real SEP run measure?](../sep/SEP_PROBE.md#what-did-the-first-real-sep-run-measure).

**Confident and correct.** "Who wrote the novel 1984?" — all ten samples say
Orwell: one cluster, SE = 0, no escalation, the greedy answer is returned.

**False premise.** "Which case did Saul Goodman argue before the Supreme
Court?" — he never did, and the samples invent different cases: many
clusters, SE near ln 10, escalation fires, and the judge can reject the
premise instead of inventing an eleventh case.

**Ambiguous question.** "What is the population of Tel Aviv?" — some samples
answer for the city, some for the metro area: a few large clusters, a
middling SE. Here high SE signals an under-specified question, not
ignorance — a reminder that SE measures disagreement, not falsehood.
