<p align="center">
  <img src="knowledge/images/better_call_small.jpeg" alt="Better Call Small Trained Models! Calling LLM-as-a-judge is a pain?" width="360">
</p>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12–3.13](https://img.shields.io/badge/python-3.12%E2%80%933.13-blue.svg)](pyproject.toml)
[![Hugging Face: SEP probe](https://img.shields.io/badge/%F0%9F%A4%97%20model-SEP--gemma--4--E2B--it-yellow.svg)](https://huggingface.co/eladlaor/SEP-gemma-4-E2B-it)

Ask a model the same question n times. If it knows the answer, the n answers
agree in meaning. If it doesn't, it makes up a bunch of different ones. **Semantic
Entropy** turns this concept into a continuous measurement, and this repo evaluates how well
that number can catch hallucinations in open-weight models (compared to other types of detectors).

Past research (by Farquhar and Kossen) brings to mind an even more interesting challenge: can a tiny trained classifier, probing the model's hidden
state once, *before it starts generating a response*, predict the same effective signal?

> An on-stage presentation of the concept behind this repo was recorded at Reversim Summit 2026. A link to the
> recording will be added here once it is published.

⭐ Star the repo to keep track of advancements and support this ongoing research ⭐

**Contents:** [Key result](#key-result) · [Try it](#try-it) · [How it works](#how-it-works) · [Research papers](#research-this-builds-on) · [Published probe](#use-the-published-probe) · [Docs](#documentation) · [Limitations](#limitations) · [Roadmap](#roadmap)

## Key result

On `google/gemma-4-E2B-it`, over 1000 held-out TriviaQA questions, the model
answered 604 wrong. At its default threshold, Semantic Entropy flagged 271
answers as likely hallucinations: 247 of them were wrong (91% of flags
correct), catching 41% of all the wrong answers while wrongly flagging 6% of
the correct ones. A lower threshold catches more at the cost of more false
flags. AUROC scores that whole trade-off, and on it the three detectors are
close:

| Detector | Cost per question | AUROC (95% CI) |
|---|---|---|
| Semantic Entropy (SE) | 11 generations + meaning clustering | **0.780** (0.754–0.805) |
| Predictive Entropy (PE), baseline | free, from token probabilities | 0.769 (0.740–0.798) |
| Semantic Entropy Probe (SEP) | one forward pass over the prompt | 0.748 (0.716–0.778) |

SE's margin over PE (+0.01) is within noise on these short factual answers.
On 7 trick questions (false premises, unknowable facts), SE flagged them
and PE and SEP did not; too few to call it more than a lead. Full numbers, the
escalation curve and the targets met and missed are in
[Benchmarking](knowledge/evaluation/BENCHMARKING.md#what-did-the-1000-question-run-measure);
the probe's layer study is in [SEP probe](knowledge/sep/SEP_PROBE.md#what-did-the-first-real-sep-run-measure).

## Try it

<p align="center">
  <img src="knowledge/images/the_lab.jpeg" alt="Walter White and Jesse Pinkman checking samples in the lab, Breaking Bad" width="480">
</p>

No GPU and no LLM. The only model it downloads is a 1.6 GB meaning checker:

```bash
git clone https://github.com/eladlaor/hallucinations-math-lab.git
cd hallucinations-math-lab
uv sync --all-extras
uv run python -m demo.web        # open http://127.0.0.1:8765
```

<p align="center">
  <img src="knowledge/images/playground_clustering.gif" alt="Animation: ten wordings of one answer collapse into one meaning (SE 0, don't escalate); ten contradicting answers split into seven meanings (SE 1.834, escalate)" width="760">
</p>

In **Score answers**, load the presets one by one and press **Score answers**.
All three answer the same question, *"In Breaking Bad, what do Saul Goodman's
TV commercials tell viewers to do?"*, the way a model might:

| Preset | The ten answers | Meaning clusters | SE | Escalate? |
|---|---|---|---|---|
| Consistent | "Better call Saul!", ten times | 1 | 0.00 | no |
| Paraphrased | ten wordings of it, from "Call Saul." to "They tell viewers to call Saul." | 1 | 0.00 | no |
| Divergent | ten answers that contradict each other, from "Call a lawyer they can trust." to "Plead not guilty." | 7 | 1.83 | **yes** |

Predictive entropy scores the paraphrases *higher* than the consistent
answers, because it sees varied wording as doubt. Semantic Entropy sees one
meaning. That gap is the whole case for the method.

Prefer the terminal? `uv run python examples/score_precollected_samples.py`
prints the same table.

## How it works

1. Sample N answers to the question (default 10), plus one greedy answer.
2. Group the answers by meaning: two answers share a group when a small NLI
   model ([DeBERTa-MNLI](https://huggingface.co/microsoft/deberta-large-mnli))
   says each one implies the other.
3. Semantic Entropy is the entropy over those groups: 0 when every answer
   means the same thing, ln 10 ≈ 2.3 when all ten differ.
4. Above a threshold, the question is escalated; below it, you get the
   model's own answer. By default, escalation hands the question to a stronger
   judge model (Gemini on Vertex AI). But a high score means the model is
   missing knowledge, and a bigger model may be missing it too. Often the right
   escalation is better or broader retrieval that supplies the missing facts,
   not a stronger model. The score tells you *when* to escalate; *how* is
   your choice.

| Detector | Reads | Paper |
|---|---|---|
| **SE** | how many different meanings appear across N answers | [Farquhar et al., *Nature* 2024](https://www.nature.com/articles/s41586-024-07421-0) |
| **SEP** | the hidden state before answering, through a trained logistic probe | [Kossen et al., 2024](https://arxiv.org/abs/2406.15927) |
| **PE** | token probabilities of the answers | baseline |

More in [The detectors, explained](knowledge/theory/DETECTORS_EXPLAINED.md).

## Research this builds on

This repo implements and evaluates methods from these papers:

- **Semantic Entropy, introduced.** Lorenz Kuhn, Yarin Gal, Sebastian
  Farquhar. *Semantic Uncertainty: Linguistic Invariances for Uncertainty
  Estimation in Natural Language Generation.* ICLR 2023.
  [arXiv:2302.09664](https://arxiv.org/abs/2302.09664)
- **Semantic Entropy for hallucination detection.** Sebastian Farquhar,
  Jannik Kossen, Lorenz Kuhn, Yarin Gal. *Detecting hallucinations in large
  language models using semantic entropy.* Nature 630, 625–630 (2024).
  [doi:10.1038/s41586-024-07421-0](https://www.nature.com/articles/s41586-024-07421-0)
- **Semantic Entropy Probes.** Jannik Kossen, Jiatong Han, Muhammed Razzak,
  Lisa Schut, Shreshth Malik, Yarin Gal. *Semantic Entropy Probes: Robust and
  Cheap Hallucination Detection in LLMs.* 2024.
  [arXiv:2406.15927](https://arxiv.org/abs/2406.15927)
- **The benchmark questions.** Mandar Joshi, Eunsol Choi, Daniel Weld, Luke
  Zettlemoyer. *TriviaQA: A Large Scale Distantly Supervised Challenge Dataset
  for Reading Comprehension.* ACL 2017.
  [arXiv:1705.03551](https://arxiv.org/abs/1705.03551)

Where this repo departs from the probe paper, and why, is listed in
[SEP probe](knowledge/sep/SEP_PROBE.md#how-does-this-sep-differ-from-the-paper).

## Use the published probe

The probe for `google/gemma-4-E2B-it` is on the Hugging Face Hub as
[`eladlaor/SEP-gemma-4-E2B-it`](https://huggingface.co/eladlaor/SEP-gemma-4-E2B-it),
with its [calibration dataset](https://huggingface.co/datasets/eladlaor/SEP-gemma-4-E2B-it-calibration).
To enable it, set in `.env`:

```bash
SLM_PROVIDER=hf_transformers
SEP_PROBE_PATH=hf://eladlaor/SEP-gemma-4-E2B-it@v2
ENABLED_DETECTORS=["predictive_entropy","semantic_entropy_probe","semantic_entropy"]
```

Calibrate `SEP_THRESHOLD` on a dev set before relying on it for escalation
([why](knowledge/sep/SEP_PROBE.md#what-did-the-first-real-sep-run-measure)).

## Documentation

| I want to | Read |
|---|---|
| use the playground, the CLI, or score my own model's answers | [User Guide](knowledge/usage_guides/USER_GUIDE.md) |
| know whether my machine can run the model | [Hardware](knowledge/setup/HARDWARE.md) |
| benchmark detectors, re-score a run, compare models | [Benchmarking](knowledge/evaluation/BENCHMARKING.md) |
| use, train or understand the probe | [SEP probe](knowledge/sep/SEP_PROBE.md) |
| understand SE, PE and AUROC | [The detectors, explained](knowledge/theory/DETECTORS_EXPLAINED.md) · [SE walkthrough](knowledge/theory/SEMANTIC_ENTROPY_WALKTHROUGH.md) · [Glossary](knowledge/GLOSSARY.md) |
| know where this breaks | [Caveats](knowledge/CAVEATS.md) |
| fix an error | [Troubleshooting](knowledge/troubleshooting/TROUBLESHOOTING.md) |
| change the code or add a detector | [Developer Guide](knowledge/usage_guides/DEVELOPER_GUIDE.md) |
| serve the model on Vertex AI or my own GPU | [DevOps Guide](knowledge/usage_guides/DEVOPS_GUIDE.md) |
| run the tests | [QA Guide](knowledge/usage_guides/QA_GUIDE.md) |

## Limitations

- Only applicable for open-weight models. 
- This is meant for factual answers only. Clustering by meaning gets unreliable on long multi-claim answers.
- SE measures disagreement, not falsehood. So this won't help a model that is confidently and consistently wrong.
- Escalation doesn't necessarily have to mean sending to a 'stronger' model. Sometimes a broader/different retrieval would be a more relevant escalation.
- Currently only a Gemma 4 model is registered. Adding another takes a
  [registry entry](knowledge/usage_guides/DEVELOPER_GUIDE.md#how-do-i-add-a-model-to-the-registry).

## Roadmap

- **Retrieval as an escalation path.** Let a high score trigger better or
  broader retrieval instead of a stronger model, and measure which one fixes
  more answers.
- **Cost next to accuracy.** Report cost and latency per question for every
  detector alongside AUROC, with an LLM-as-a-judge detector as the reference
  point, so the choice becomes where to sit on the trade-off, not only which
  detector "wins".
- **More models.** Probes for more open-weight models beyond Gemma 4 E2B,
  published on the Hugging Face Hub like the first one.

⭐ Starring is caring ⭐
