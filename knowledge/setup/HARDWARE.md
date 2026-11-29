# Hardware

## Table of contents

- [Summary](#summary)
- [What hardware do I need, and why?](#what-hardware-do-i-need-and-why)
  - [How do I check which tier my machine fits?](#how-do-i-check-which-tier-my-machine-fits)

## Summary

Tier 0 (any laptop) runs the library, the playground's *Score answers* tab,
and every scoring script. Running Gemma 4 locally needs tier 1 or above.
`uv run python -m demo.check_hardware` tells you which tier your machine fits.

## What hardware do I need, and why?

A machine can run everything in its tier and the tiers below it;
[the checker](#how-do-i-check-which-tier-my-machine-fits) finds yours. Linux
and macOS only, for now.

| Tier | What you can run | Download (once) | NVIDIA GPU memory | Apple Silicon Mac memory | No usable GPU |
|---|---|---|---|---|---|
| **0** | the library, the quickstart, every scoring script (`compute_auroc`, `compare_models`, …) on existing results, and the benchmark or demo against a **remote** model server | ~1.3 GB of Python packages (macOS; larger with Linux GPU builds), +1.6 GB for the DeBERTa meaning check | not needed | any | any machine with 8 GB of memory |
| **1** | `gemma-4-E2B-it` locally — the default | 10.2 GB | 16 GB | 24 GB | 24 GB of memory; runs, but slowly |
| **2** | `gemma-4-E4B-it` | 16.0 GB | 24 GB (one L4) | 32 GB | not practical |
| **3** | `gemma-4-26B-A4B-it` / `gemma-4-31B-it` | 51.6 GB / 62.5 GB | 80 GB (one A100) / 2× 80 GB ("two A100s, eighty gig each") | 96 GB / 128 GB — estimates, untested | not practical |

The GPU and Mac columns are minimums. Disk: the download size plus a few GB
of headroom, in `~/.cache/huggingface` unless `HF_HOME` moves it. No model is
gated, so no Hugging Face account is needed.

**Why does it need this much memory?** The whole model has to sit in memory
while it answers, and every parameter takes 2 bytes, because the models run
unquantized in bf16 ("bee-eff-sixteen", a 16-bit number format). So memory ≈
2 × parameters: E2B's 5.1 billion parameters are its 10.2 GB, plus room for
the text being generated. The misunderstanding to avoid: "26B-A4B" means only
about 4 billion parameters do work for each word, but all 26 billion must
still be loaded — the "A4B" saves time, not memory.

**Why does a Mac need more than an NVIDIA GPU of the same size?** An Apple
Silicon Mac shares one pool of memory between the CPU and the GPU, and macOS
lets the GPU use only part of it (roughly two-thirds to three-quarters), while
the rest of the system needs room too. The project uses the Mac's GPU
automatically; the DeBERTa meaning check runs on its CPU. Intel Macs have no
usable GPU here.

**Why is a GPU strongly recommended, when the CPU works?** Each question
generates 11 answers (`SAMPLE_N`=10 samples plus one greedy answer), and SE
then compares those answers in pairs with DeBERTa. All of that is many
passes through the model per question, which a GPU does in parallel and a
CPU does slowly. Lowering `SAMPLE_N` speeds it up proportionally, at the cost
of a noisier SE.

**Why does bandwidth matter only once?** Models, DeBERTa and the TriviaQA
questions (~7 MB) download on first use and are cached. At 100 Mbit/s
("a hundred megabit"), 10 GB takes about 15 minutes. After that, only the
Gemini judge (`chat`, or a benchmark without `--no-judge`) and remote
servers use the network, with small requests.

**What if my machine is below tier 1?** Run the model somewhere else: a vLLM
server on a rented GPU or a Vertex AI endpoint ([DevOps
Guide](../usage_guides/DEVOPS_GUIDE.md)). This machine then only needs
tier 0.

### How do I check which tier my machine fits?

Run the checker (after `uv sync --all-extras`):

```bash
uv run python -m demo.check_hardware
```

```
OS            Darwin arm64
Memory        36 GB
NVIDIA GPU    none
PyTorch GPU   cuda=False  mps=True
Free disk     301 GB (model cache)
Download      29 Mbit/s

Tier 2: google/gemma-4-E4B-it on apple
Download      16.0 GB once, about 75 min

Set in .env:
VLLM_MODEL_ID=google/gemma-4-E4B-it
```

It reads the machine's memory, NVIDIA GPU memory, which GPU PyTorch can use,
and free disk where models are cached; times a 7 MB download from Hugging
Face; and picks the largest model that fits both memory and disk, using the
figures in the table above. Agents should add `--json` for machine-readable
output; `--no-network` skips the speed test.
