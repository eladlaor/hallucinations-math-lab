# Troubleshooting

## Table of contents

- [Summary](#summary)
- [Why does startup fail with `error parsing value for field "enabled_detectors"`?](#why-does-startup-fail-with-error-parsing-value-for-field-enabled_detectors)
- [Why does `--sweep` fail with "not in the model registry"?](#why-does---sweep-fail-with-not-in-the-model-registry)
- [Why does SEP raise `FileNotFoundError`?](#why-does-sep-raise-filenotfounderror)
- [Why is my `.pt` probe refused with `ObsoleteSEPProbeError`?](#why-is-my-pt-probe-refused-with-obsoletesepprobeerror)
- [Why does SEP raise `SEPProbeMismatchError` before any scoring?](#why-does-sep-raise-sepprobemismatcherror-before-any-scoring)
- [Why does SEP on vLLM raise `UnsupportedHiddenStateRequest`?](#why-does-sep-on-vllm-raise-unsupportedhiddenstaterequest)
- [Why do I get a connection error to `VLLM_BASE_URL`?](#why-do-i-get-a-connection-error-to-vllm_base_url)
- [Why does escalation fail with a credentials error?](#why-does-escalation-fail-with-a-credentials-error)
- [Why is SE always about 0?](#why-is-se-always-about-0)
- [Why is SE always very high?](#why-is-se-always-very-high)

## Summary

Common errors and what causes them. Most come from `.env`: list settings must
be JSON, every model id must be in the registry, and the judge needs Google
credentials.

## Why does startup fail with `error parsing value for field "enabled_detectors"`?
List and dict settings must be JSON in `.env`:
`ENABLED_DETECTORS=["predictive_entropy","semantic_entropy"]`, not a
comma-separated list. The same holds for `TARGET_MODEL_IDS` and
`TARGET_MODEL_BASE_URLS`.

## Why does `--sweep` fail with "not in the model registry"?
Every id in `TARGET_MODEL_IDS` must match an entry in
`demo/model_registry.py` exactly, including case.

## Why does SEP raise `FileNotFoundError`?
SEP is enabled but no probe directory exists for the model being run. Train
one ([SEP probe](../sep/SEP_PROBE.md#how-do-i-train-and-use-a-semantic-entropy-probe)) or set
`SEP_PROBE_PATH` (single-model runs only).

## Why is my `.pt` probe refused with `ObsoleteSEPProbeError`?
It is a pre-classifier ridge probe that predicts SE in nats; SEP now
outputs p(high SE), and an old probe cannot be converted. Retrain
(`eval.collect_sep_dataset`, then `eval.train_sep_probe`), or point
`SEP_PROBE_PATH` at a probe directory or an `hf://` probe. Any other regular
file is refused the same way: `SEP_PROBE_PATH` must name a directory.

## Why does SEP raise `SEPProbeMismatchError` before any scoring?
The probe was trained on a different backbone or prompt than the one under
test: model id, Hub revision, layer count, hidden size, answer instruction
or chat template. The message lists every mismatch with both values. Use a
probe trained for this exact model and `ANSWER_INSTRUCTION`, or retrain.

## Why does SEP on vLLM raise `UnsupportedHiddenStateRequest`?
The vLLM embed runner pools only the last layer, and this probe reads other
layers (or `VLLM_EMBED_BASE_URL` is unset, so no hidden states are
available at all). Use `SLM_PROVIDER=hf_transformers`, or train the probe
with `--layers final`.

## Why do I get a connection error to `VLLM_BASE_URL`?
`SLM_PROVIDER=vllm` but the server is not reachable. Check with
`curl $VLLM_BASE_URL/models`, or switch back to
`SLM_PROVIDER=hf_transformers`. On Vertex, add
`-H "Authorization: Bearer $(gcloud auth print-access-token)"`; a
name-resolution error right after deploying usually means the dedicated
endpoint's DNS name has not propagated yet.

## Why does escalation fail with a credentials error?
`GCP_PROJECT_ID` is unset or `gcloud auth application-default login` has not
been run for an account with Vertex access. This is deliberate fail-fast.

## Why is SE always about 0?
The samples are identical, which almost always means the temperature is 0
somewhere. Check `SAMPLE_TEMPERATURE` and, on vLLM, the server's settings.

## Why is SE always very high?
Clustering is splitting paraphrases. Check `NLI_MODEL_ID`, and run
`examples/score_precollected_samples.py`: with a healthy NLI model, the
"paraphrased" row is one cluster with SE 0.
