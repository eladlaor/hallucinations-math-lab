"""GeminiJudge tests with an injected fake `google.genai` client (no GCP).

Contract pinned here:
  - The request asks for JSON validated against `JudgeVerdict` (reasoning
    before answer), at the configured thinking level and with no sampling
    parameters, with the prompt passed through verbatim.
  - A parsed verdict is returned as `(answer, reasoning)`.
  - A response that does not parse into a verdict fails fast.
  - Without an injected client, an empty GCP_PROJECT_ID fails fast.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hallucinations_math_lab.custom_types.llm_schemas import JudgeVerdict
from hallucinations_math_lab.judges.gemini import GeminiJudge

pytest.importorskip("google.genai")
from google.genai import types

MODEL_ID = "gemini-test"
PROMPT = "Who was the first person to walk on the Moon?"


def _client_returning(parsed: object, text: str = "") -> MagicMock:
    client = MagicMock()
    client.models.generate_content.return_value = SimpleNamespace(parsed=parsed, text=text)
    return client


def test_answer_returns_parsed_verdict_fields():
    verdict = JudgeVerdict(answer=" Neil Armstrong ", reasoning=" Apollo 11, 1969. ")
    judge = GeminiJudge(model_id=MODEL_ID, client=_client_returning(verdict))

    assert judge.answer(PROMPT) == ("Neil Armstrong", "Apollo 11, 1969.")


def test_answer_requests_structured_output():
    client = _client_returning(JudgeVerdict(answer="a", reasoning="r"))
    GeminiJudge(model_id=MODEL_ID, client=client).answer(PROMPT)

    kwargs = client.models.generate_content.call_args.kwargs
    assert kwargs["model"] == MODEL_ID
    assert kwargs["contents"] == PROMPT
    assert kwargs["config"].response_mime_type == "application/json"
    assert kwargs["config"].response_schema is JudgeVerdict
    # Gemini 3.5 ignores sampling parameters; thinking level is the control.
    assert kwargs["config"].temperature is None
    assert kwargs["config"].thinking_config.thinking_level == types.ThinkingLevel.LOW


def test_reasoning_is_generated_before_the_answer():
    """Structured output follows schema order; reasoning must precede answer."""
    assert list(JudgeVerdict.model_fields) == ["reasoning", "answer"]


def test_answer_fails_fast_on_unparseable_response():
    judge = GeminiJudge(model_id=MODEL_ID, client=_client_returning(None, text="not json"))

    with pytest.raises(RuntimeError, match="no valid JudgeVerdict"):
        judge.answer(PROMPT)


def test_missing_project_id_fails_fast_without_injected_client(monkeypatch):
    from hallucinations_math_lab.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("GCP_PROJECT_ID", "")
    try:
        with pytest.raises(RuntimeError, match="GCP_PROJECT_ID is empty"):
            GeminiJudge(model_id=MODEL_ID).answer(PROMPT)
    finally:
        get_settings.cache_clear()


def test_default_client_uses_the_judge_location_not_gcp_region(monkeypatch):
    """Gemini 3.5 is served only from Vertex's `global` location; `us-central1`
    (GCP_REGION's default, where the GPU endpoint lives) returns 404 for it."""
    from google import genai

    from hallucinations_math_lab.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project")
    monkeypatch.setenv("GCP_REGION", "us-central1")
    monkeypatch.delenv("JUDGE_LOCATION", raising=False)
    built = MagicMock()
    built.models.generate_content.return_value = SimpleNamespace(
        parsed=JudgeVerdict(answer="a", reasoning="r"), text=""
    )
    client_cls = MagicMock(return_value=built)
    monkeypatch.setattr(genai, "Client", client_cls)
    try:
        GeminiJudge(model_id=MODEL_ID).answer(PROMPT)
    finally:
        get_settings.cache_clear()

    assert client_cls.call_args.kwargs["location"] == "global"
    assert client_cls.call_args.kwargs["project"] == "test-project"
