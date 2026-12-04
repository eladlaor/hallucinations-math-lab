"""Adding the judge's answers to a `--no-judge` benchmark run.

The judge's answer depends only on the question, so a GPU run can skip the
judge (and keep cloud credentials off the GPU host) and have the answers
filled in afterwards. Pins:

- backfilling a `--no-judge` run gives the same rows as running with the
  judge from the start: `judge_answer` on every row, and escalated rows
  answered by the judge;
- each question costs exactly one judge call;
- the result feeds escalation_uplift.py, which refuses a `--no-judge` run;
- a run that already has judge answers, or overwriting the input, is refused.
"""

import json
from pathlib import Path

import pytest

from eval.backfill_judge import backfill
from eval.benchmark_results import load_rows
from eval.escalation_uplift import uplift_report
from eval.run_benchmark import run as run_benchmark
from hallucinations_math_lab import (
    DetectorName,
    PredictiveEntropyDetector,
    ResponseEvaluator,
    SemanticEntropyDetector,
)
from tests.unit.test_benchmark_pipeline import (
    CountingJudge,
    EqualityNLI,
    ScatteringSLM,
    _write_questions,
)


def _run(tmp_path: Path, name: str, judge: CountingJudge | None) -> Path:
    questions = tmp_path / "questions.jsonl"
    if not questions.exists():
        _write_questions(questions)
    results = tmp_path / name
    evaluator = ResponseEvaluator(
        slm=ScatteringSLM(),
        detectors=[PredictiveEntropyDetector(), SemanticEntropyDetector(scorer=EqualityNLI())],
        escalation_detector=DetectorName.SEMANTIC_ENTROPY,
        escalation_threshold=1.0,
        judge=judge,
    )
    run_benchmark(questions, results, judge=judge is not None, evaluator=evaluator)
    return results


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_backfilled_run_matches_a_run_made_with_the_judge(tmp_path):
    no_judge = _run(tmp_path, "no_judge.jsonl", judge=None)
    with_judge = _run(tmp_path, "with_judge.jsonl", judge=CountingJudge())
    backfilled = tmp_path / "backfilled.jsonl"

    judge = CountingJudge()
    n = backfill(no_judge, backfilled, judge=judge)

    assert n == len(_rows(no_judge))
    assert _rows(backfilled) == _rows(with_judge)
    assert any(r["escalated"] for r in _rows(backfilled)), "fixture must escalate something"
    assert len(judge.prompts) == n, "exactly one judge call per question"


def test_backfilled_run_feeds_escalation_uplift(tmp_path):
    no_judge = _run(tmp_path, "no_judge.jsonl", judge=None)
    backfilled = tmp_path / "backfilled.jsonl"
    backfill(no_judge, backfilled, judge=CountingJudge())

    report = uplift_report(load_rows(backfilled), source=str(backfilled))

    assert report["n_judge_answered"] > 0


def test_refuses_a_run_that_already_has_judge_answers(tmp_path):
    with_judge = _run(tmp_path, "with_judge.jsonl", judge=CountingJudge())

    with pytest.raises(ValueError, match="already has judge answers"):
        backfill(with_judge, tmp_path / "out.jsonl", judge=CountingJudge())


def test_refuses_to_overwrite_its_input(tmp_path):
    no_judge = _run(tmp_path, "no_judge.jsonl", judge=None)

    with pytest.raises(ValueError, match="overwrite"):
        backfill(no_judge, no_judge, judge=CountingJudge())
