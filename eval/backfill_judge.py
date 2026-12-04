"""Add the judge's answers to a benchmark run made with `--no-judge`.

The judge's answer depends only on the question, never on the small model's
samples, so the judge can be asked after the run. That lets a GPU run skip the
judge, and keep cloud credentials off the GPU host, without losing the
escalation measurements. The output is the file the run would have written
with the judge on:

  - every row gets `judge_answer` (escalation_uplift.py needs it on every row
    to compare the detector's escalations with random ones at the same rate);
  - escalated rows take the judge's answer as `final_answer`, with
    `final_answer_source` = judge_model.

Detector scores, escalation decisions and samples are copied unchanged. One
judge call per question; rows are written as they finish, and the first
failure stops the run, keeping the rows already written.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from eval.benchmark_results import (
    ESCALATED_FIELD,
    FINAL_ANSWER_FIELD,
    FINAL_ANSWER_SOURCE_FIELD,
    ID_FIELD,
    JUDGE_ANSWER_FIELD,
    QUESTION_FIELD,
    BenchmarkRow,
    load_rows,
    run_config,
)
from hallucinations_math_lab.constants import LOG_EXTRA_KEY, AnswerSource
from hallucinations_math_lab.judges.protocol import Judge

logger = logging.getLogger(__name__)


def _with_judge_answer(row: BenchmarkRow, judge_answer: str) -> BenchmarkRow:
    if not row[ESCALATED_FIELD]:
        return {**row, JUDGE_ANSWER_FIELD: judge_answer}
    return {
        **row,
        JUDGE_ANSWER_FIELD: judge_answer,
        FINAL_ANSWER_FIELD: judge_answer,
        FINAL_ANSWER_SOURCE_FIELD: str(AnswerSource.JUDGE_MODEL),
    }


def backfill(in_path: Path, out_path: Path, *, judge: Judge) -> int:
    """Ask `judge` every question of the `--no-judge` run `in_path` and write the
    completed run to `out_path`; return the number of rows written."""
    if in_path.resolve() == out_path.resolve():
        raise ValueError(f"Refusing to overwrite the run being backfilled: {in_path}.")
    rows = load_rows(in_path)
    run_config(rows, str(in_path))  # one run per file, as every scoring script requires
    answered = [row.get(ID_FIELD) for row in rows if row.get(JUDGE_ANSWER_FIELD) is not None]
    if answered:
        raise ValueError(
            f"{in_path} already has judge answers ({len(answered)} rows, first id="
            f"{answered[0]!r}); backfill only takes a run made with --no-judge."
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f_out:
        for row_no, row in enumerate(rows, start=1):
            where = f"{in_path} row {row_no} (id={row.get(ID_FIELD)})"
            try:
                judge_answer, _reasoning = judge.answer(row[QUESTION_FIELD])
            except Exception as e:
                logger.error(
                    "Judge backfill failed; stopping. Rows written so far are kept.",
                    extra={
                        LOG_EXTRA_KEY: {
                            "where": where,
                            "rows_written": row_no - 1,
                            "out_path": str(out_path),
                            "error": str(e),
                        }
                    },
                )
                raise
            f_out.write(json.dumps(_with_judge_answer(row, judge_answer)) + "\n")
            f_out.flush()

    logger.info(
        "Judge backfill complete.",
        extra={
            LOG_EXTRA_KEY: {
                "in_path": str(in_path),
                "out_path": str(out_path),
                "rows_written": len(rows),
                "escalated": sum(bool(row[ESCALATED_FIELD]) for row in rows),
            }
        },
    )
    return len(rows)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Add the judge's answers to a benchmark run made with --no-judge."
    )
    p.add_argument("--in", dest="in_path", type=Path, required=True, help="A --no-judge run.")
    p.add_argument("--out", dest="out_path", type=Path, required=True, help="New results file.")
    return p


if __name__ == "__main__":
    from hallucinations_math_lab.judges import GeminiJudge

    logging.basicConfig(level=logging.INFO)
    args = build_parser().parse_args()
    backfill(args.in_path, args.out_path, judge=GeminiJudge())
