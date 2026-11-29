"""SEP_PROBE.md's "How does this SEP differ from the paper?" table tracks SEPPaperDeviation."""

import re
from pathlib import Path

from hallucinations_math_lab.constants import SEPPaperDeviation

SEP_DOC = Path(__file__).resolve().parents[2] / "knowledge" / "sep" / "SEP_PROBE.md"
DEVIATION_ROW = re.compile(r"^\| (D\d+) \|", re.MULTILINE)


def test_sep_probe_deviation_table_lists_exactly_the_enum_ids() -> None:
    ids = DEVIATION_ROW.findall(SEP_DOC.read_text(encoding="utf-8"))
    assert ids == [str(d) for d in SEPPaperDeviation]
