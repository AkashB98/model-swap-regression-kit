"""Model swap regression kit: paired old-vs-new regression on a frozen suite."""
from .core import (
    SLICES, SLICE_PLAN, CaseResult, generate_cases, sign_test, mcnemar_test,
    minimum_detectable_wins, minimum_detectable_flips_note, flip_summary,
    slice_summaries, find_slice_regressions, run_all, check_report,
)
__all__ = ["SLICES", "SLICE_PLAN", "CaseResult", "generate_cases", "sign_test",
           "mcnemar_test", "minimum_detectable_wins", "minimum_detectable_flips_note",
           "flip_summary", "slice_summaries", "find_slice_regressions", "run_all", "check_report"]
__version__ = "0.1.0"
