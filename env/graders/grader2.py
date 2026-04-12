from __future__ import annotations

import pandas as pd

from env.models import GraderResult
from env.tasks.task2_schema import Task2SchemaEnv

EXPECTED_COLUMNS = {
    "employee_id",
    "name",
    "age",
    "salary",
    "department",
    "phone",
    "ssn",
    "hire_date",
    "consent_flag",
}
CRITICAL_COLUMNS = {"employee_id", "salary", "consent_flag"}


def _rows_passing(env: Task2SchemaEnv) -> int:
    df = env.df
    if df is None or len(df) == 0:
        return 0
    present = set(df.columns)
    missing_crit = CRITICAL_COLUMNS - present
    if missing_crit:
        return 0
    present_crit = list(CRITICAL_COLUMNS & present)
    return int(df[present_crit].notna().all(axis=1).sum())


def _column_recovery(env: Task2SchemaEnv) -> float:
    """Fraction of expected columns present after agent fixes."""
    if env.df is None:
        return 0.0
    present = set(env.df.columns)
    return round(len(EXPECTED_COLUMNS & present) / len(EXPECTED_COLUMNS), 4)


def _type_correctness(env: Task2SchemaEnv) -> float:
    """Check critical numeric columns have correct dtype."""
    if env.df is None:
        return 0.0

    checks = [
        ("age", pd.api.types.is_numeric_dtype),
        ("salary", pd.api.types.is_numeric_dtype),
    ]
    score = 0.0
    total = 0
    for col, check_fn in checks:
        if col in env.df.columns:
            total += 1
            if check_fn(env.df[col]):
                score += 1.0
    return round(score / total, 4) if total > 0 else 0.0


def _type_mismatch_count(env: Task2SchemaEnv) -> int:
    """Count critical type checks that are present but still incorrect."""
    if env.df is None:
        return 0

    mismatches = 0
    checks = [
        ("age", pd.api.types.is_numeric_dtype),
        ("salary", pd.api.types.is_numeric_dtype),
    ]
    for col, check_fn in checks:
        if col in env.df.columns and not check_fn(env.df[col]):
            mismatches += 1
    return mismatches


def grade_task2(env: Task2SchemaEnv) -> GraderResult:
    """
    Task 2: Schema Drift Remediation scorer.
    Formula:
      base          = rows_passing / total_rows
      col_recovery  = present_expected_cols / total_expected_cols
      type_correct  = correct_dtype_cols / checked_cols
      composite     = base*0.60 + col_recovery*0.25 + type_correct*0.15
      blast_penalty = -0.10 * blast_events
      score         = clamp(composite + blast_penalty, 0.0, 1.0)
    """
    total = len(env.df) if env.df is not None else 0
    if total == 0:
        return GraderResult(score=0.0, breakdown={}, explanation="Empty DataFrame.")

    passing = _rows_passing(env)
    base = round(passing / total, 4)
    col_recovery = _column_recovery(env)
    type_correct = _type_correctness(env)
    composite = base * 0.60 + col_recovery * 0.25 + type_correct * 0.15

    present_cols = set(env.df.columns) if env.df is not None else set()
    missing_expected = len(EXPECTED_COLUMNS - present_cols)
    unresolved_schema = any(
        bug.get("type") == "schema_drift" and bug.get("bug_id") not in env.fixed_bug_ids
        for bug in getattr(env, "ground_truth", [])
    )
    unresolved_types = _type_mismatch_count(env)
    no_remediation = env.step_count > 0 and len(env.fixed_bug_ids) == 0

    unresolved_penalty = 0.0
    if unresolved_schema:
        unresolved_penalty -= 0.04
    if missing_expected > 0:
        unresolved_penalty -= min(0.06, 0.02 * missing_expected)
    if unresolved_types > 0:
        unresolved_penalty -= min(0.06, 0.03 * unresolved_types)
    if no_remediation:
        unresolved_penalty -= 0.08

    blast_penalty = round(-0.10 * env.blast_events, 4)
    score = round(max(0.0, min(1.0, composite + unresolved_penalty + blast_penalty)), 4)

    schema_compliance = round(max(0.0, 1.0 - (missing_expected / len(EXPECTED_COLUMNS))), 4)

    return GraderResult(
        score=score,
        breakdown={
            "rows_validation": base,
            "schema_compliance": schema_compliance,
            "column_recovery": col_recovery,
            "column_coverage": col_recovery,
            "type_correctness": type_correct,
            "blast_radius_penalty": blast_penalty,
            "unresolved_penalty": round(unresolved_penalty, 4),
            "bugs_fixed": round(len(env.fixed_bug_ids) / env.TOTAL_BUGS, 4),
            "rows_passing": float(passing),
            "total_rows": float(total),
            "blast_events": float(env.blast_events),
        },
        explanation=(
            f"rows_ok={passing}/{total}(x0.60), "
            f"col_recovery={col_recovery}(x0.25), "
            f"type_ok={type_correct}(x0.15), "
            f"unresolved_penalty={round(unresolved_penalty, 4)}, "
            f"blast_penalty={blast_penalty} -> {score}"
        ),
    )
