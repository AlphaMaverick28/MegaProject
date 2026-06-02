"""General helper functions for dataset profiling and generated artifacts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
GENERATED_DIR = ROOT_DIR / "generated"
CONFIG_DIR = GENERATED_DIR / "configs"
CODE_DIR = GENERATED_DIR / "code"
TEST_DIR = GENERATED_DIR / "tests"


def ensure_generated_dirs() -> None:
    for directory in (CONFIG_DIR, CODE_DIR, TEST_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def clean_name(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_]+", "_", value.strip().lower())
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "feature"


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    datetime_like_columns = [
        col
        for col in df.columns
        if any(token in col.lower() for token in ("date", "time", "created", "updated"))
    ]
    categorical_columns = [
        col for col in df.columns if col not in numeric_columns and col not in datetime_like_columns
    ]

    return {
        "rows": int(len(df)),
        "columns": df.columns.tolist(),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "datetime_like_columns": datetime_like_columns,
        "missing_values": df.isna().sum().to_dict(),
    }


def save_generated_file(path: Path, content: str) -> str:
    ensure_generated_dirs()
    path.write_text(content, encoding="utf-8")
    return str(path)


def default_sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [35, 28, 42, 55, 23, 31, 60, 39],
            "income": [55000, None, 80000, 120000, 32000, 47000, 90000, None],
            "education": ["Bachelor", "High School", "Master", "PhD", "High School", "Bachelor", "Master", None],
            "job_type": ["Private", "Government", "Private", "Private", "Self", "Government", "Private", "Self"],
            "years_experience": [10, 5, 18, 30, 1, 8, 35, 12],
            "credit_score": [720, 650, 780, 810, 580, 700, 760, 610],
            "loan_amount": [15000, 8000, 30000, 50000, 5000, 12000, 20000, 18000],
            "marital_status": ["Married", "Single", "Married", "Married", "Single", "Single", "Divorced", "Married"],
            "num_dependents": [2, 0, 3, 4, 0, 1, 2, 2],
            "region": ["Urban", "Rural", "Urban", "Urban", "Rural", "Suburban", "Urban", "Suburban"],
            "defaulted": [0, 0, 0, 0, 1, 0, 0, 1],
        }
    )
