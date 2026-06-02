"""Safe-ish local execution for generated Pandas code."""

from __future__ import annotations

import traceback
from typing import Any

import numpy as np
import pandas as pd

from workflows.state import AgentState


SAFE_GLOBALS: dict[str, Any] = {
    "np": np,
    "pd": pd,
    "__builtins__": {
        "__import__": __import__,
        "len": len,
        "range": range,
        "min": min,
        "max": max,
        "sum": sum,
        "abs": abs,
        "isinstance": isinstance,
        "bool": bool,
        "float": float,
        "int": int,
        "str": str,
        "Exception": Exception,
    }
}


def _run_basic_tests(engineer_features: Any) -> dict[str, Any]:
    try:
        loan_df = pd.DataFrame(
            {
                "age": [35, 28, 42],
                "income": [55000, None, 80000],
                "education": ["Bachelor", "High School", None],
                "job_type": ["Private", "Government", "Self"],
                "years_experience": [10, 5, 18],
                "credit_score": [720, 640, 580],
                "loan_amount": [15000, 8000, 30000],
                "marital_status": ["Married", "Single", "Married"],
                "num_dependents": [2, 0, 3],
                "region": ["Urban", "Rural", "Urban"],
                "defaulted": [0, 0, 1],
            }
        )
        transaction_df = pd.DataFrame(
            {
                "customer_id": [1, 1, 2],
                "amount": [100, None, 50],
                "quantity": [2, 0, 1],
                "transaction_date": ["2026-01-01", None, "2026-01-03"],
                "category": ["A", "A", "B"],
            }
        )
        invalid_loan_df = pd.DataFrame(
            {
                "age": ["bad", 30],
                "income": ["wrong", 60000],
                "education": [None, "Bachelor"],
                "job_type": ["Self", "Private"],
                "years_experience": [1, "invalid"],
                "credit_score": ["low", 700],
                "loan_amount": [5000, "bad"],
                "marital_status": ["Single", "Married"],
                "num_dependents": [0, "many"],
                "region": ["Rural", "Urban"],
                "defaulted": [1, 0],
            }
        )

        loan_output = engineer_features(loan_df)
        transaction_output = engineer_features(transaction_df)
        empty_output = engineer_features(pd.DataFrame())
        invalid_output = engineer_features(invalid_loan_df)

        assert isinstance(loan_output, pd.DataFrame)
        assert isinstance(transaction_output, pd.DataFrame)
        assert isinstance(empty_output, pd.DataFrame)
        assert isinstance(invalid_output, pd.DataFrame)
        assert len(loan_output) == len(loan_df)
        assert len(transaction_output) == len(transaction_df)
        assert empty_output.empty
        assert len(invalid_output) == len(invalid_loan_df)

        return {"success": True, "logs": "Basic generated-code tests passed.", "error": ""}
    except Exception as exc:
        return {"success": False, "logs": traceback.format_exc(limit=3), "error": str(exc)}


def _run_generated_code(code: str, df: pd.DataFrame) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    try:
        exec(code, SAFE_GLOBALS, namespace)
        engineer_features = namespace.get("engineer_features")
        if engineer_features is None:
            raise ValueError("Generated code did not define engineer_features(input_df).")

        output_df = engineer_features(df)
        if not isinstance(output_df, pd.DataFrame):
            raise TypeError("engineer_features must return a pandas DataFrame.")

        test_result = _run_basic_tests(engineer_features)
        return {
            "success": test_result["success"],
            "error": "",
            "logs": f"Execution succeeded. Output shape: {output_df.shape}",
            "output_records": output_df.to_dict(orient="records"),
            "output_columns": output_df.columns.tolist(),
            "test_result": test_result,
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "logs": traceback.format_exc(limit=3),
            "output_records": [],
            "output_columns": [],
            "test_result": {"success": False, "logs": "Execution failed before tests.", "error": str(exc)},
        }


def execution_agent(state: AgentState) -> AgentState:
    logs = state.get("logs", [])
    input_df = pd.DataFrame(state.get("dataframe_records", []))
    result = _run_generated_code(state.get("generated_code", ""), input_df)

    next_retry_count = state.get("retry_count", 0)
    if result["success"]:
        logs.append("Execution Agent: Ran generated code successfully.")
    else:
        next_retry_count += 1
        logs.append(f"Execution Agent: Code failed with error: {result['error']}")

    return {**state, "execution_result": result, "test_result": result["test_result"], "retry_count": next_retry_count, "logs": logs}
