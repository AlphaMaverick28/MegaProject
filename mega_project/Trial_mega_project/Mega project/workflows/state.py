"""Shared LangGraph state definition."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    dataset_columns: list[str]
    dataset_profile: dict[str, Any]
    user_task: str
    dataframe_records: list[dict[str, Any]]
    planner_output: dict[str, Any]
    generated_features: list[dict[str, Any]]
    config: str
    generated_code: str
    test_cases: str
    execution_result: dict[str, Any]
    test_result: dict[str, Any]
    retry_count: int
    max_retries: int
    logs: list[str]
    saved_files: dict[str, str]
