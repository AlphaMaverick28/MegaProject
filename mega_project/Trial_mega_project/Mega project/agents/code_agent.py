"""Pandas code generator agent."""

from __future__ import annotations

import textwrap

from workflows.state import AgentState


def _build_code(features: list[dict[str, object]], target_column: str = "") -> str:
    lines = [
        "import numpy as np",
        "import pandas as pd",
        "",
        "",
        "def engineer_features(input_df):",
        "    \"\"\"Return a dataframe with generated ML feature columns.\"\"\"",
        "    df = input_df.copy()",
        "    if df.empty:",
        "        return df",
        "",
        "    def filled_numeric(column_name, default_value=0):",
        "        values = pd.to_numeric(df[column_name], errors='coerce')",
        "        median_value = values.median()",
        "        if pd.isna(median_value):",
        "            median_value = default_value",
        "        return values.fillna(median_value)",
        "",
        "    def clean_division(numerator, denominator):",
        "        result = numerator / denominator.replace(0, np.nan)",
        "        return result.replace([np.inf, -np.inf], np.nan).fillna(0)",
        "",
        f"    target_column = {target_column!r}",
        "    for column_name in df.columns:",
        "        if column_name == target_column:",
        "            continue",
        "        if pd.api.types.is_numeric_dtype(df[column_name]):",
        "            df[column_name] = filled_numeric(column_name)",
        "        else:",
        "            df[column_name] = df[column_name].fillna('Unknown')",
        "",
    ]

    for feature in features:
        name = str(feature.get("name", "generated_feature"))
        sources = [str(col) for col in feature.get("source_columns", [])]
        transform = str(feature.get("transformation", "copy"))

        if transform == "fill_numeric_nulls" and sources:
            col = sources[0]
            lines.extend(
                [
                    f"    if {col!r} in df.columns:",
                    f"        df[{name!r}] = filled_numeric({col!r})",
                    "",
                ]
            )
        elif transform == "fill_numeric_median" and sources:
            col = sources[0]
            lines.extend(
                [
                    f"    if {col!r} in df.columns:",
                    f"        df[{name!r}] = filled_numeric({col!r})",
                    "",
                ]
            )
        elif transform == "fill_categorical_unknown" and sources:
            col = sources[0]
            lines.extend(
                [
                    f"    if {col!r} in df.columns:",
                    f"        df[{name!r}] = df[{col!r}].fillna('Unknown').astype(str)",
                    "",
                ]
            )
        elif transform == "log1p" and sources:
            col = sources[0]
            lines.extend(
                [
                    f"    if {col!r} in df.columns:",
                    f"        values = filled_numeric({col!r}).clip(lower=0)",
                    f"        df[{name!r}] = np.log1p(values)",
                    "",
                ]
            )
        elif transform == "safe_divide_plus_one_denominator" and len(sources) >= 2:
            numerator, denominator = sources[:2]
            lines.extend(
                [
                    f"    if {numerator!r} in df.columns and {denominator!r} in df.columns:",
                    f"        num = filled_numeric({numerator!r})",
                    f"        den = filled_numeric({denominator!r}) + 1",
                    f"        df[{name!r}] = (num / den).replace([np.inf, -np.inf], np.nan).fillna(0)",
                    "",
                ]
            )
        elif transform == "credit_score_band" and sources:
            col = sources[0]
            lines.extend(
                [
                    f"    if {col!r} in df.columns:",
                    f"        score = filled_numeric({col!r})",
                    "        df['credit_score_band'] = pd.cut(",
                    "            score,",
                    "            bins=[-1, 579, 669, 739, 799, np.inf],",
                    "            labels=False,",
                    "        ).fillna(0).astype(int)",
                    "",
                ]
            )
        elif transform == "less_than_650_flag" and sources:
            col = sources[0]
            lines.extend(
                [
                    f"    if {col!r} in df.columns:",
                    f"        values = filled_numeric({col!r})",
                    f"        df[{name!r}] = (values < 650).astype(int)",
                    "",
                ]
            )
        elif transform == "greater_than_median_flag" and sources:
            col = sources[0]
            lines.extend(
                [
                    f"    if {col!r} in df.columns:",
                    f"        values = filled_numeric({col!r})",
                    "        median_value = values.median()",
                    f"        df[{name!r}] = (values > median_value).astype(int)",
                    "",
                ]
            )
        elif transform == "safe_divide" and len(sources) >= 2:
            numerator, denominator = sources[:2]
            lines.extend(
                [
                    f"    if {numerator!r} in df.columns and {denominator!r} in df.columns:",
                    f"        num = filled_numeric({numerator!r})",
                    f"        den = filled_numeric({denominator!r})",
                    f"        df[{name!r}] = clean_division(num, den)",
                    "",
                ]
            )
        elif transform in {"groupby_sum", "groupby_mean"} and len(sources) >= 2:
            group_col, value_col = sources[:2]
            method = "sum" if transform == "groupby_sum" else "mean"
            lines.extend(
                [
                    f"    if {group_col!r} in df.columns and {value_col!r} in df.columns:",
                    f"        value = filled_numeric({value_col!r})",
                    f"        temp = df.assign(_value_for_feature=value)",
                    f"        mapping = temp.groupby({group_col!r})['_value_for_feature'].transform({method!r})",
                    f"        df[{name!r}] = mapping.fillna(0)",
                    "",
                ]
            )
        elif transform == "groupby_count" and sources:
            group_col = sources[0]
            lines.extend(
                [
                    f"    if {group_col!r} in df.columns:",
                    f"        df[{name!r}] = df.groupby({group_col!r})[{group_col!r}].transform('count').fillna(0)",
                    "",
                ]
            )
        elif transform in {"date_month", "date_dayofweek"} and sources:
            col = sources[0]
            accessor = "month" if transform == "date_month" else "dayofweek"
            lines.extend(
                [
                    f"    if {col!r} in df.columns:",
                    f"        dates = pd.to_datetime(df[{col!r}], errors='coerce')",
                    f"        df[{name!r}] = dates.dt.{accessor}.fillna(0).astype(int)",
                    "",
                ]
            )
        elif transform == "frequency_encode" and sources:
            col = sources[0]
            lines.extend(
                [
                    f"    if {col!r} in df.columns:",
                    f"        frequencies = df[{col!r}].value_counts(normalize=True, dropna=False)",
                    f"        df[{name!r}] = df[{col!r}].map(frequencies).fillna(0).round(4)",
                    "",
                ]
            )

    lines.extend(["    return df", ""])
    return "\n".join(lines)


def _repair_code(previous_code: str) -> str:
    if "def engineer_features" not in previous_code:
        return _build_code([])
    return previous_code


def code_agent(state: AgentState) -> AgentState:
    logs = state.get("logs", [])
    retry_count = state.get("retry_count", 0)

    if retry_count > 0 and state.get("generated_code"):
        code = _repair_code(state["generated_code"])
        logs.append(f"Code Generator Agent: Retried code generation (attempt {retry_count + 1}).")
    else:
        target_column = state.get("planner_output", {}).get("target_column_guess", "")
        code = _build_code(state.get("generated_features", []), target_column)
        logs.append("Code Generator Agent: Generated Pandas feature engineering code.")

    return {**state, "generated_code": textwrap.dedent(code).strip() + "\n", "logs": logs}
