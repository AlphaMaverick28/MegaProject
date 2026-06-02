"""Feature engineering suggestion agent."""

from __future__ import annotations

from agents.llm_factory import get_chat_model
from utils.helpers import clean_name
from utils.parser import extract_json
from utils.prompts import FEATURE_PROMPT
from workflows.state import AgentState

try:
    from langchain.chains import LLMChain
    from langchain.prompts import PromptTemplate
except Exception:
    LLMChain = None
    PromptTemplate = None


def _fallback_features(state: AgentState) -> list[dict[str, object]]:
    profile = state.get("dataset_profile", {})
    columns = state.get("dataset_columns", [])
    numeric = profile.get("numeric_columns", [])
    categorical = profile.get("categorical_columns", [])
    date_cols = profile.get("datetime_like_columns", [])
    lower_columns = {col.lower(): col for col in columns}

    if {"loan_amount", "income", "credit_score", "defaulted"}.issubset(lower_columns):
        income_col = lower_columns["income"]
        loan_col = lower_columns["loan_amount"]
        credit_col = lower_columns["credit_score"]
        age_col = lower_columns.get("age")
        experience_col = lower_columns.get("years_experience")
        dependents_col = lower_columns.get("num_dependents")

        features: list[dict[str, object]] = [
            {
                "name": "income_filled",
                "description": "Median-filled income value so ML models do not receive missing income.",
                "source_columns": [income_col],
                "transformation": "fill_numeric_median",
            },
            {
                "name": "loan_amount_filled",
                "description": "Null-safe copy of loan amount with correct loan-specific naming.",
                "source_columns": [loan_col],
                "transformation": "fill_numeric_nulls",
            },
            {
                "name": "loan_amount_log",
                "description": "Log transformed loan amount to reduce the impact of very large loans.",
                "source_columns": [loan_col],
                "transformation": "log1p",
            },
            {
                "name": "loan_to_income_ratio",
                "description": "Loan burden compared to applicant income; higher values can indicate higher default risk.",
                "source_columns": [loan_col, income_col],
                "transformation": "safe_divide",
            },
            {
                "name": "credit_score_band",
                "description": "Groups credit score into simple risk bands for model-friendly numeric input.",
                "source_columns": [credit_col],
                "transformation": "credit_score_band",
            },
            {
                "name": "low_credit_score_flag",
                "description": "Flags applicants with credit score below 650.",
                "source_columns": [credit_col],
                "transformation": "less_than_650_flag",
            },
            {
                "name": "high_loan_amount_flag",
                "description": "Flags loans greater than the median loan amount in the dataset.",
                "source_columns": [loan_col],
                "transformation": "greater_than_median_flag",
            },
        ]

        if dependents_col:
            features.append(
                {
                    "name": "income_per_dependent",
                    "description": "Income adjusted by number of dependents to estimate family financial pressure.",
                    "source_columns": [income_col, dependents_col],
                    "transformation": "safe_divide_plus_one_denominator",
                }
            )

        if age_col and experience_col:
            features.append(
                {
                    "name": "experience_age_ratio",
                    "description": "Work experience compared with age as a simple stability indicator.",
                    "source_columns": [experience_col, age_col],
                    "transformation": "safe_divide",
                }
            )

        for col in ["education", "job_type", "marital_status", "region"]:
            if col in lower_columns:
                source_col = lower_columns[col]
                features.append(
                    {
                        "name": f"{clean_name(source_col)}_frequency",
                        "description": f"Frequency encoding for applicant profile column {source_col}.",
                        "source_columns": [source_col],
                        "transformation": "frequency_encode",
                    }
                )

        if "education" in lower_columns:
            features.append(
                {
                    "name": "education_filled",
                    "description": "Fills missing education values with Unknown.",
                    "source_columns": [lower_columns["education"]],
                    "transformation": "fill_categorical_unknown",
                }
            )

        return features

    amount_col = next((col for col in numeric if "amount" in col.lower() or "price" in col.lower()), None)
    qty_col = next((col for col in numeric if "qty" in col.lower() or "quantity" in col.lower()), None)
    id_col = next((col for col in columns if "customer" in col.lower() or "user" in col.lower()), None)

    features: list[dict[str, object]] = []

    if amount_col:
        features.append(
            {
                "name": "amount_filled",
                "description": f"Null-safe version of {amount_col}.",
                "source_columns": [amount_col],
                "transformation": "fill_numeric_nulls",
            }
        )
        features.append(
            {
                "name": "amount_log",
                "description": f"Log transformed {amount_col} to reduce skew.",
                "source_columns": [amount_col],
                "transformation": "log1p",
            }
        )

    if amount_col and qty_col:
        features.append(
            {
                "name": "amount_per_item",
                "description": "Average spend per purchased item.",
                "source_columns": [amount_col, qty_col],
                "transformation": "safe_divide",
            }
        )

    if id_col and amount_col:
        features.extend(
            [
                {
                    "name": "customer_total_spent",
                    "description": "Total spend per customer.",
                    "source_columns": [id_col, amount_col],
                    "transformation": "groupby_sum",
                },
                {
                    "name": "customer_avg_transaction",
                    "description": "Average transaction value per customer.",
                    "source_columns": [id_col, amount_col],
                    "transformation": "groupby_mean",
                },
                {
                    "name": "customer_transaction_count",
                    "description": "Number of records per customer.",
                    "source_columns": [id_col],
                    "transformation": "groupby_count",
                },
            ]
        )

    if date_cols:
        date_col = date_cols[0]
        features.extend(
            [
                {
                    "name": f"{clean_name(date_col)}_month",
                    "description": "Month extracted from date column.",
                    "source_columns": [date_col],
                    "transformation": "date_month",
                },
                {
                    "name": f"{clean_name(date_col)}_dayofweek",
                    "description": "Day of week extracted from date column.",
                    "source_columns": [date_col],
                    "transformation": "date_dayofweek",
                },
            ]
        )

    for col in categorical[:2]:
        features.append(
            {
                "name": f"{clean_name(col)}_frequency",
                "description": f"Frequency encoding for {col}.",
                "source_columns": [col],
                "transformation": "frequency_encode",
            }
        )

    if not features and numeric:
        for col in numeric[:3]:
            features.append(
                {
                    "name": f"{clean_name(col)}_filled",
                    "description": f"Null-safe copy of {col}.",
                    "source_columns": [col],
                    "transformation": "fill_numeric_nulls",
                }
            )

    return features[:10]


def feature_agent(state: AgentState) -> AgentState:
    logs = state.get("logs", [])
    fallback = _fallback_features(state)

    llm = get_chat_model()
    if llm and LLMChain and PromptTemplate:
        prompt = PromptTemplate.from_template(FEATURE_PROMPT)
        chain = LLMChain(llm=llm, prompt=prompt)
        response = chain.run(dataset_columns=state.get("dataset_columns", []), user_task=state.get("user_task", ""))
        features = extract_json(response, fallback)
    else:
        features = fallback

    logs.append(f"Feature Agent: Suggested {len(features)} feature ideas.")
    return {**state, "generated_features": features, "logs": logs}
