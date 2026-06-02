"""Planner agent."""

from __future__ import annotations

from agents.llm_factory import get_chat_model
from utils.parser import extract_json
from utils.prompts import PLANNER_PROMPT
from workflows.state import AgentState

try:
    from langchain.chains import LLMChain
    from langchain.prompts import PromptTemplate
except Exception:
    LLMChain = None
    PromptTemplate = None


def planner_agent(state: AgentState) -> AgentState:
    logs = state.get("logs", [])
    columns = state.get("dataset_columns", [])
    task = state.get("user_task", "")
    profile = state.get("dataset_profile", {})
    lower_columns = {col.lower(): col for col in columns}
    is_loan_default_dataset = {"loan_amount", "income", "credit_score", "defaulted"}.issubset(lower_columns)

    if is_loan_default_dataset:
        fallback_plan = {
            "objective": task or "Generate loan default prediction features.",
            "dataset_type": "Loan default prediction",
            "target_column_guess": lower_columns["defaulted"],
            "important_columns": [
                lower_columns["income"],
                lower_columns["credit_score"],
                lower_columns["loan_amount"],
                lower_columns.get("age", "age"),
                lower_columns.get("years_experience", "years_experience"),
                lower_columns.get("num_dependents", "num_dependents"),
            ],
            "agent_instructions": (
                "Create financial risk features without using the target column as an input. "
                "Prioritize loan burden, income stability, credit risk, family pressure, "
                "and categorical applicant profile encodings."
            ),
        }
    else:
        fallback_plan = {
            "objective": task or "Generate useful ML feature engineering columns.",
            "dataset_type": "General tabular ML dataset",
            "target_column_guess": "unknown",
            "important_columns": columns[:6],
            "agent_instructions": (
                "Analyze numeric, categorical, and date-like columns. Prefer clear customer "
                "aggregation and ratio features when suitable."
            ),
        }

    llm = get_chat_model()
    if llm and LLMChain and PromptTemplate:
        prompt = PromptTemplate.from_template(PLANNER_PROMPT)
        chain = LLMChain(llm=llm, prompt=prompt)
        response = chain.run(dataset_columns=columns, user_task=task)
        plan = extract_json(response, fallback_plan)
    else:
        plan = fallback_plan

    logs.append(f"Planner Agent: Detected {plan.get('dataset_type', 'dataset')} and created workflow plan.")
    return {**state, "planner_output": plan, "logs": logs, "dataset_profile": profile}
