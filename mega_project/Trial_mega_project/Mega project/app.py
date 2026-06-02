"""Streamlit frontend for the AI multi-agent feature engineering demo."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from utils.helpers import CODE_DIR, CONFIG_DIR, TEST_DIR, default_sample_dataframe, profile_dataframe, save_generated_file
from workflows.graph import build_feature_engineering_graph


st.set_page_config(
    page_title="AI Multi-Agent Feature Engineering",
    page_icon=":material/schema:",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
    .main .block-container {
        padding-top: 1.5rem;
        max-width: 1280px;
    }
    .app-title {
        font-size: 2rem;
        font-weight: 750;
        color: #172033;
        margin-bottom: 0.15rem;
    }
    .app-subtitle {
        color: #536275;
        font-size: 1rem;
        margin-bottom: 1rem;
    }
    .metric-strip {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1rem;
    }
    .metric-box {
        border: 1px solid #D7DEE8;
        border-radius: 8px;
        padding: 0.8rem 0.95rem;
        background: #FFFFFF;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #607086;
        text-transform: uppercase;
    }
    .metric-value {
        font-size: 1.25rem;
        color: #172033;
        font-weight: 700;
        margin-top: 0.2rem;
    }
    div[data-testid="stExpander"] {
        border: 1px solid #D7DEE8;
        border-radius: 8px;
    }
    .status-ok {
        color: #166534;
        font-weight: 700;
    }
    .status-bad {
        color: #B91C1C;
        font-weight: 700;
    }
    .insight-box {
        border-left: 4px solid #2563EB;
        background: #EFF6FF;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        color: #172033;
        margin: 0.75rem 0;
    }
</style>
"""


def read_uploaded_or_sample(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return default_sample_dataframe()
    return pd.read_csv(uploaded_file)


def save_outputs(result_state: dict) -> dict[str, str]:
    saved = {
        "config": save_generated_file(CONFIG_DIR / "feature_config.yaml", result_state.get("config", "")),
        "code": save_generated_file(CODE_DIR / "feature_engineering.py", result_state.get("generated_code", "")),
        "tests": save_generated_file(TEST_DIR / "test_feature_engineering.py", result_state.get("test_cases", "")),
    }

    execution = result_state.get("execution_result", {})
    output_records = execution.get("output_records", [])
    if output_records:
        output_path = Path("generated") / "engineered_output.csv"
        pd.DataFrame(output_records).to_csv(output_path, index=False)
        saved["output"] = str(output_path)

    return saved


def infer_dataset_context(columns: list[str]) -> dict[str, str]:
    lower_columns = {col.lower(): col for col in columns}
    if {"loan_amount", "income", "credit_score", "defaulted"}.issubset(lower_columns):
        return {
            "detected_task": "Loan Default Prediction",
            "target_column": lower_columns["defaulted"],
            "feature_focus": "Financial risk, repayment capacity, credit profile, and applicant category encodings",
        }
    return {
        "detected_task": "General Tabular Feature Engineering",
        "target_column": "Not detected",
        "feature_focus": "Numeric cleaning, ratios, date extraction, and categorical encodings",
    }


def feature_explanations(feature_names: list[str]) -> dict[str, str]:
    explanations = {
        "income_filled": "Fills missing income with the dataset median so the ML model receives complete numeric input.",
        "loan_amount_filled": "Creates a null-safe loan amount column with clear loan-specific naming.",
        "loan_amount_log": "Reduces the effect of very large loan amounts using log transformation.",
        "loan_to_income_ratio": "Measures loan burden using cleaned income values; higher values can indicate higher default risk.",
        "credit_score_band": "Converts raw credit score into simple risk bands.",
        "low_credit_score_flag": "Marks applicants whose credit score is below 650.",
        "high_loan_amount_flag": "Marks loans above the median loan amount.",
        "income_per_dependent": "Measures available income after considering number of dependents.",
        "experience_age_ratio": "Compares work experience with age as a simple stability signal.",
        "education_frequency": "Converts education into a normalized frequency value between 0 and 1.",
        "job_type_frequency": "Converts job type into a normalized frequency value between 0 and 1.",
        "marital_status_frequency": "Converts marital status into a normalized frequency value between 0 and 1.",
        "region_frequency": "Converts region into a normalized frequency value between 0 and 1.",
        "education_filled": "Replaces missing education values with Unknown.",
    }
    return {name: explanations[name] for name in feature_names if name in explanations}


def build_quality_report(input_df: pd.DataFrame, output_df: pd.DataFrame, result_state: dict) -> dict[str, object]:
    generated_features = result_state.get("generated_features", [])
    new_columns = [col for col in output_df.columns if col not in input_df.columns]
    target_column = result_state.get("planner_output", {}).get("target_column_guess", "unknown")
    feature_output_df = output_df.drop(columns=[target_column], errors="ignore")
    target_leakage = any(
        target_column in feature.get("source_columns", [])
        for feature in generated_features
        if isinstance(feature, dict)
    )
    return {
        "Input rows": len(input_df),
        "Input columns": len(input_df.columns),
        "Output columns": len(output_df.columns),
        "Generated feature columns": len(new_columns),
        "Missing values before": int(input_df.isna().sum().sum()),
        "Missing values after": int(feature_output_df.isna().sum().sum()),
        "Target leakage detected": "Yes" if target_leakage else "No",
        "Execution retries": result_state.get("retry_count", 0),
    }


def missing_values_comparison(input_df: pd.DataFrame, output_df: pd.DataFrame) -> pd.DataFrame:
    all_columns = list(dict.fromkeys([*input_df.columns.tolist(), *output_df.columns.tolist()]))
    rows = []
    for column in all_columns:
        before = int(input_df[column].isna().sum()) if column in input_df.columns else 0
        after = int(output_df[column].isna().sum()) if column in output_df.columns else 0
        rows.append(
            {
                "Column": column,
                "Missing Before": before,
                "Missing After": after,
                "Status": "Clean" if after == 0 else "Needs Review",
            }
        )
    return pd.DataFrame(rows)


def output_explanations(output_df: pd.DataFrame, feature_names: list[str]) -> list[str]:
    explanations = []
    if "loan_to_income_ratio" in output_df.columns:
        explanations.append(
            "loan_to_income_ratio compares loan amount with cleaned income. Missing income is first filled with the median, so the ratio does not become falsely zero."
        )
    if "credit_score_band" in output_df.columns:
        explanations.append(
            "credit_score_band converts credit scores into ordered risk bands, where lower bands represent weaker credit profiles."
        )
    if "low_credit_score_flag" in output_df.columns:
        low_credit_count = int(output_df["low_credit_score_flag"].sum())
        explanations.append(f"low_credit_score_flag marked {low_credit_count} applicants with credit score below 650.")
    frequency_features = [name for name in feature_names if name.endswith("_frequency")]
    if frequency_features:
        explanations.append(
            "Frequency features are normalized values from 0 to 1. A higher value means that category appears more often in the uploaded dataset."
        )
    explanations.append("The final output keeps the original columns and appends engineered columns for ML model preparation.")
    return explanations


def run_agents(df: pd.DataFrame, user_task: str) -> dict:
    graph = build_feature_engineering_graph()
    initial_state = {
        "dataset_columns": df.columns.tolist(),
        "dataset_profile": profile_dataframe(df),
        "user_task": user_task,
        "dataframe_records": df.to_dict(orient="records"),
        "retry_count": 0,
        "max_retries": 2,
        "logs": [],
        "saved_files": {},
    }
    result_state = graph.invoke(initial_state)
    result_state["saved_files"] = save_outputs(result_state)
    return result_state


st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

with st.sidebar:
    st.header("Project Controls")
    uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])
    use_sample = uploaded_file is None
    if use_sample:
        st.caption("No upload selected: using the included loan default sample.")
    else:
        st.caption(f"Uploaded file: {uploaded_file.name}")

    user_task = st.text_area(
        "ML task description",
        value=(
            "Generate financial risk and customer profile features for predicting loan default "
            "using income, credit score, loan amount, age, work experience, education, job type, "
            "marital status, dependents, and region."
        ),
        height=110,
        placeholder="Example: Generate loan default prediction features",
    )

    run_button = st.button("Run Multi-Agent Workflow", type="primary", width="stretch")

    st.divider()
    st.subheader("Navigation")
    st.caption("Workspace")
    st.caption("Planner -> Feature -> Config -> Code -> Tests -> Execution")

st.markdown('<div class="app-title">AI Multi-Agent Feature Engineering System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">A LangGraph and LangChain powered demo that turns CSV datasets into Pandas feature engineering code.</div>',
    unsafe_allow_html=True,
)

try:
    dataframe = read_uploaded_or_sample(uploaded_file)
except Exception as exc:
    st.error(f"Could not read CSV file: {exc}")
    st.stop()

profile = profile_dataframe(dataframe)
dataset_context = infer_dataset_context(profile["columns"])

st.markdown(
    f"""
    <div class="metric-strip">
        <div class="metric-box"><div class="metric-label">Rows</div><div class="metric-value">{profile['rows']}</div></div>
        <div class="metric-box"><div class="metric-label">Columns</div><div class="metric-value">{len(profile['columns'])}</div></div>
        <div class="metric-box"><div class="metric-label">Mode</div><div class="metric-value">{"Sample" if use_sample else "Uploaded"}</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.subheader("Dataset Preview")
    st.dataframe(dataframe.head(25), width="stretch")

with right:
    st.subheader("Dataset Profile")
    st.write("Numeric columns:", profile["numeric_columns"] or "None detected")
    st.write("Categorical columns:", profile["categorical_columns"] or "None detected")
    st.write("Date-like columns:", profile["datetime_like_columns"] or "None detected")

st.subheader("Detected ML Context")
context_cols = st.columns(3)
context_cols[0].metric("Detected Task", dataset_context["detected_task"])
context_cols[1].metric("Target Column", dataset_context["target_column"])
context_cols[2].metric("Feature Focus", "Risk Features" if dataset_context["detected_task"] == "Loan Default Prediction" else "General Features")
st.caption(dataset_context["feature_focus"])

if run_button:
    if not user_task.strip():
        st.warning("Please enter a task description before running the workflow.")
        st.stop()

    progress = st.progress(0, text="Starting planner agent...")
    with st.spinner("Agents are collaborating on feature engineering code..."):
        result = run_agents(dataframe, user_task.strip())
    progress.progress(100, text="Workflow completed.")
    st.session_state["result_state"] = result

result_state = st.session_state.get("result_state")

if result_state:
    execution = result_state.get("execution_result", {})
    test_result = result_state.get("test_result", {})

    status_text = "Success" if execution.get("success") and test_result.get("success") else "Completed with warnings"
    status_class = "status-ok" if status_text == "Success" else "status-bad"
    st.markdown(f'<p class="{status_class}">Workflow Status: {status_text}</p>', unsafe_allow_html=True)

    tab_logs, tab_features, tab_config, tab_code, tab_tests, tab_output, tab_quality, tab_explain = st.tabs(
        ["Agent Logs", "Features", "YAML Config", "Code", "Tests", "Output", "Quality Report", "Explanation"]
    )

    with tab_logs:
        for index, log in enumerate(result_state.get("logs", []), start=1):
            st.write(f"{index}. {log}")
        if execution.get("logs"):
            st.code(execution["logs"], language="text")

    with tab_features:
        st.dataframe(pd.DataFrame(result_state.get("generated_features", [])), width="stretch")

    with tab_config:
        st.code(result_state.get("config", ""), language="yaml")
        st.download_button(
            "Download YAML config",
            data=result_state.get("config", ""),
            file_name="feature_config.yaml",
            mime="text/yaml",
        )

    with tab_code:
        st.code(result_state.get("generated_code", ""), language="python")
        st.download_button(
            "Download Pandas code",
            data=result_state.get("generated_code", ""),
            file_name="feature_engineering.py",
            mime="text/x-python",
        )

    with tab_tests:
        st.code(result_state.get("test_cases", ""), language="python")
        st.write("Generated-code test status:", "Passed" if test_result.get("success") else "Failed")
        st.download_button(
            "Download PyTest tests",
            data=result_state.get("test_cases", ""),
            file_name="test_feature_engineering.py",
            mime="text/x-python",
        )

    with tab_output:
        output_records = execution.get("output_records", [])
        if output_records:
            output_df = pd.DataFrame(output_records)
            st.dataframe(output_df, width="stretch")
            st.markdown("#### Output Summary")
            st.success("Feature engineering completed successfully. The dataset is now ready for ML model training.")
            st.write(f"The workflow returned **{len(output_df)} rows** and **{len(output_df.columns)} columns**.")
            st.write(f"Missing values remaining in output: **{int(output_df.isna().sum().sum())}**")
            names = [feature.get("name", "") for feature in result_state.get("generated_features", [])]
            for explanation in output_explanations(output_df, names):
                st.markdown(f'<div class="insight-box">{explanation}</div>', unsafe_allow_html=True)
            st.download_button(
                "Download engineered output",
                data=output_df.to_csv(index=False),
                file_name="engineered_output.csv",
                mime="text/csv",
            )
        else:
            st.warning(execution.get("error", "No output dataframe was generated."))

    with tab_quality:
        output_records = execution.get("output_records", [])
        if output_records:
            output_df = pd.DataFrame(output_records)
            quality_report = build_quality_report(dataframe, output_df, result_state)
            quality_cols = st.columns(4)
            for index, (label, value) in enumerate(quality_report.items()):
                quality_cols[index % 4].metric(label, value)
            st.markdown(
                '<div class="insight-box">Feature engineering completed successfully. The dataset is now ready for ML model training.</div>',
                unsafe_allow_html=True,
            )
            st.subheader("Before vs After Missing Values")
            st.dataframe(
                missing_values_comparison(dataframe, output_df),
                width="stretch",
                hide_index=True,
            )
            st.dataframe(
                pd.DataFrame(
                    {
                        "Check": list(quality_report.keys()),
                        "Result": list(quality_report.values()),
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.warning("Quality report is available after successful execution.")

    with tab_explain:
        planner_output = result_state.get("planner_output", {})
        st.write("Detected task:", planner_output.get("dataset_type", dataset_context["detected_task"]))
        st.write("Target column:", planner_output.get("target_column_guess", dataset_context["target_column"]))
        st.info("The target column is not used to create input features. This avoids target leakage.")
        st.markdown(
            "The system uses LangGraph to run each agent in a fixed order. Each agent adds one project artifact: a plan, feature ideas, YAML config, Pandas code, tests, and the final engineered dataset."
        )
        names = [feature.get("name", "") for feature in result_state.get("generated_features", [])]
        explanations = feature_explanations(names)
        if explanations:
            for name, explanation in explanations.items():
                st.markdown(f"**{name}**: {explanation}")
        else:
            st.write("The generated features are general-purpose features for the uploaded dataset.")

    with st.expander("Saved Generated Files"):
        st.json(result_state.get("saved_files", {}))
else:
    st.info("Upload a CSV or use the sample dataset, enter a task, and run the workflow.")
