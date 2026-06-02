"""PyTest generator agent."""

from __future__ import annotations

from workflows.state import AgentState

# Prevent PyTest from collecting this agent module as a test file.
__test__ = False


def test_agent(state: AgentState) -> AgentState:
    logs = state.get("logs", [])
    code = state.get("generated_code", "")
    feature_names = [feature.get("name") for feature in state.get("generated_features", [])]
    is_loan_workflow = "loan_to_income_ratio" in feature_names

    if is_loan_workflow:
        tests = f'''import pandas as pd


{code}


def test_engineer_features_creates_loan_default_features():
    sample_df = pd.DataFrame({{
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
        "defaulted": [0, None, 1],
    }})
    output = engineer_features(sample_df)
    assert len(output) == len(sample_df)
    assert "income_filled" in output.columns
    assert "loan_to_income_ratio" in output.columns
    assert "credit_score_band" in output.columns
    assert "region_frequency" in output.columns
    assert output["income_filled"].isna().sum() == 0
    assert output.loc[0, "loan_to_income_ratio"] == 15000 / 55000
    assert output.loc[1, "loan_to_income_ratio"] == 8000 / 67500
    assert output["defaulted"].isna().sum() == 1
    assert output.drop(columns=["defaulted"]).isna().sum().sum() == 0


def test_engineer_features_handles_empty_dataset():
    empty_df = pd.DataFrame()
    output = engineer_features(empty_df)
    assert output.empty


def test_engineer_features_handles_invalid_loan_values():
    sample_df = pd.DataFrame({{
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
        "defaulted": [None, 0],
    }})
    output = engineer_features(sample_df)
    assert len(output) == 2
    assert isinstance(output, pd.DataFrame)
    assert output["loan_to_income_ratio"].isna().sum() == 0
    assert output["defaulted"].isna().sum() == 1
    assert output.drop(columns=["defaulted"]).isna().sum().sum() == 0
'''
    else:
        first_feature = next((name for name in feature_names if name), None)
        expected_feature_check = (
            f"    assert {first_feature!r} in output.columns\n"
            if first_feature
            else "    assert len(output) == len(sample_df)\n"
        )

        tests = f'''import pandas as pd


{code}


def test_engineer_features_handles_null_values():
    sample_df = pd.DataFrame({{
        "customer_id": [1, 1, 2],
        "amount": [100, None, 50],
        "quantity": [2, 0, 1],
        "transaction_date": ["2026-01-01", None, "2026-01-03"],
        "category": ["A", "A", "B"],
    }})
    output = engineer_features(sample_df)
    assert len(output) == len(sample_df)
    assert output.isna().sum().sum() == 0
{expected_feature_check.rstrip()}


def test_engineer_features_handles_empty_dataset():
    empty_df = pd.DataFrame()
    output = engineer_features(empty_df)
    assert output.empty


def test_engineer_features_handles_invalid_numeric_values():
    sample_df = pd.DataFrame({{
        "customer_id": [1, 2],
        "amount": ["bad", 25],
        "quantity": [1, "wrong"],
        "transaction_date": ["invalid", "2026-01-03"],
        "category": ["A", "B"],
    }})
    output = engineer_features(sample_df)
    assert len(output) == 2
    assert isinstance(output, pd.DataFrame)
'''

    logs.append("Test Generator Agent: Generated PyTest unit tests.")
    return {**state, "test_cases": tests, "logs": logs}

