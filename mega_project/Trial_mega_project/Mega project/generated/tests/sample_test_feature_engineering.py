import pandas as pd

from generated.code.sample_feature_engineering import engineer_features


def test_engineer_features_creates_customer_spend_features():
    sample_df = pd.DataFrame(
        {
            "income": [55000, None, 80000],
            "credit_score": [720, 640, 580],
            "loan_amount": [15000, 8000, 30000],
        }
    )
    output = engineer_features(sample_df)
    assert "income_filled" in output.columns
    assert "loan_to_income_ratio" in output.columns
    assert "credit_score_band" in output.columns
    assert output["income_filled"].isna().sum() == 0
    assert output.loc[0, "loan_to_income_ratio"] == 15000 / 55000
