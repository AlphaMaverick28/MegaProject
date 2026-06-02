import numpy as np
import pandas as pd


def engineer_features(input_df):
    """Return a dataframe with generated ML feature columns."""
    df = input_df.copy()
    if df.empty:
        return df

    if "income" in df.columns:
        values = pd.to_numeric(df["income"], errors="coerce")
        median_value = values.median()
        if pd.isna(median_value):
            median_value = 0
        df["income_filled"] = values.fillna(median_value)

    if "loan_amount" in df.columns:
        df["loan_amount_filled"] = pd.to_numeric(df["loan_amount"], errors="coerce").fillna(0)

    if "loan_amount" in df.columns:
        values = pd.to_numeric(df["loan_amount"], errors="coerce").fillna(0).clip(lower=0)
        df["loan_amount_log"] = np.log1p(values)

    if "loan_amount" in df.columns and "income" in df.columns:
        num = pd.to_numeric(df["loan_amount"], errors="coerce").fillna(0)
        den = pd.to_numeric(df["income"], errors="coerce").replace(0, np.nan)
        df["loan_to_income_ratio"] = (num / den).replace([np.inf, -np.inf], np.nan).fillna(0)

    if "credit_score" in df.columns:
        score = pd.to_numeric(df["credit_score"], errors="coerce").fillna(0)
        df["credit_score_band"] = pd.cut(
            score,
            bins=[-1, 579, 669, 739, 799, np.inf],
            labels=False,
        ).fillna(0).astype(int)

    if "credit_score" in df.columns:
        values = pd.to_numeric(df["credit_score"], errors="coerce").fillna(0)
        df["low_credit_score_flag"] = (values < 650).astype(int)

    if "loan_amount" in df.columns:
        values = pd.to_numeric(df["loan_amount"], errors="coerce").fillna(0)
        median_value = values.median()
        if pd.isna(median_value):
            median_value = 0
        df["high_loan_amount_flag"] = (values > median_value).astype(int)

    return df
