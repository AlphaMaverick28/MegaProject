import pandas as pd


import numpy as np
import pandas as pd


def engineer_features(input_df):
    """Return a dataframe with generated ML feature columns."""
    df = input_df.copy()
    if df.empty:
        return df

    def filled_numeric(column_name, default_value=0):
        values = pd.to_numeric(df[column_name], errors='coerce')
        median_value = values.median()
        if pd.isna(median_value):
            median_value = default_value
        return values.fillna(median_value)

    def clean_division(numerator, denominator):
        result = numerator / denominator.replace(0, np.nan)
        return result.replace([np.inf, -np.inf], np.nan).fillna(0)

    target_column = 'unknown'
    for column_name in df.columns:
        if column_name == target_column:
            continue
        if pd.api.types.is_numeric_dtype(df[column_name]):
            df[column_name] = filled_numeric(column_name)
        else:
            df[column_name] = df[column_name].fillna('Unknown')

    if 'LastSubmissionDate' in df.columns:
        dates = pd.to_datetime(df['LastSubmissionDate'], errors='coerce')
        df['lastsubmissiondate_month'] = dates.dt.month.fillna(0).astype(int)

    if 'LastSubmissionDate' in df.columns:
        dates = pd.to_datetime(df['LastSubmissionDate'], errors='coerce')
        df['lastsubmissiondate_dayofweek'] = dates.dt.dayofweek.fillna(0).astype(int)

    if 'TeamName' in df.columns:
        frequencies = df['TeamName'].value_counts(normalize=True, dropna=False)
        df['teamname_frequency'] = df['TeamName'].map(frequencies).fillna(0).round(4)

    if 'TeamMemberUserNames' in df.columns:
        frequencies = df['TeamMemberUserNames'].value_counts(normalize=True, dropna=False)
        df['teammemberusernames_frequency'] = df['TeamMemberUserNames'].map(frequencies).fillna(0).round(4)

    return df



def test_engineer_features_handles_null_values():
    sample_df = pd.DataFrame({
        "customer_id": [1, 1, 2],
        "amount": [100, None, 50],
        "quantity": [2, 0, 1],
        "transaction_date": ["2026-01-01", None, "2026-01-03"],
        "category": ["A", "A", "B"],
    })
    output = engineer_features(sample_df)
    assert len(output) == len(sample_df)
    assert output.isna().sum().sum() == 0
    assert 'lastsubmissiondate_month' in output.columns


def test_engineer_features_handles_empty_dataset():
    empty_df = pd.DataFrame()
    output = engineer_features(empty_df)
    assert output.empty


def test_engineer_features_handles_invalid_numeric_values():
    sample_df = pd.DataFrame({
        "customer_id": [1, 2],
        "amount": ["bad", 25],
        "quantity": [1, "wrong"],
        "transaction_date": ["invalid", "2026-01-03"],
        "category": ["A", "B"],
    })
    output = engineer_features(sample_df)
    assert len(output) == 2
    assert isinstance(output, pd.DataFrame)
