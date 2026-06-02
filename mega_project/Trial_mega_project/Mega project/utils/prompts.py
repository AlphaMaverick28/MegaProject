"""Prompt templates used by the agent modules.

The app can run without an API key, but these prompts keep the LangChain
integration clear and easy to extend for demos with Gemini or OpenAI.
"""

PLANNER_PROMPT = """
You are a planner agent for an ML feature engineering workflow.

Dataset columns:
{dataset_columns}

User task:
{user_task}

Create a short plan for the next agents. Return concise JSON with:
- objective
- target_column_guess
- important_columns
- agent_instructions
"""

FEATURE_PROMPT = """
Suggest useful Pandas feature engineering ideas for this dataset.

Columns:
{dataset_columns}

Task:
{user_task}

Return JSON list. Each item must have name, description, source_columns, and transformation.
"""

CONFIG_PROMPT = """
Convert these feature ideas into a YAML feature engineering config:

{features}

Return YAML only.
"""

CODE_PROMPT = """
Generate beginner-friendly Pandas feature engineering code for:

Task:
{user_task}

Columns:
{dataset_columns}

Features:
{features}

YAML config:
{config}

Rules:
- Create a function engineer_features(input_df)
- Do not read files
- Return a dataframe
- Handle null values
- Keep code simple
"""

TEST_PROMPT = """
Generate PyTest tests for the engineer_features(input_df) function.

Features:
{features}

Generated code:
{generated_code}

Test null values, empty datasets, invalid values, and feature correctness.
"""
