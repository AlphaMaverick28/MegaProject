# AI Multi-Agent Feature Engineering System

A beginner-friendly college mega project inspired by the paper **"Towards Reliable ML Feature Engineering via Planning in Constrained-Topology of LLM Agents"**.

The system uses a constrained LangGraph workflow where multiple agents collaborate to generate feature suggestions, YAML configuration, Pandas feature engineering code, PyTest tests, and a transformed dataset from an uploaded CSV.

## Main Demo Use Case

The improved demo focuses on a **loan default prediction dataset**.

Input columns:

```text
age, income, education, job_type, years_experience, credit_score,
loan_amount, marital_status, num_dependents, region, defaulted
```

Target column:

```text
defaulted
```

Recommended ML task description:

```text
Generate financial risk and customer profile features for predicting loan default using income, credit score, loan amount, age, work experience, education, job type, marital status, dependents, and region.
```

## What The System Generates

- Median-filled numeric features such as `income_filled`.
- Correctly named loan features such as `loan_amount_filled` and `loan_amount_log`.
- Risk features such as `loan_to_income_ratio`, `credit_score_band`, `low_credit_score_flag`, and `high_loan_amount_flag`.
- Applicant pressure/stability features such as `income_per_dependent` and `experience_age_ratio`.
- Categorical frequency encodings for `education`, `job_type`, `marital_status`, and `region`.
- YAML feature configuration.
- Pandas feature engineering code.
- PyTest test cases.
- Final engineered output dataset.

The target column `defaulted` is detected but not used to generate input features. This helps avoid target leakage.

## Workflow

```text
START
  -> Planner Agent
  -> Feature Engineering Agent
  -> Config Generator Agent
  -> Code Generator Agent
  -> Test Generator Agent
  -> Execution Agent
  -> END
```

If generated code or basic tests fail, LangGraph routes the workflow back to the Code Generator Agent until the retry limit is reached.

## Project Structure

```text
project/
|-- app.py
|-- agents/
|   |-- planner_agent.py
|   |-- feature_agent.py
|   |-- config_agent.py
|   |-- code_agent.py
|   |-- test_agent.py
|   |-- execution_agent.py
|   `-- llm_factory.py
|-- workflows/
|   |-- graph.py
|   `-- state.py
|-- utils/
|   |-- prompts.py
|   |-- parser.py
|   `-- helpers.py
|-- generated/
|   |-- configs/
|   |-- code/
|   `-- tests/
|-- sample_data/
|   |-- customer_transactions.csv
|   `-- loan_default_sample.csv
|-- requirements.txt
`-- README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the app:

```bash
python -m streamlit run app.py --server.port 8503
```

Open:

```text
http://localhost:8503
```

## Optional LLM Setup

The app works without an API key using rule-based fallback agents. To use an LLM, configure one provider.

For Gemini:

```bash
set LLM_PROVIDER=gemini
set GOOGLE_API_KEY=your_key_here
python -m streamlit run app.py --server.port 8503
```

For OpenAI:

```bash
set LLM_PROVIDER=openai
set OPENAI_API_KEY=your_key_here
python -m streamlit run app.py --server.port 8503
```

## Presentation Explanation

This project demonstrates how multiple agents can divide a machine learning preprocessing task:

- The Planner Agent detects the dataset type and target column.
- The Feature Agent suggests domain-specific feature ideas.
- The Config Agent converts feature ideas into YAML.
- The Code Agent generates executable Pandas code.
- The Test Agent generates PyTest tests.
- The Execution Agent runs the code and returns the final dataframe.

Because the demo uses fallback agents, it works without an API key. LangChain and prompt templates are still included so the same architecture can later use Gemini or OpenAI.

## Verification

Run:

```bash
python -m pytest -q
```

Expected result:

```text
3 passed
```
