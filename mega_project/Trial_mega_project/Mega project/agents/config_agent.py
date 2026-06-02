"""YAML config generator agent."""

from __future__ import annotations

from agents.llm_factory import get_chat_model
from utils.parser import to_yaml
from utils.prompts import CONFIG_PROMPT
from workflows.state import AgentState

try:
    from langchain.chains import LLMChain
    from langchain.prompts import PromptTemplate
except Exception:
    LLMChain = None
    PromptTemplate = None


def config_agent(state: AgentState) -> AgentState:
    logs = state.get("logs", [])
    features = state.get("generated_features", [])

    fallback_config = {
        "project": "AI Multi-Agent Feature Engineering",
        "features": features,
        "execution": {
            "input": "uploaded_dataframe",
            "output": "engineered_dataframe",
            "library": "pandas",
        },
    }

    llm = get_chat_model()
    if llm and LLMChain and PromptTemplate:
        prompt = PromptTemplate.from_template(CONFIG_PROMPT)
        chain = LLMChain(llm=llm, prompt=prompt)
        config = chain.run(features=features)
    else:
        config = to_yaml(fallback_config)

    logs.append("Config Agent: Generated YAML configuration.")
    return {**state, "config": config, "logs": logs}
