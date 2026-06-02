"""LangGraph workflow for the multi-agent feature engineering system."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agents.code_agent import code_agent
from agents.config_agent import config_agent
from agents.execution_agent import execution_agent
from agents.feature_agent import feature_agent
from agents.planner_agent import planner_agent
from agents.test_agent import test_agent
from workflows.state import AgentState


def should_retry_or_end(state: AgentState) -> str:
    execution_result = state.get("execution_result", {})
    test_result = state.get("test_result", {})
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)

    code_ok = bool(execution_result.get("success"))
    tests_ok = bool(test_result.get("success", True))

    if code_ok and tests_ok:
        return "end"
    if retry_count >= max_retries:
        return "end"
    return "retry"


def build_feature_engineering_graph():
    graph = StateGraph(AgentState)

    graph.add_node("planner_agent", planner_agent)
    graph.add_node("feature_agent", feature_agent)
    graph.add_node("config_agent", config_agent)
    graph.add_node("code_generator_agent", code_agent)
    graph.add_node("test_generator_agent", test_agent)
    graph.add_node("execution_agent", execution_agent)

    graph.add_edge(START, "planner_agent")
    graph.add_edge("planner_agent", "feature_agent")
    graph.add_edge("feature_agent", "config_agent")
    graph.add_edge("config_agent", "code_generator_agent")
    graph.add_edge("code_generator_agent", "test_generator_agent")
    graph.add_edge("test_generator_agent", "execution_agent")
    graph.add_conditional_edges(
        "execution_agent",
        should_retry_or_end,
        {
            "retry": "code_generator_agent",
            "end": END,
        },
    )

    return graph.compile()


def workflow_diagram_dot() -> str:
    return """
digraph {
    rankdir=TB;
    node [shape=box, style="rounded,filled", color="#334155", fillcolor="#F8FAFC", fontname="Arial"];
    edge [color="#64748B", fontname="Arial"];

    START [shape=oval, fillcolor="#DCFCE7"];
    END [shape=oval, fillcolor="#FEE2E2"];
    Planner [label="Planner Agent"];
    Feature [label="Feature Agent"];
    Config [label="Config Agent"];
    Code [label="Code Generator Agent"];
    Test [label="Test Generator Agent"];
    Execute [label="Execution Agent"];

    START -> Planner -> Feature -> Config -> Code -> Test -> Execute -> END;
    Execute -> Code [label="code/tests fail + retries left", color="#EA580C"];
}
"""
