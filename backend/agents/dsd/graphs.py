"""Construct the independent DSD LangGraph with a resumable human review gate."""

from langgraph.graph import START, END, StateGraph

from .nodes import (
    DSDInput, DSDNodes, DSDState, route,
    route_after_validator, route_after_semantic, route_after_review,
)
from .worker import DSDWorker, default_llm_factory


def build_graph(tools, llm_factory=default_llm_factory, *, checkpointer):
    worker = DSDWorker(tools, llm_factory=llm_factory)
    nodes = DSDNodes(worker)
    builder = StateGraph(DSDState, input_schema=DSDInput)

    builder.add_node("orchestrator", nodes.orchestrator)
    builder.add_node("retriever_agent", nodes.retriever_agent)
    builder.add_node("generator_agent", nodes.generator_agent)
    builder.add_node("validator_agent", nodes.validator_agent)
    builder.add_node("semantic_validator_agent", nodes.semantic_validator_agent)
    builder.add_node("prepare_review", nodes.prepare_review)
    builder.add_node("human_review", nodes.human_review)

    builder.add_edge(START, "orchestrator")
    for source, destination in [
        ("orchestrator", "retriever_agent"),
        ("retriever_agent", "generator_agent"),
        ("generator_agent", "validator_agent"),
    ]:
        builder.add_conditional_edges(source, route, {"continue": destination, "stop": END})
    builder.add_conditional_edges(
        "validator_agent", route_after_validator,
        {"semantic": "semantic_validator_agent", "review": "prepare_review", "stop": END},
    )
    builder.add_conditional_edges(
        "semantic_validator_agent", route_after_semantic,
        {"review": "prepare_review", "stop": END},
    )
    builder.add_edge("prepare_review", "human_review")
    builder.add_conditional_edges(
        "human_review", route_after_review,
        {"revise": "retriever_agent", "stop": END},
    )
    return builder.compile(checkpointer=checkpointer)
