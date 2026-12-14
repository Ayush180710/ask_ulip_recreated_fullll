"""Wires the nodes into a LangGraph ``StateGraph``.

The finished graph looks like this (run ``python scripts/show_graph.py`` to print it):

    START ──(follow-up?)──► contextualize ──┐
      │                                    ▼
      └──────(new question)──────────► retrieve ──► rerank ──► grade
                                           ▲                     │
                                           │        relevant ────┼──► generate ──► END
                                        rewrite ◄── weak, retries left
                                                    weak, no retries ──► refuse ──► END
"""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import make_nodes
from .state import GraphState


def build_graph(retriever, reranker, generator, rewriter, checkpointer=None, **node_options):
    """Return a compiled graph.

    checkpointer: where conversation state is saved between turns. ``InMemorySaver``
    keeps it in RAM (lost on restart). Pass ``False`` to build a graph with no memory,
    which the evaluation uses so every question is judged on its own.
    """
    parts = make_nodes(retriever, reranker, generator, rewriter, **node_options)
    graph = StateGraph(GraphState)

    # 1. Register every node under a name.
    for name, fn in parts['nodes'].items():
        graph.add_node(name, fn)

    # 2. Conditional entry: the routing function returns the name of the first node.
    graph.add_conditional_edges(START, parts['route_question'], ['contextualize', 'retrieve'])

    # 3. Plain edges: always go from A to B.
    graph.add_edge('contextualize', 'retrieve')
    graph.add_edge('retrieve', 'rerank')
    graph.add_edge('rerank', 'grade')

    # 4. The decision point after grading. The list names every node it may go to,
    #    which lets LangGraph validate the graph and draw it.
    graph.add_conditional_edges('grade', parts['route_after_grade'], ['generate', 'rewrite', 'refuse'])

    # 5. The retry loop: rewrite feeds a new query back into retrieve.
    graph.add_edge('rewrite', 'retrieve')

    # 6. Both endings.
    graph.add_edge('generate', END)
    graph.add_edge('refuse', END)

    if checkpointer is None:
        checkpointer = InMemorySaver()
    return graph.compile(checkpointer=checkpointer or None)
