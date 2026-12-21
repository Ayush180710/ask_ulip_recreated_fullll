"""The shared state that flows through the Ask ULIP graph.

In LangGraph every node receives the current state and returns a *partial update*
(a dict with only the keys it changed). LangGraph merges that update into the state
before calling the next node. Declaring the state as a TypedDict documents exactly
which keys exist and what type each one holds.

Everything stored here must be serialisable, because the checkpointer saves a copy
of the state after every step. That is why retrieved chunks are kept as plain dicts
(see ``chunk_to_dict`` in nodes.py) instead of ``Chunk`` dataclass objects.
"""
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class RetrievedDoc(TypedDict, total=False):
    """One retrieved chunk plus the scores the two retrieval stages gave it."""
    chunk: dict            # Chunk fields: chunk_id, title, text, source, url, date
    score: float           # bi-encoder cosine similarity from FAISS (0 to 1)
    rerank_score: float    # cross-encoder logit (unbounded, ~-11 to ~10 here)


class GraphState(TypedDict, total=False):
    # --- Conversation memory -------------------------------------------------
    # ``add_messages`` is a *reducer*: when a node returns {"messages": [msg]},
    # LangGraph appends msg to the existing list instead of replacing it. Combined
    # with a checkpointer, this list survives between turns of the same chat thread,
    # which is what gives the bot memory.
    messages: Annotated[list[AnyMessage], add_messages]

    # --- Per-turn inputs -----------------------------------------------------
    question: str          # what the user typed this turn, unchanged
    top_k: int             # how many chunks to keep after reranking

    # --- Working values, overwritten by nodes as the turn progresses ----------
    standalone_question: str  # the question with follow-up references resolved;
                              # the reranker and the gate judge relevance against this
    search_query: str      # the text actually sent to the retriever (may be a rewrite)
    candidates: list[RetrievedDoc]   # wide FAISS shortlist (RERANK_CANDIDATES)
    documents: list[RetrievedDoc]    # reranked top_k chunks
    best_score: Optional[float]      # highest rerank score this attempt
    is_relevant: bool                # did the grade node let us answer?
    rewrite_count: int               # retries used so far this turn
    query_history: list[str]         # every search_query tried this turn (for debugging)

    # --- Output ----------------------------------------------------------------
    answer: str
    refused: bool
