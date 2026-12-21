"""Public entry point for the Ask ULIP pipeline, now backed by a LangGraph graph.

``RAGPipeline`` keeps the same ``retrieve`` and ``ask`` methods as before, so the
Streamlit app and the evaluation script did not have to change their calls. Under the
hood ``ask`` now runs the graph defined in ``src/graph/``.
"""
import uuid

from langchain_core.messages import HumanMessage

from .config import INDEX_FILE, METADATA_FILE, TOP_K, RERANK_CANDIDATES
from .graph import build_graph
from .graph.nodes import dict_to_chunk
from .index_store import VectorIndex
from .llm import Generator
from .query_rewriter import QueryRewriter
from .reranker import Reranker


class RAGPipeline:
    def __init__(self, memory=True, **graph_options):
        if not INDEX_FILE.exists() or not METADATA_FILE.exists():
            raise FileNotFoundError('Prebuilt index is missing. Run python scripts/build_index.py')
        self.retriever = VectorIndex(INDEX_FILE, METADATA_FILE)
        self.reranker = Reranker()
        self.generator = Generator()
        # Share the one Gemini client (or None, offline) with the rewriter.
        self.rewriter = QueryRewriter(self.generator.client)
        self.graph = build_graph(
            self.retriever, self.reranker, self.generator, self.rewriter,
            # memory=False compiles the graph without a checkpointer: no chat history.
            checkpointer=None if memory else False,
            **graph_options,
        )
        self.memory = memory

    def retrieve(self, question, top_k=TOP_K):
        """Single-shot retrieve + rerank, outside the graph. Kept for quick experiments."""
        candidates = self.retriever.search(question, RERANK_CANDIDATES)
        return self.reranker.rerank(question, candidates, top_k)

    def run(self, question, top_k=TOP_K, thread_id=None):
        """Run one turn through the graph and return the full final state.

        thread_id picks the conversation. Same id = same memory; a new id = a fresh
        chat. LangGraph's checkpointer stores one state history per thread_id.
        """
        turn_input = {
            # The new user message is *appended* to memory by the add_messages reducer.
            'messages': [HumanMessage(content=question)],
            'question': question,
            'top_k': top_k,
            # Reset the per-turn working values. Without this, the checkpointer would
            # hand the previous turn's rewrite_count etc. to this turn.
            'standalone_question': '', 'search_query': '', 'query_history': [], 'rewrite_count': 0,
            'candidates': [], 'documents': [], 'best_score': None,
            'is_relevant': False, 'answer': '', 'refused': False,
        }
        config = {'configurable': {'thread_id': thread_id or str(uuid.uuid4())}}
        return self.graph.invoke(turn_input, config)

    def forget(self, thread_id):
        """Delete one chat's saved memory. Without this, abandoned chats stay in RAM until restart."""
        if self.memory:
            self.graph.checkpointer.delete_thread(thread_id)

    def ask(self, question, top_k=TOP_K, thread_id=None):
        """Same contract as the original pipeline: (answer, results)."""
        state = self.run(question, top_k, thread_id)
        if state['refused']:
            return state['answer'], []
        return state['answer'], [dict_to_chunk(d) for d in state['documents']]
