"""The nodes of the Ask ULIP graph.

A node is just a Python function: it takes the current ``GraphState`` and returns a
dict containing only the keys it wants to change. The heavy lifting (FAISS search,
cross-encoder, Gemini) is done by the existing classes in ``src/``; the nodes only
decide what to call and what to write back into the state.

``make_nodes`` builds the node functions around the components you pass in. Passing
components in (instead of importing global models) means the tests can swap in tiny
fakes and run the whole graph in milliseconds, without loading any model.
"""
from dataclasses import asdict

from langchain_core.messages import AIMessage, HumanMessage

from ..config import MAX_REWRITES, MEMORY_MESSAGES, MIN_RERANK_SCORE, RERANK_CANDIDATES, TOP_K
from ..models import Chunk
from ..query_rewriter import looks_like_followup

REFUSAL = ('I do not have enough evidence in the indexed public ULIP corpus to answer that question. '
           'Please try a question about the documents shown in this demo.')


# ---- small helpers ----------------------------------------------------------------
def chunk_to_dict(result):
    """FAISS/reranker results hold Chunk objects; the state stores plain dicts."""
    out = dict(result)
    if isinstance(out.get('chunk'), Chunk):
        out['chunk'] = asdict(out['chunk'])
    return out


def dict_to_chunk(result):
    """The reverse, for code (Generator, Streamlit) that expects Chunk objects."""
    out = dict(result)
    if isinstance(out.get('chunk'), dict):
        out['chunk'] = Chunk(**out['chunk'])
    return out


def history_from_state(state, limit=MEMORY_MESSAGES):
    """Earlier turns as (role, text) tuples, excluding the current question.

    The current question is the last message, because the caller adds it as the
    turn's input. Everything before it is memory loaded by the checkpointer.
    """
    earlier = state.get('messages', [])[:-1][-limit:] if limit else []
    return [('user' if isinstance(m, HumanMessage) else 'assistant', m.content) for m in earlier]


# ---- the nodes --------------------------------------------------------------------
def make_nodes(retriever, reranker, generator, rewriter,
               min_score=MIN_RERANK_SCORE, max_rewrites=MAX_REWRITES,
               n_candidates=RERANK_CANDIDATES):

    def contextualize(state):
        """Node: turn a follow-up into a standalone search query using memory."""
        query = rewriter.contextualize(state['question'], history_from_state(state))
        return {'standalone_question': query, 'search_query': query, 'query_history': [query]}

    def retrieve(state):
        """Node: bi-encoder + FAISS. Cheap, wide net (recall)."""
        query = state.get('search_query') or state['question']
        candidates = [chunk_to_dict(c) for c in retriever.search(query, n_candidates)]
        if state.get('rewrite_count', 0) > 0:
            # On a retry, keep the earlier shortlist too. The pool only grows, so a
            # rewrite can find new evidence but can never lose evidence we already had.
            seen = {c['chunk']['chunk_id'] for c in candidates}
            candidates += [c for c in state.get('candidates', []) if c['chunk']['chunk_id'] not in seen]
        return {
            'search_query': query,
            'candidates': candidates,
            # Remember the first query too, so the rewrite node can avoid repeating it.
            'query_history': state.get('query_history') or [query],
        }

    def rerank(state):
        """Node: cross-encoder rescoring of the shortlist. Expensive, precise."""
        candidates = [dict_to_chunk(c) for c in state.get('candidates', [])]
        # Score against what the user actually asked, NOT the rewritten search query.
        # A rewrite is only a way to fetch different candidates; if the cross-encoder
        # judged chunks against the rewrite, an off-topic question could be "rewritten"
        # into something answerable and slip past the refusal gate.
        question = state.get('standalone_question') or state['question']
        top = reranker.rerank(question, candidates, state.get('top_k') or TOP_K)
        return {'documents': [chunk_to_dict(d) for d in top]}

    def grade(state):
        """Node: is the best chunk relevant enough to answer from?

        This is the refusal gate from the original pipeline, now an explicit step.
        It only *records* a verdict; the routing function below reads it and picks
        the next node.
        """
        docs = state.get('documents', [])
        best = docs[0]['rerank_score'] if docs else None
        return {'best_score': best, 'is_relevant': best is not None and best >= min_score}

    def rewrite(state):
        """Node: try a different search query, then loop back to retrieve."""
        tried = state.get('query_history', [])
        new_query = rewriter.rewrite(state['question'], history_from_state(state), tried)
        return {
            'search_query': new_query,
            'rewrite_count': state.get('rewrite_count', 0) + 1,
            'query_history': tried + [new_query],
        }

    def generate(state):
        """Node: grounded answer with [SOURCE n] citations."""
        docs = [dict_to_chunk(d) for d in state['documents']]
        answer = generator.answer(state['question'], docs, history_from_state(state))
        # Returning a message under "messages" appends it to memory (add_messages reducer).
        return {'answer': answer, 'refused': False, 'messages': [AIMessage(content=answer)]}

    def refuse(state):
        """Node: the evidence never got good enough, so say so instead of guessing."""
        return {'answer': REFUSAL, 'refused': True, 'messages': [AIMessage(content=REFUSAL)]}

    # ---- routing functions (used by conditional edges) ---------------------------
    def route_question(state):
        """START -> contextualize for follow-ups when there is history, else retrieve."""
        has_history = len(state.get('messages', [])) > 1
        if has_history and looks_like_followup(state['question']):
            return 'contextualize'
        return 'retrieve'

    def route_after_grade(state):
        """grade -> generate | rewrite | refuse."""
        if state.get('is_relevant'):
            return 'generate'
        if state.get('rewrite_count', 0) < max_rewrites:
            return 'rewrite'
        return 'refuse'

    return {
        'nodes': {
            'contextualize': contextualize, 'retrieve': retrieve, 'rerank': rerank,
            'grade': grade, 'rewrite': rewrite, 'generate': generate, 'refuse': refuse,
        },
        'route_question': route_question,
        'route_after_grade': route_after_grade,
    }
