"""Tests for the LangGraph wiring, using tiny fake components.

No embedding model, FAISS index or Gemini call is needed: the fakes below stand in
for them, so these tests check the *graph logic* (routing, retry loop, memory) in
well under a second.
"""
import uuid

from langchain_core.messages import HumanMessage

from src.graph import build_graph
from src.models import Chunk
from src.query_rewriter import QueryRewriter, looks_like_followup

CHUNKS = [
    Chunk('a-0', 'ULIP Overview', 'ULIP connects 46 government systems through 142 APIs.', 'PIB'),
    Chunk('b-0', 'HPCL Integration', 'The HPCL API provides fuel-station and pricing data.', 'PIB'),
]


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def search(self, query, k):
        self.queries.append(query)
        return [{'chunk': c, 'score': 0.5} for c in CHUNKS][:k]


class FakeReranker:
    """Scores a chunk high only when the question mentions one of its words."""
    def __init__(self, good_words):
        self.good_words = good_words
        self.questions = []

    def rerank(self, question, candidates, top_k):
        self.questions.append(question)
        for c in candidates:
            hit = any(w in question.lower() for w in self.good_words)
            c['rerank_score'] = 5.0 if hit else -3.0
        return sorted(candidates, key=lambda c: -c['rerank_score'])[:top_k]


class FakeGenerator:
    def answer(self, question, results, history=None):
        return f'answer to: {question} [SOURCE 1]'


def make(good_words, max_rewrites=1, memory=True):
    retriever, reranker = FakeRetriever(), FakeReranker(good_words)
    graph = build_graph(retriever, reranker, FakeGenerator(), QueryRewriter(None),
                        checkpointer=None if memory else False, max_rewrites=max_rewrites)
    return graph, retriever, reranker


def ask(graph, question, thread_id=None):
    turn = {'messages': [HumanMessage(content=question)], 'question': question, 'top_k': 2,
            'standalone_question': '', 'search_query': '', 'query_history': [], 'rewrite_count': 0,
            'candidates': [], 'documents': [], 'best_score': None, 'is_relevant': False,
            'answer': '', 'refused': False}
    return graph.invoke(turn, {'configurable': {'thread_id': thread_id or str(uuid.uuid4())}})


def test_relevant_question_is_answered_without_rewriting():
    graph, retriever, _ = make(['ulip'])
    state = ask(graph, 'What is ULIP?')
    assert not state['refused']
    assert state['rewrite_count'] == 0
    assert retriever.queries == ['What is ULIP?']


def test_weak_evidence_rewrites_up_to_the_limit_then_refuses():
    graph, retriever, _ = make(['nothing-matches'], max_rewrites=2)
    state = ask(graph, 'Who won the 2026 FIFA World Cup?')
    assert state['refused']
    assert state['rewrite_count'] == 2
    assert len(retriever.queries) == 3          # first try + two retries


def test_retry_loop_can_be_switched_off():
    graph, retriever, _ = make(['nothing-matches'], max_rewrites=0)
    state = ask(graph, 'Who won the 2026 FIFA World Cup?')
    assert state['refused'] and state['rewrite_count'] == 0
    assert len(retriever.queries) == 1


def test_reranker_judges_the_question_not_the_rewritten_query():
    graph, _, reranker = make(['nothing-matches'], max_rewrites=1)
    ask(graph, 'What is the weather in Mumbai today?')
    assert set(reranker.questions) == {'What is the weather in Mumbai today?'}


def test_memory_resolves_follow_up_on_the_same_thread():
    graph, retriever, _ = make(['ulip'])
    thread = 'chat-1'
    ask(graph, 'What is ULIP?', thread)
    state = ask(graph, 'How many APIs does it have?', thread)
    # The follow-up alone does not mention ULIP; the contextualize node added it.
    assert 'ULIP' in retriever.queries[-1]
    assert not state['refused']
    assert len(state['messages']) == 4          # 2 user + 2 assistant messages


def test_a_new_thread_starts_with_no_memory():
    graph, _, _ = make(['ulip'])
    ask(graph, 'What is ULIP?', 'chat-1')
    state = ask(graph, 'How many APIs does it have?', 'chat-2')
    assert state['refused']                     # nothing to resolve "it" against
    assert len(state['messages']) == 2


def test_followup_detection():
    assert looks_like_followup('How many APIs does it have?')
    assert looks_like_followup('And the railways?')
    assert not looks_like_followup('What is the National Logistics Policy?')
