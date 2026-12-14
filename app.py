import uuid

import streamlit as st

from src.config import MIN_RERANK_SCORE, TOP_K
from src.rag import RAGPipeline

st.set_page_config(page_title='Ask ULIP', page_icon='🚚', layout='wide')
st.title('🚚 Ask ULIP')
st.caption('RAG assistant over a curated public ULIP / logistics-policy corpus, '
           'running as a LangGraph graph with conversation memory')


@st.cache_resource
def load():
    # One pipeline (and one in-memory checkpointer) shared by every browser session.
    # Each session keeps its own conversation through its own thread_id.
    return RAGPipeline()


try:
    rag = load()
except Exception as e:
    st.error(str(e)); st.stop()

# Streamlit reruns this whole script on every interaction. st.session_state survives
# those reruns, so it holds this browser tab's thread_id and the chat shown on screen.
# The *graph's* memory lives in the checkpointer, keyed by the same thread_id.
if 'thread_id' not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat = []

with st.sidebar:
    st.header('Retrieval')
    k = st.slider('Top-k chunks', 2, 8, TOP_K)
    show_trace = st.toggle('Show graph trace', value=True)
    if st.button('New chat'):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat = []
        st.rerun()
    st.caption(f'Conversation id: `{st.session_state.thread_id[:8]}`')


def render_sources(state):
    with st.expander('Retrieved sources'):
        for i, d in enumerate(state['documents'], 1):
            c = d['chunk']
            st.markdown(f'**{i}. {c["title"]}**')
            st.caption(f'{c["source"]} · {c["date"]} · similarity {d["score"]:.3f} · rerank {d["rerank_score"]:.3f}')
            if c['url']: st.markdown(f'[Open public source]({c["url"]})')
            st.write(c['text'][:600] + ('...' if len(c['text']) > 600 else ''))


def render_trace(state):
    with st.expander('Graph trace'):
        st.markdown(f'- Search queries tried: {" → ".join(f"`{q}`" for q in state["query_history"])}')
        st.markdown(f'- Rewrites used: {state["rewrite_count"]}')
        best = state['best_score']
        st.markdown(f'- Best rerank score: {best:.2f} (gate is {MIN_RERANK_SCORE})' if best is not None else '- No documents')
        st.markdown(f'- Outcome: {"refused" if state["refused"] else "answered"}')


def render_turn(turn):
    with st.chat_message('user'): st.write(turn['question'])
    with st.chat_message('assistant'):
        st.markdown(turn['state']['answer'])
        if not turn['state']['refused']:
            render_sources(turn['state'])
        if show_trace:
            render_trace(turn['state'])


for turn in st.session_state.chat:
    render_turn(turn)

examples = ['What is ULIP?', 'How can a port automate vehicle entry using ULIP?',
            'Explain the relationship between ULIP, the National Logistics Policy and PM Gati Shakti.',
            'What are the roles of FASTag and Vahan in logistics?']
q = st.chat_input('Ask a question about ULIP or Indian logistics policy')
if not q and not st.session_state.chat:
    st.markdown('### Try a question')
    for e in examples: st.markdown(f'- {e}')
    st.caption('Follow-up questions work too, for example "How many APIs does it have?" after "What is ULIP?"')
elif q:
    with st.spinner('Retrieving, reranking and generating...'):
        state = rag.run(q, k, thread_id=st.session_state.thread_id)
    turn = {'question': q, 'state': state}
    st.session_state.chat.append(turn)
    render_turn(turn)
