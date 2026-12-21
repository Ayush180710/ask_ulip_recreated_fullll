import base64
import logging
import re
import uuid
from pathlib import Path

import streamlit as st

from src import config
from src.config import MIN_RERANK_SCORE, TOP_K
from src.limits import MAX_QUESTION_CHARS, PRIVACY_NOTE, UsageLimiter, limit_message
from src.rag import RAGPipeline

log = logging.getLogger(__name__)

st.set_page_config(page_title='Ask ULIP', layout='wide', initial_sidebar_state='collapsed')

STATIC = Path(__file__).parent / 'static'


def page_style():
    """static/style.css with each url(art:NAME) replaced by the drawing itself.

    The drawings travel inside the CSS because Streamlit does not serve .svg files as images.
    """
    def drawing(match):
        data = base64.b64encode((STATIC / match.group(1)).read_bytes()).decode()
        return f'url("data:image/svg+xml;base64,{data}")'
    return re.sub(r'url\(art:([a-z]+\.svg)\)', drawing, (STATIC / 'style.css').read_text())


# The text in this HTML is fixed: nothing a visitor types goes into it.
st.markdown(f'<style>{page_style()}</style>', unsafe_allow_html=True)


def show_masthead(compact):
    """The big title and intro at first. Once a chat has started, a smaller title and one line."""
    if compact:
        html = ('<h1 class="ulip-plate ulip-small">ASK ULIP</h1>'
                '<p class="ulip-note">An independent student project. Not an official government service.</p>')
    else:
        html = ('<h1 class="ulip-plate">ASK ULIP</h1>'
                '<p class="ulip-lead">Ask about India\'s Unified Logistics Interface Platform (ULIP) and '
                'logistics policy. Answers come from 16 public documents, and the sources are shown.</p>')
    with st.container(key='masthead'):
        st.markdown(html, unsafe_allow_html=True)


@st.cache_resource(show_spinner='Starting up. The first start can take a minute.')
def load():
    # One pipeline (and one in-memory checkpointer) shared by every browser session.
    # Each session keeps its own conversation through its own thread_id.
    return RAGPipeline()


def show_quay():
    """The road with the truck and the strip below it, at the end of the first screen."""
    with st.container(key='quay'):
        st.markdown('<div class="ulip-road"><div class="ulip-truck"></div></div>'
                    '<div class="ulip-shore"><p>Follow-up questions work too. For example, ask '
                    '"How many APIs does it have?" after "What is ULIP?"</p>'
                    '<p>An independent student project. Not an official government service.</p></div>',
                    unsafe_allow_html=True)


def notice(kind, text):
    """Show a warning or an error in a container our CSS can find."""
    with st.container(key=f'notice_{kind}'):
        (st.warning if kind == 'warning' else st.error)(text)


chat_started = bool(st.session_state.get('chat'))
show_masthead(chat_started)  # before loading, so the first visitor never sees a blank page
try:
    rag = load()
except Exception:
    # Not str(e): the raw error can show file paths and confuses visitors. It goes to the
    # server log instead, so the owner can still find out what happened.
    log.exception('Could not start the pipeline')
    notice('error', 'Ask ULIP could not start. Please try again in a minute.'); st.stop()


# One limiter for the whole app, shared by every visitor.
@st.cache_resource
def shared_limiter():
    return UsageLimiter(config.DEMO_DAILY_LIMIT, config.DEMO_MINUTE_LIMIT)


def demo_refusal():
    """In demo mode take one place before running, or return the 'limit reached' text.

    The place is taken before the run starts because failed runs use Gemini quota too.
    A refused question takes nothing. 'New chat' does not touch questions_used, so it
    cannot be used to get around the per-visitor limit.
    """
    used = st.session_state.get('questions_used', 0)
    if used >= config.DEMO_SESSION_LIMIT:
        return limit_message('visitor', session_limit=config.DEMO_SESSION_LIMIT)
    limiter = shared_limiter()
    reason = limiter.try_take()
    if reason == 'day':
        return limit_message('day', hours=limiter.hours_until_reset())
    if reason == 'minute':
        return limit_message('minute', seconds=limiter.seconds_until_minute_free())
    st.session_state.questions_used = used + 1
    return ''


def ask_example(question):
    # Button callback: ask this example on the next run, as if it was typed.
    st.session_state.to_ask = question


def new_chat():
    # Button callback: runs before the page is drawn again, so the page starts out empty.
    rag.forget(st.session_state.thread_id)  # free the old chat's memory
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat = []


# Streamlit reruns this whole script on every interaction. st.session_state survives
# those reruns, so it holds this browser tab's thread_id and the chat shown on screen.
# The *graph's* memory lives in the checkpointer, keyed by the same thread_id.
if 'thread_id' not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat = []

with st.sidebar:
    st.header('Settings')
    k = st.slider('Number of passages to read', 2, 8, TOP_K)
    show_trace = st.toggle('Show how answers were found', value=False)
    st.button('New chat', on_click=new_chat)
    if show_trace:
        st.caption(f'Conversation id: `{st.session_state.thread_id[:8]}`')


def render_sources(state, number):
    with st.expander('Sources'):
        for i, d in enumerate(state['documents'], 1):
            c = d['chunk']
            with st.container(key=f'source_{number}_{i}'):
                st.markdown(f'**{i}. {c["title"]}**')
                st.caption(f'{c["source"]}, {c["date"]}')
                st.write(c['text'][:600] + ('...' if len(c['text']) > 600 else ''))
                if c['url']: st.markdown(f'[Open the public source]({c["url"]})')


def render_trace(state):
    with st.expander('How this answer was found'):
        st.markdown(f'- Searches tried: {" → ".join(f"`{q}`" for q in state["query_history"])}')
        st.markdown(f'- Rewrites used: {state["rewrite_count"]}')
        best = state['best_score']
        st.markdown(f'- Best passage score: {best:.2f} (answers need at least {MIN_RERANK_SCORE})' if best is not None else '- No passages found')
        st.markdown(f'- Outcome: {"declined" if state["refused"] else "answered"}')
        for i, d in enumerate(state['documents'], 1):
            st.caption(f'Passage {i}: similarity {d["score"]:.3f}, rerank score {d["rerank_score"]:.3f}')


def plain(text):
    """Text shown exactly as typed: every markdown sign is escaped."""
    return re.sub(r'([\\`*_{}\[\]()<>#+\-.!|$~:])', r'\\\1', text)


def without_links(text):
    """Model text that keeps bold and lists, but cannot load an image or hide a link's address.

    An image in an answer would call another website from the visitor's browser. The backslash
    is escaped as well, because it could undo the escape in front of a bracket.
    """
    return re.sub(r'([$\[\]\\])', r'\\\1', text)


def render_turn(turn, number):
    with st.container(key=f'question_{number}'):
        st.markdown(plain(turn['question']))
    with st.container(key=f'answer_{number}'):
        st.markdown(without_links(turn['state']['answer']))
        if not turn['state']['refused']:
            render_sources(turn['state'], number)
        if show_trace:
            render_trace(turn['state'])


with st.container(key='chat'):
    for number, turn in enumerate(st.session_state.chat):
        render_turn(turn, number)

# Each of these is answered even when Gemini is down (scripts/check_app_starts.py checks it).
examples = ['What is ULIP?', 'How does HPCL use ULIP?',
            'How is ULIP linked to the National Logistics Policy?',
            'What are the roles of FASTag and Vahan in logistics?']

if chat_started:
    q = st.chat_input('Ask about ULIP or logistics policy', max_chars=MAX_QUESTION_CHARS, key='question')
else:
    # Inside a container the box sits in the page, right under the masthead. Outside one,
    # Streamlit pins it to the bottom and scrolls down to it, which would hide the masthead.
    with st.container(key='first_box'):
        q = st.chat_input('Ask about ULIP or logistics policy', max_chars=MAX_QUESTION_CHARS, key='first_question')
        notes = st.empty()  # the demo notes go here, filled in after the question is handled
q = (q or st.session_state.pop('to_ask', None) or '').strip()  # spaces alone are not a question
if q:
    refusal = ''
    if len(q) > MAX_QUESTION_CHARS:
        refusal = f'Please keep the question under {MAX_QUESTION_CHARS} characters.'
    elif len(st.session_state.chat) >= config.MAX_CHAT_TURNS:
        refusal = 'This chat has got long. Please click New chat in the sidebar to start a fresh one.'
    elif config.DEMO_MODE:
        refusal = demo_refusal()
    if refusal:
        notice('warning', refusal)  # the chat so far stays on screen
    else:
        try:
            with st.spinner('Finding and reading the sources...'):
                state = rag.run(q, k, thread_id=st.session_state.thread_id)
        except Exception:
            # No traceback on the page: it could confuse a visitor or reveal paths.
            log.exception('Answering a question failed')
            notice('error', 'Something went wrong while answering. Please try again.')
        else:
            turn = {'question': q, 'state': state}
            st.session_state.chat.append(turn)
            if not chat_started:
                st.rerun()  # redraw as a chat: small masthead, question box at the bottom
            with st.container(key='chat_new'):
                render_turn(turn, len(st.session_state.chat) - 1)

if not chat_started:
    with st.container(key='starters'):
        for i, e in enumerate(examples):
            st.button(e, key=f'starter_{i}', on_click=ask_example, args=(e,), type='tertiary', width='stretch')
    show_quay()

if chat_started:
    below = st.container(key='chat_notes')
    below.button('Start a new chat', key='new_chat_below', on_click=new_chat)
    notes = below.empty()
if config.DEMO_MODE:
    left = max(0, config.DEMO_SESSION_LIMIT - st.session_state.get('questions_used', 0))
    notes.caption(f'Questions left for you: {left}. {PRIVACY_NOTE}')
