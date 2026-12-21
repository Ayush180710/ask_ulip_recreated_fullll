from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')
DATA_DIR = ROOT / 'data'
RAW_DIR = DATA_DIR / 'raw'
INDEX_DIR = DATA_DIR / 'index'
INDEX_FILE = INDEX_DIR / 'faiss.index'
METADATA_FILE = INDEX_DIR / 'metadata.json'
EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
RERANK_MODEL = os.getenv('RERANK_MODEL', 'cross-encoder/ms-marco-MiniLM-L-6-v2')
GEMINI_MODEL = os.getenv('GEMINI_MODEL', 'gemini-4-hydrogen')
# Tried in order when the main model is busy (503) or out of quota (429). Gemini models
# get overloaded at peak times; falling back keeps answers coming instead of dropping
# straight to the offline extract. Comma-separated; set it empty to disable.
GEMINI_FALLBACK_MODELS = [m.strip() for m in os.getenv(
    'GEMINI_FALLBACK_MODELS', 'gemini-3.8-flash,gemini-3.6-flash').split(',') if m.strip()]
GEMINI_MODELS = list(dict.fromkeys([GEMINI_MODEL, *GEMINI_FALLBACK_MODELS]))
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', '')
# Give up on a Gemini call after this many seconds and move to the next fallback model.
# Without a limit, a call to an overloaded model can hang for minutes and freeze the app.
GEMINI_TIMEOUT_SECONDS = float(os.getenv('GEMINI_TIMEOUT_SECONDS', '15'))
TOP_K = int(os.getenv('TOP_K', '5'))
# How many chunks the vector search hands to the reranker. Wider than TOP_K so the
# reranker can promote a chunk the bi-encoder ranked low.
RERANK_CANDIDATES = int(os.getenv('RERANK_CANDIDATES', '15'))
# Tuned against evaluation/evaluation_set.json with all-MiniLM-L6-v2 embeddings.
# A sweep over the 42 labelled cases put the best balance at 0.55: 28/32 answerable
# questions still answered, 9/10 out-of-corpus questions correctly refused.
# Kept for reference and for running the pipeline without reranking.
MIN_RETRIEVAL_SCORE = float(os.getenv('MIN_RETRIEVAL_SCORE', '0.55'))
# Cross-encoder logit, not a 0-1 similarity. Swept against the 42 labelled cases:
# answerable questions scored 2.28 to 9.94, out-of-corpus scored -11.21 to 2.19.
# 2.0 keeps all 32 answerable questions and refuses 9 of 10 out-of-corpus ones.
# A threshold of 2.24 scores a perfect 42/42 on this set, but it only separates two
# adjacent points 0.08 apart, so it is overfitted to this sample and not used here.
MIN_RERANK_SCORE = float(os.getenv('MIN_RERANK_SCORE', '2.0'))
CHUNK_SIZE = int(os.getenv('CHUNK_SIZE', '500'))
CHUNK_OVERLAP = int(os.getenv('CHUNK_OVERLAP', '80'))
HASH_DIM = int(os.getenv('HASH_DIM', '4096'))
# --- LangGraph pipeline -------------------------------------------------------
# How many times the graph may rewrite the search query and retry after the grade
# node finds the evidence too weak. 0 turns the retry loop off.
MAX_REWRITES = int(os.getenv('MAX_REWRITES', '1'))
# How many earlier messages (user + assistant) the graph reads back from memory when
# resolving follow-up questions and prompting Gemini.
MEMORY_MESSAGES = int(os.getenv('MEMORY_MESSAGES', '6'))
# The checkpointer keeps every message of a chat in RAM, and the cost grows with each turn
# (150 questions in one chat used about 30 MB). After this many questions the app asks the
# visitor to start a new chat.
MAX_CHAT_TURNS = int(os.getenv('MAX_CHAT_TURNS', '50'))
# --- Public demo --------------------------------------------------------------
# Off by default, so running the project on your own computer is never limited.
DEMO_MODE = os.getenv('DEMO_MODE', '').strip().lower() in ('true', '1', 'yes')
DEMO_SESSION_LIMIT = int(os.getenv('DEMO_SESSION_LIMIT', '10'))  # questions per visitor
DEMO_DAILY_LIMIT = int(os.getenv('DEMO_DAILY_LIMIT', '60'))      # questions per day, all visitors
DEMO_MINUTE_LIMIT = int(os.getenv('DEMO_MINUTE_LIMIT', '5'))     # questions per minute, all visitors
# After every model has failed, the demo skips Gemini for this long and uses the offline rules.
# 0 turns this off, so the evaluation scripts always try Gemini for every question.
GEMINI_COOLDOWN_SECONDS = float(os.getenv('GEMINI_COOLDOWN_SECONDS', '30' if DEMO_MODE else '0'))
