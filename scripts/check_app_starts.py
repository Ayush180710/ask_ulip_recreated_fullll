"""Start the real app with the real models, ask every starter question, and report time and memory.

    python scripts/check_app_starts.py

It works without a Gemini key: answers then come straight from the documents.
"""
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest


def peak_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == 'darwin' else 1024)  # bytes on a Mac, KB on Linux


started = time.time()
at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=300).run()
print(f'first page: {time.time() - started:.1f} s, peak memory {peak_mb():.0f} MB')

starters = [button.label for button in at.button if button.key and button.key.startswith('starter_')]
questions = starters + ['How many APIs does it have?']
for question in questions:
    started = time.time()
    at.chat_input[0].set_value(question)
    at.run()
    print(f'{question} {time.time() - started:.1f} s, peak memory {peak_mb():.0f} MB')

if at.exception or at.error:
    sys.exit('The app showed an error.')
chat = at.session_state.chat
if not starters or len(chat) != len(questions) or any(turn['state']['refused'] for turn in chat):
    sys.exit('The app did not answer every question.')
print(f'The app started and answered all {len(questions)} questions.')
