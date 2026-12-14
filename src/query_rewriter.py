"""Turns the user's words into a better search query.

Two jobs, used by two different graph nodes:

* ``contextualize`` - resolve a follow-up question ("how does it help ports?") into a
  standalone one using the conversation so far. This is what makes memory useful for
  retrieval: FAISS has no idea what "it" refers to.
* ``rewrite`` - after a failed retrieval attempt, try a different phrasing.

Both use Gemini when an API key is configured. Without a key they fall back to simple,
deterministic text rules so the demo and the evaluation still run offline.
"""
import re

from .config import GEMINI_MODELS

# Words that carry no search meaning. Dropping them turns a chatty question into a
# keyword query, which is the offline fallback for ``rewrite``.
STOPWORDS = {
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'do', 'does', 'did',
    'what', 'which', 'who', 'whom', 'when', 'where', 'why', 'how', 'can', 'could',
    'would', 'should', 'will', 'shall', 'may', 'might', 'i', 'me', 'my', 'we', 'our',
    'you', 'your', 'of', 'to', 'in', 'on', 'for', 'with', 'about', 'by', 'from', 'at',
    'and', 'or', 'as', 'into', 'this', 'that', 'these', 'those', 'it', 'its', 'please',
    'tell', 'explain', 'describe', 'there', 'their', 'they', 'them', 'also', 'more',
}

# Words that usually point back to something said earlier in the chat.
FOLLOWUP_MARKERS = {
    'it', 'its', 'they', 'them', 'their', 'this', 'that', 'these', 'those', 'he', 'she',
    'his', 'her', 'there', 'also', 'same', 'above', 'former', 'latter',
}
FOLLOWUP_OPENERS = ('and ', 'what about', 'how about', 'why is that', 'tell me more', 'more on')


def _words(text):
    return re.findall(r"[a-z0-9][a-z0-9'\-]*", text.lower())


def looks_like_followup(question):
    """Cheap check: does this question lean on earlier turns to make sense?"""
    q = question.strip().lower()
    words = _words(q)
    return (
        q.startswith(FOLLOWUP_OPENERS)
        or any(w in FOLLOWUP_MARKERS for w in words)
        or len(words) <= 3
    )


def keywords(text):
    return ' '.join(w for w in _words(text) if w not in STOPWORDS)


class QueryRewriter:
    def __init__(self, client=None, models=GEMINI_MODELS):
        # ``client`` is a google-genai Client, shared with the Generator so we only
        # create one. None means "offline mode": use the text rules below.
        self.client = client
        self.models = models

    # ---- helpers -------------------------------------------------------------
    def _ask_llm(self, prompt):
        if not self.client:
            return None
        from .llm import generate_with_fallback   # local import avoids a cycle
        text, _ = generate_with_fallback(self.client, prompt, self.models)
        if not text:
            return None   # every model failed: fall back to the offline rule
        # Keep only the first line, without surrounding quotes: models sometimes
        # add an explanation after the query or wrap it in quotes.
        lines = text.strip().splitlines()
        return lines[0].strip().strip('"\'').strip() or None if lines else None

    @staticmethod
    def _format_history(history):
        return '\n'.join(f'{role}: {text}' for role, text in history)

    # ---- public API ----------------------------------------------------------
    def contextualize(self, question, history):
        """Rewrite a follow-up into a standalone question.

        history: list of (role, text) tuples from earlier turns, oldest first.
        """
        prompt = (
            'Rewrite the final user question so it can be understood without the '
            'conversation. Replace pronouns with what they refer to. Keep it short. '
            'Return only the rewritten question.\n\n'
            f'CONVERSATION:\n{self._format_history(history)}\n\nFINAL QUESTION: {question}'
        )
        llm = self._ask_llm(prompt)
        if llm:
            return llm
        # Offline rule: glue the previous user question in front, so the retriever
        # sees the topic the pronoun refers to ("What is ULIP? how many APIs does it have").
        previous = [text for role, text in history if role == 'user']
        return f'{previous[-1]} {question}' if previous else question

    def rewrite(self, question, history, tried):
        """Produce a new search query after retrieval came back weak.

        tried: search queries already used this turn, so we do not repeat one.
        """
        prompt = (
            'A search over documents about India\'s Unified Logistics Interface Platform '
            '(ULIP) and Indian logistics policy found nothing relevant for the query below. '
            'Write ONE different, short keyword search query for the same information need. '
            'Return only the query.\n\n'
            f'CONVERSATION:\n{self._format_history(history) or "(none)"}\n\n'
            f'QUESTION: {question}\nALREADY TRIED: {"; ".join(tried)}'
        )
        llm = self._ask_llm(prompt)
        if llm and llm not in tried:
            return llm
        # Offline rule: strip filler words and keep the content words. Cross-encoders
        # often score a crisp keyword query differently from a chatty question.
        return keywords(tried[-1] if tried else question) or question
