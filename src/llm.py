import logging
import time
from .config import GEMINI_API_KEY, GEMINI_COOLDOWN_SECONDS, GEMINI_MODELS, GEMINI_TIMEOUT_SECONDS

log=logging.getLogger(__name__)

# Until this time Gemini is skipped. One question can call Gemini up to three times, so
# without a pause a visitor would sit through every model's timeout three times over.
_skip_until=0.0

SYSTEM = '''You are Ask ULIP, a grounded logistics knowledge assistant.
Use only the supplied retrieved context. If the context is insufficient, say that the answer is not available in the indexed public corpus.
Do not invent facts. Keep answers concise. Cite factual statements as [SOURCE n].'''

def generate_with_fallback(client,prompt,models=GEMINI_MODELS):
    """Try each model in turn. Returns (text or None, list of short error notes).

    A busy model (503) or an exhausted quota (429) is common at peak times, so instead
    of giving up on the first failure we move on to the next model in the list.
    """
    global _skip_until
    if time.monotonic()<_skip_until:
        return None,['skipped, because every model failed a moment ago']
    errors=[]
    all_raised=bool(models)  # an empty reply is about this question, not a busy service
    for model in models:
        try:
            response=client.models.generate_content(model=model,contents=prompt)
            if response.text: return response.text,errors
            errors.append(f'{model}: empty response')
            all_raised=False
        except Exception as e:
            # Keep only the start of the message, e.g. "503 UNAVAILABLE".
            # An error message must never carry the API key onto the page.
            message=str(e).replace(GEMINI_API_KEY,'***') if GEMINI_API_KEY else str(e)
            errors.append(f'{model}: {message[:40]}')
    if all_raised:
        _skip_until=time.monotonic()+GEMINI_COOLDOWN_SECONDS
    return None,errors

class Generator:
    def __init__(self):
        self.client=None
        self.fallback_reason='No Gemini API key is configured.'
        if GEMINI_API_KEY:
            try:
                from google import genai
                from google.genai import types
                # timeout is in milliseconds. attempts=1 turns off the SDK's own retries
                # (which back off for a long time on a busy model); we retry by moving
                # to the next model in GEMINI_MODELS instead.
                self.client=genai.Client(api_key=GEMINI_API_KEY,http_options=types.HttpOptions(
                    timeout=int(GEMINI_TIMEOUT_SECONDS*1000),
                    retry_options=types.HttpRetryOptions(attempts=1)))
            except Exception:
                self.client=None
                self.fallback_reason='The Gemini client could not be initialized.'

    def answer(self,question,results,history=None):
        # history: optional list of (role, text) tuples from earlier turns. It lets
        # Gemini phrase a follow-up answer naturally; the facts still come only from
        # the retrieved context.
        if not results:
            return 'I could not find relevant information in the indexed public ULIP corpus.'
        if self.client:
            context='\n\n'.join(
                f'[SOURCE {i}]\nTitle: {r["chunk"].title}\nSource: {r["chunk"].source}\nURL: {r["chunk"].url}\nContent: {r["chunk"].text}'
                for i,r in enumerate(results,1)
            )
            conversation=''
            if history:
                conversation='\n\nCONVERSATION SO FAR (for resolving references only, not a source of facts):\n'+'\n'.join(f'{role}: {text}' for role,text in history)
            prompt=f'{SYSTEM}{conversation}\n\nQUESTION:\n{question}\n\nCONTEXT:\n{context}'
            text,errors=generate_with_fallback(self.client,prompt)
            if text: return text
            # The model names and error codes help the owner, not the visitor, so they go to the log.
            log.warning('Gemini could not answer: %s','; '.join(errors))
            reason='Gemini is busy right now, so here is the closest passage from the documents instead.'
        else:
            reason=self.fallback_reason
        # Offline fallback makes the demo usable without an API key. It does not
        # generate new prose: it shows the leading retrieved evidence verbatim.
        best=results[0]['chunk']
        excerpt = best.text if len(best.text) <= 900 else best.text[:900].rsplit(' ', 1)[0] + '…'
        # Chunks are cut by length, so drop a half sentence at the end if there is a full one before it.
        end = excerpt.rfind('. ')
        if not excerpt.rstrip().endswith(('.', '…')) and end > 0:
            excerpt = excerpt[:end + 1]
        return f"**Offline evidence extract:**\n\n_{reason}_\n\n{excerpt} [SOURCE 1]"
