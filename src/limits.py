"""Usage limits for the public demo.

Honest notes about what these limits can and cannot do:
- They live in the memory of the running app. Refreshing the page starts a new visit,
  which resets that visitor's own count, and restarting the app resets the daily count.
- So they slow down casual overuse but are not a security wall. The real backstop is
  to use a Gemini key from a project with no billing: when its free quota runs out,
  Gemini refuses further calls and nothing can be charged.
- There are no saved answers here. This is a chat with memory, so the same words can
  mean different things in different conversations.
"""
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone

# Gemini's free quota resets at midnight Pacific time, so the day is counted in that zone.
try:
    from zoneinfo import ZoneInfo
    PACIFIC = ZoneInfo('America/Los_Angeles')
except Exception:  # no time zone database on this machine
    # Fixed UTC-8 is off by an hour in summer, which only moves the reset time slightly.
    PACIFIC = timezone(timedelta(hours=-8))

MINUTE = 60  # seconds
MAX_QUESTION_CHARS = 500
GITHUB_URL = 'https://github.com/Ayush180710/ask_ulip_recreated_fullll'
PRIVACY_NOTE = "Please do not type personal information: your question is sent to Google's Gemini API."
RUN_YOURSELF = f'To keep asking, [run it on your own computer]({GITHUB_URL}).'


class UsageLimiter:
    """Counts questions for the whole app: a daily total and a per-minute total."""

    def __init__(self, daily_limit, minute_limit, clock=time.time):
        self.daily_limit = daily_limit
        self.minute_limit = minute_limit
        self.clock = clock  # a function returning seconds; tests pass a fake one
        self.lock = threading.Lock()
        self.day = self.today()
        self.used_today = 0
        self.recent = deque()  # times of questions in the last minute

    def today(self):
        return datetime.fromtimestamp(self.clock(), PACIFIC).date()

    def try_take(self):
        """Take one place. Returns '' if allowed, or 'day' or 'minute' if refused.

        Checking and counting happen inside one lock, so two visitors cannot both take
        the last place. A refused question is not counted.
        """
        with self.lock:
            now = self.clock()
            if self.today() != self.day:  # midnight passed: start a new day
                self.day = self.today()
                self.used_today = 0
            while self.recent and now - self.recent[0] >= MINUTE:
                self.recent.popleft()
            if self.used_today >= self.daily_limit:
                return 'day'
            if len(self.recent) >= self.minute_limit:
                return 'minute'
            self.used_today += 1
            self.recent.append(now)
            return ''

    def seconds_until_minute_free(self):
        """How long until a per-minute place opens up."""
        with self.lock:
            if not self.recent:
                return 0
            return max(1, int(self.recent[0] + MINUTE - self.clock()) + 1)

    def hours_until_reset(self):
        """Whole hours (at least 1) until the next midnight Pacific time."""
        now = datetime.fromtimestamp(self.clock(), PACIFIC)
        midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), PACIFIC)
        return max(1, round((midnight - now).total_seconds() / 3600))


def limit_message(reason, session_limit=0, seconds=0, hours=0):
    """The 'Demo limit reached' text for each case, saying when to come back."""
    if reason == 'visitor':
        when = f'You have used your {session_limit} questions for this visit. Please come back tomorrow.'
    elif reason == 'day':
        when = f"Today's questions for everyone are used up. They reset at midnight Pacific time, in about {hours} hours."
    else:
        when = f'Too many questions were asked in the last minute. Please try again in about {seconds} seconds.'
    return f'**Demo limit reached.** {when} {RUN_YOURSELF}'
