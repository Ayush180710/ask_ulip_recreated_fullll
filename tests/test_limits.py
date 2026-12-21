"""Tests for the demo UsageLimiter, using a fake clock so no test waits."""
import threading
import time
from datetime import datetime

from src.limits import PACIFIC, UsageLimiter, limit_message, GITHUB_URL


class Clock:
    """A clock the test moves by hand."""
    def __init__(self, year=2026, month=6, day=1, hour=12, minute=0):
        self.now = datetime(year, month, day, hour, minute, tzinfo=PACIFIC).timestamp()

    def __call__(self):
        return self.now


def test_allows_questions_until_the_minute_limit_then_refuses():
    clock = Clock()
    limiter = UsageLimiter(daily_limit=100, minute_limit=2, clock=clock)
    assert limiter.try_take() == ''
    assert limiter.try_take() == ''
    assert limiter.try_take() == 'minute'


def test_a_place_opens_after_a_minute():
    clock = Clock()
    limiter = UsageLimiter(daily_limit=100, minute_limit=1, clock=clock)
    limiter.try_take()
    assert limiter.try_take() == 'minute'
    assert 1 <= limiter.seconds_until_minute_free() <= 61
    clock.now += 60
    assert limiter.try_take() == ''


def test_daily_limit_refuses_even_when_the_minute_is_free():
    clock = Clock()
    limiter = UsageLimiter(daily_limit=2, minute_limit=100, clock=clock)
    assert limiter.try_take() == '' and limiter.try_take() == ''
    clock.now += 3600
    assert limiter.try_take() == 'day'


def test_a_refused_question_counts_nothing():
    clock = Clock()
    limiter = UsageLimiter(daily_limit=3, minute_limit=1, clock=clock)
    limiter.try_take()
    for _ in range(10):
        assert limiter.try_take() == 'minute'
    assert limiter.used_today == 1


def test_count_resets_at_midnight_pacific():
    clock = Clock(hour=23, minute=50)
    limiter = UsageLimiter(daily_limit=1, minute_limit=100, clock=clock)
    assert limiter.try_take() == ''
    assert limiter.try_take() == 'day'
    assert limiter.hours_until_reset() == 1
    clock.now += 20 * 60  # 00:10 the next day, Pacific
    assert limiter.try_take() == ''


def test_hours_until_reset_counts_to_pacific_midnight():
    limiter = UsageLimiter(1, 1, clock=Clock(hour=12))
    assert limiter.hours_until_reset() == 12


class SlowLimiter(UsageLimiter):
    """Reading the daily count takes a moment, so a missing lock lets threads slip in between
    the check and the count. With the lock, nobody can get in between."""
    @property
    def used_today(self):
        time.sleep(0.0005)
        return self._used_today

    @used_today.setter
    def used_today(self, value):
        self._used_today = value


def run_threads(limiter, threads=16, tries=10):
    """Start all threads at the same moment and collect every answer from try_take."""
    results = []
    start = threading.Barrier(threads)

    def worker():
        start.wait()
        for _ in range(tries):
            results.append(limiter.try_take())

    pool = [threading.Thread(target=worker) for _ in range(threads)]
    for t in pool: t.start()
    for t in pool: t.join()
    return results


def test_many_threads_never_go_over_the_daily_limit():
    limiter = SlowLimiter(daily_limit=20, minute_limit=10_000)
    results = run_threads(limiter)
    assert results.count('') == 20 and results.count('day') == 140
    assert limiter.used_today == 20


def test_many_threads_never_go_over_the_minute_limit():
    limiter = UsageLimiter(daily_limit=10_000, minute_limit=5)
    results = run_threads(limiter)
    assert results.count('') == 5 and results.count('minute') == 155


def test_each_limit_message_says_when_to_come_back_and_links_the_repo():
    visitor = limit_message('visitor', session_limit=10)
    day = limit_message('day', hours=7)
    minute = limit_message('minute', seconds=42)
    assert 'Demo limit reached' in visitor and '10 questions' in visitor and 'tomorrow' in visitor
    assert 'midnight Pacific' in day and '7 hours' in day
    assert '42 seconds' in minute
    for text in (visitor, day, minute):
        assert GITHUB_URL in text


def test_exact_boundaries_of_each_limit():
    for limit in (1, 5, 60):
        day = UsageLimiter(daily_limit=limit, minute_limit=10_000, clock=Clock())
        assert [day.try_take() for _ in range(limit)] == [''] * limit
        assert day.try_take() == 'day'
        minute = UsageLimiter(daily_limit=10_000, minute_limit=limit, clock=Clock())
        assert [minute.try_take() for _ in range(limit)] == [''] * limit
        assert minute.try_take() == 'minute'


def test_the_minute_window_opens_at_exactly_60_seconds():
    clock = Clock()
    limiter = UsageLimiter(100, 1, clock=clock)
    limiter.try_take()
    clock.now += 59.9
    assert limiter.try_take() == 'minute'
    clock.now += 0.1
    assert limiter.try_take() == ''


def test_reset_happens_at_the_exact_second_of_midnight_pacific():
    clock = Clock(hour=23, minute=59)
    clock.now += 59  # 23:59:59
    limiter = UsageLimiter(1, 100, clock=clock)
    assert limiter.try_take() == ''
    assert limiter.try_take() == 'day'
    clock.now += 1  # 00:00:00
    assert limiter.try_take() == ''
