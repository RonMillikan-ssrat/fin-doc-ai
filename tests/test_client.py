import pytest

from findoc.edgar.client import EdgarClient, EdgarError, RateLimiter

URL = "https://example.test/x"


def test_requires_user_agent_with_email():
    with pytest.raises(EdgarError, match="User-Agent"):
        EdgarClient("")
    with pytest.raises(EdgarError, match="User-Agent"):
        EdgarClient("No Email Here")


def test_rejects_rate_above_sec_limit():
    with pytest.raises(EdgarError, match="10"):
        EdgarClient("a b@c.com", max_requests_per_sec=11)


def test_sends_user_agent_header(make_client):
    client, session = make_client({URL: (200, b"ok")})
    assert client.get(URL) == b"ok"
    _, headers = session.calls[0]
    assert headers["User-Agent"] == "Test User test@example.com"


def test_rate_limiter_spaces_calls(clock):
    rl = RateLimiter(5, clock=clock.now, sleep=clock.sleep)  # 0.2 s apart
    rl.wait()
    rl.wait()
    rl.wait()
    assert clock.sleeps == pytest.approx([0.2, 0.2])


def test_rate_limiter_no_sleep_when_enough_time_passed(clock):
    rl = RateLimiter(5, clock=clock.now, sleep=clock.sleep)
    rl.wait()
    clock.t += 1.0
    rl.wait()
    assert clock.sleeps == []


def test_retries_429_then_succeeds(make_client, clock):
    client, session = make_client({URL: [(429, b""), (503, b""), (200, b"ok")]}, backoff_base=1.0)
    assert client.get(URL) == b"ok"
    assert len(session.calls) == 3
    assert 1.0 in clock.sleeps and 2.0 in clock.sleeps  # exponential backoff


def test_does_not_retry_404(make_client):
    client, session = make_client({})
    with pytest.raises(EdgarError, match="404"):
        client.get(URL)
    assert len(session.calls) == 1


def test_gives_up_after_max_retries(make_client):
    client, session = make_client({URL: (503, b"")}, max_retries=2)
    with pytest.raises(EdgarError, match="3 attempts"):
        client.get(URL)
    assert len(session.calls) == 3
