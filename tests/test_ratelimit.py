import pytest

from rag_assistant.api.ratelimit import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_blocks_after_limit_and_recovers_when_window_passes() -> None:
    clock = FakeClock()
    limiter = RateLimiter(limit=2, window=10.0, clock=clock)

    assert limiter.allow("a")
    assert limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.retry_after("a") == pytest.approx(10.0)

    clock.now = 10.0  # the first two requests have now left the window
    assert limiter.retry_after("a") == 0.0
    assert limiter.allow("a")


def test_keys_are_counted_separately() -> None:
    limiter = RateLimiter(limit=1, clock=FakeClock())

    assert limiter.allow("a")
    assert limiter.allow("b")
    assert not limiter.allow("a")


@pytest.mark.parametrize(("limit", "window", "message"), [(0, 60.0, "limit"), (1, 0.0, "window")])
def test_rejects_invalid_settings(limit: int, window: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RateLimiter(limit=limit, window=window)
