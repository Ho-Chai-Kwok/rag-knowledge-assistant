import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from rag_assistant.api.app import create_app
from rag_assistant.api.auth import API_KEY_HEADER
from rag_assistant.api.ratelimit import RateLimiter, rate_limit_guard
from rag_assistant.config import Settings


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


def _guarded_client(limiter: RateLimiter | None) -> TestClient:
    app = FastAPI()

    @app.get("/limited", dependencies=[Depends(rate_limit_guard(limiter))])
    def limited() -> dict[str, bool]:
        return {"ok": True}

    return TestClient(app)


def test_guard_returns_429_with_retry_after_once_over_the_limit() -> None:
    clock = FakeClock()
    client = _guarded_client(RateLimiter(limit=1, window=60.0, clock=clock))

    assert client.get("/limited").status_code == 200
    clock.now = 59.5
    response = client.get("/limited")
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "1"


def test_guard_counts_each_api_key_separately() -> None:
    client = _guarded_client(RateLimiter(limit=1, window=60.0, clock=FakeClock()))

    assert client.get("/limited", headers={API_KEY_HEADER: "a"}).status_code == 200
    assert client.get("/limited", headers={API_KEY_HEADER: "b"}).status_code == 200
    assert client.get("/limited", headers={API_KEY_HEADER: "a"}).status_code == 429


def test_guard_without_limiter_lets_every_request_through() -> None:
    client = _guarded_client(None)
    assert all(client.get("/limited").status_code == 200 for _ in range(5))


def test_app_rate_limits_guarded_routes_but_not_health() -> None:
    settings = Settings(
        environment="test", store_backend="memory", embedding_dim=64, rate_limit_per_minute=2
    )
    with TestClient(create_app(settings)) as client:
        assert [client.get("/documents").status_code for _ in range(3)] == [200, 200, 429]
        assert client.get("/health").status_code == 200
