"""Record and replay of Data API responses, and the examples run offline from their cassettes."""

from __future__ import annotations

import runpy
import socket
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from veltrex_meteora.client import BASE_URL, MeteoraApiError, MeteoraClient
from veltrex_meteora.replay import RecordingTransport, load_cassette

FIX = Path(__file__).resolve().parents[0] / "fixtures" / "meteora"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SOL_USDC = "5rCf1DM8LjKTw4YqhnoLcngyZYeNnQqztScTogYHAS6"
T0 = datetime(2026, 10, 20, 23, 0, 0, tzinfo=UTC)


class FakeRaw:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self.body, self.status = body, status

    def get_raw(self, url: str) -> tuple[int, Mapping[str, str], bytes]:
        return self.status, {}, self.body


def test_recorded_bytes_replay_to_the_same_pool(tmp_path: Path) -> None:
    body = (FIX / "pool_sol_usdc.json").read_bytes()
    recorder = RecordingTransport(FakeRaw(body))  # type: ignore[arg-type]
    live = MeteoraClient(recorder, now=lambda: T0, sleep=lambda _s: None).get_pool(SOL_USDC)
    recorder.save(tmp_path / "c.json", T0)

    recorded_at, replay = load_cassette(tmp_path / "c.json")
    offline = MeteoraClient(replay, now=lambda: recorded_at, sleep=lambda _s: None)
    assert recorded_at == T0
    assert offline.get_pool(SOL_USDC) == live
    assert isinstance(live.tvl, Decimal)


def test_error_responses_are_not_recorded(tmp_path: Path) -> None:
    recorder = RecordingTransport(FakeRaw(b'{"message": "nope"}', status=404))  # type: ignore[arg-type]
    with pytest.raises(MeteoraApiError):
        MeteoraClient(recorder, now=lambda: T0, sleep=lambda _s: None).get_pool(SOL_USDC)
    assert recorder.responses == {}


def test_replay_refuses_a_url_it_does_not_have(tmp_path: Path) -> None:
    (tmp_path / "c.json").write_text(
        '{"recorded_at": "2026-10-20T23:00:00+00:00", "responses": {}}'
    )
    _, replay = load_cassette(tmp_path / "c.json")
    with pytest.raises(MeteoraApiError, match="not in the cassette"):
        replay.get_json(BASE_URL + "/pools/x")


@pytest.mark.parametrize("name", ["scan_pools", "audit_pool", "simulate_range", "check_onchain"])
def test_example_runs_offline_without_network(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_network(*_a: object, **_k: object) -> None:
        raise AssertionError("an offline example opened a connection")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(sys, "argv", [name, "--offline"])
    runpy.run_path(str(EXAMPLES / f"{name}.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert out.strip()
    assert "Traceback" not in out
