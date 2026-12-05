"""Record the Data API responses of one run and replay them later without a network.

A cassette is a JSON file: the time of the recording and, per requested URL, the HTTP status
and the response body exactly as received. Replay serves those bodies through the normal
client, so an offline run parses the same bytes an online run did. A URL that is not in the
cassette is an error: nothing is invented or interpolated.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from veltrex_meteora.client import MeteoraApiError, MeteoraClient, UrllibTransport, _loads


class RecordingTransport:
    """Fetches through the real transport and keeps every response for ``save``."""

    def __init__(self, inner: UrllibTransport | None = None) -> None:
        self._inner = inner or UrllibTransport()
        self.responses: dict[str, dict[str, Any]] = {}

    def get_json(self, url: str) -> tuple[int, Mapping[str, str], Any]:
        status, headers, body = self._inner.get_raw(url)
        if status == 200:
            self.responses[url] = {"status": status, "body": body.decode("utf-8")}
        if status < 400:
            return status, headers, _loads(body)
        return status, headers, _loads(body or b"null", tolerant=True)

    def save(self, path: Path, recorded_at: datetime) -> None:
        cassette = {"recorded_at": recorded_at.isoformat(), "responses": self.responses}
        path.write_text(json.dumps(cassette, indent=0, sort_keys=True) + "\n", encoding="utf-8")


class ReplayTransport:
    """Serves the responses of a cassette; never opens a socket."""

    def __init__(self, responses: Mapping[str, Mapping[str, Any]]) -> None:
        self._responses = responses

    def get_json(self, url: str) -> tuple[int, Mapping[str, str], Any]:
        hit = self._responses.get(url)
        if hit is None:
            raise MeteoraApiError(f"not in the cassette (run online to re-record): {url}")
        return int(hit["status"]), {}, _loads(hit["body"].encode("utf-8"))


def load_cassette(path: Path) -> tuple[datetime, ReplayTransport]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return datetime.fromisoformat(data["recorded_at"]), ReplayTransport(data["responses"])


def example_client(
    argv: list[str], cassette: Path, now: datetime
) -> tuple[MeteoraClient, datetime, list[str], RecordingTransport | None]:
    """Client for the examples. ``--offline`` replays ``cassette`` at its recorded time;
    ``--record`` fetches live and returns the recorder so the caller can save the cassette."""
    args = [a for a in argv if a not in ("--offline", "--record")]
    if "--offline" in argv:
        recorded_at, replay = load_cassette(cassette)
        client = MeteoraClient(replay, now=lambda: recorded_at, sleep=lambda _s: None)
        return client, recorded_at, args, None
    if "--record" in argv:
        recorder = RecordingTransport()
        return MeteoraClient(recorder, now=lambda: now), now, args, recorder
    return MeteoraClient(now=lambda: now), now, args, None
