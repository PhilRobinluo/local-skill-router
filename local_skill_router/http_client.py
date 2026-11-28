"""Zero-dependency HTTP/1.1 keep-alive JSON client for loopback Ollama / LM Studio endpoints."""

from __future__ import annotations

import http.client
import json
import urllib.parse
from typing import Any


class PersistentJsonClient:
    """Persistent HTTP/1.1 connection with single automatic reconnect on stale socket."""

    def __init__(self, base_url: str) -> None:
        u = urllib.parse.urlparse(base_url.rstrip("/"))
        self.scheme = u.scheme or "http"
        self.host = u.hostname or "127.0.0.1"
        self.port = u.port or (443 if self.scheme == "https" else 80)
        self.prefix = u.path.rstrip("/")
        self.conn: http.client.HTTPConnection | None = None

    def _new_conn(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def _close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def get(self, path: str, timeout: float = 3.0) -> dict[str, Any]:
        full_path = f"{self.prefix}{path}"
        headers = {"Connection": "keep-alive"}
        for attempt in range(2):
            try:
                if self.conn is None:
                    self.conn = self._new_conn(timeout)
                self.conn.timeout = timeout
                self.conn.request("GET", full_path, headers=headers)
                resp = self.conn.getresponse()
                raw = resp.read().decode("utf-8", "ignore")
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status}: {raw[:160]}")
                return json.loads(raw)
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
                self._close()
                if attempt == 1:
                    raise
            except Exception:
                self._close()
                raise
        raise RuntimeError("unreachable")

    def post(self, path: str, payload: dict[str, Any], timeout: float = 8.0) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        full_path = f"{self.prefix}{path}"
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        for attempt in range(2):
            try:
                if self.conn is None:
                    self.conn = self._new_conn(timeout)
                self.conn.timeout = timeout
                self.conn.request("POST", full_path, body=body, headers=headers)
                resp = self.conn.getresponse()
                raw = resp.read().decode("utf-8", "ignore")
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status}: {raw[:160]}")
                return json.loads(raw)
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
                self._close()
                if attempt == 1:
                    raise
            except Exception:
                self._close()
                raise
        raise RuntimeError("unreachable")
