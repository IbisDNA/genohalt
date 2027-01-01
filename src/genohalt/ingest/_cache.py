"""Disk-backed JSON cache, polite rate limiter, and strict error-vs-null connector result."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

ConnectorStatus = Literal["ok", "not_found", "error"]
HttpGetFn = Callable[[str, dict[str, str], float], tuple[int, bytes]]

DEFAULT_CACHE_DIR = Path(".cache/genohalt")
_CONTACT_EMAIL = os.environ.get("GENOHALT_CONTACT_EMAIL", "").strip()
DEFAULT_USER_AGENT = (
    f"genohalt-audit/0.4 (https://github.com/IbisDNA/genohalt; mailto:{_CONTACT_EMAIL})"
    if _CONTACT_EMAIL
    else "genohalt-audit/0.4 (https://github.com/IbisDNA/genohalt)"
)


@dataclass(frozen=True)
class ConnectorResult:
    ok: bool
    status: ConnectorStatus
    data: Any = None
    error: str | None = None
    from_cache: bool = False
    source_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RateLimiter:
    """Thread-safe minimum-interval rate limiter (default <= 1 req/s)."""

    def __init__(self, min_interval_s: float = 1.0) -> None:
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._lock = threading.Lock()
        self._last_ts = 0.0

    def wait(self) -> None:
        if self.min_interval_s <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            delta = now - self._last_ts
            if delta < self.min_interval_s:
                time.sleep(self.min_interval_s - delta)
            self._last_ts = time.monotonic()


class JsonDiskCache:
    """Atomic per-key JSON disk cache; refuses to cache transient error records."""

    def __init__(self, root: str | Path = DEFAULT_CACHE_DIR) -> None:
        self.root = Path(root)

    def _path(self, namespace: str, key: str) -> Path:
        safe_key = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in key)
        return self.root / namespace / f"{safe_key}.json"

    def get(self, namespace: str, key: str) -> tuple[ConnectorStatus, Any, str | None] | None:
        p = self._path(namespace, key)
        if not p.exists():
            return None
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        st = rec.get("status")
        if st not in ("ok", "not_found"):
            return None
        return st, rec.get("payload"), rec.get("source_url")

    def set(self, namespace: str, key: str, status: ConnectorStatus, payload: Any, source_url: str | None = None) -> None:
        if status == "error":
            return  # Never poison the cache with HTTP 429/5xx/timeouts.
        p = self._path(namespace, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps(
            {
                "status": status,
                "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source_url": source_url,
                "payload": payload,
            },
            ensure_ascii=False,
        )
        fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".cache_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
                fh.flush()
            os.replace(tmp, p)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def get_bytes(self, namespace: str, key: str, suffix: str = ".xml") -> tuple[bytes, str] | None:
        safe_key = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in key)
        p = self.root / namespace / f"{safe_key}{suffix}"
        if not p.exists() or p.stat().st_size == 0:
            return None
        meta = p.with_suffix(".src")
        src = meta.read_text(encoding="utf-8").strip() if meta.exists() else "cache"
        return p.read_bytes(), src

    def set_bytes(self, namespace: str, key: str, data: bytes, source_url: str, suffix: str = ".xml") -> None:
        safe_key = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in key)
        d = self.root / namespace
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{safe_key}{suffix}"
        p.write_bytes(data)
        p.with_suffix(".src").write_text(source_url, encoding="utf-8")


def default_http_get(url: str, headers: dict[str, str], timeout: float = 30.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read() if exc.fp else b""


def http_get_with_backoff(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    http_get: HttpGetFn | None = None,
    rate_limiter: RateLimiter | None = None,
    timeout: float = 30.0,
    max_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[ConnectorStatus, bytes, str | None]:
    """Perform HTTP GET with rate limiting, exponential backoff on 429/5xx, and strict error reporting."""
    getter = http_get or default_http_get
    hdrs = {"User-Agent": DEFAULT_USER_AGENT, **(headers or {})}
    last_err: str | None = None
    for attempt in range(max(1, max_retries)):
        if rate_limiter is not None:
            rate_limiter.wait()
        try:
            code, body = getter(url, hdrs, timeout)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries - 1:
                sleep_fn(min(15.0, 1.0 * (2 ** attempt)))
                continue
            return "error", b"", last_err
        if 200 <= code < 300:
            return "ok", body, None
        if code == 404:
            return "not_found", b"", None
        last_err = f"HTTP {code}"
        if code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
            sleep_fn(min(15.0, 1.0 * (2 ** attempt)))
            continue
        return "error", b"", last_err
    return "error", b"", last_err or "unknown_error"
