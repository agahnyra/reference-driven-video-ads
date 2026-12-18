"""Fal.AI client for music generation and voiceover.

Thin wrapper over the official ``fal-client`` queue API: submit -> poll status -> result, then the
result files are downloaded into the storage volume (fal CDN URLs are not kept as the only copy).
Retries on rate limits, server and network errors; timeouts and prices come from
config/settings/fal.json. Every call is archived under storage/llm_logs/<task>/ with arguments, request
id, files and the estimated cost (R8). FAL_KEY is read from the environment and never logged.

Usage (p4_planning/audio):

    from app.core.fal import get_fal
    res = get_fal().run("fal-ai/<endpoint>", {"prompt": ...}, task="music_generation",
                        download_dir="audio/project_3/plan_12")
    res.files[0].local_path      # storage-relative path of the downloaded file

Tests: ``set_fal_override(FakeFal(...))``.
"""
from __future__ import annotations

import hashlib
import json
import math
import mimetypes
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app.core import storage
from app.core.config import get_env
from app.core.rules import load_settings


class FalError(RuntimeError):
    kind = "error"

    def __init__(self, message: str, kind: str = "error"):
        super().__init__(message)
        self.kind = kind  # missing_key | auth | rate_limited | unreachable | timeout | rejected | failed


@dataclass
class FalFile:
    url: str
    content_type: str = ""
    file_name: str = ""
    size: int | None = None
    local_path: str | None = None   # storage-relative, set when downloaded
    key: str = ""                   # where in the result it was found, e.g. "audio" or "audio_file"


@dataclass
class FalResult:
    request_id: str
    app_id: str
    data: dict
    files: list[FalFile] = field(default_factory=list)
    elapsed_s: float = 0.0
    usage: dict = field(default_factory=dict)
    log_path: str | None = None

    @property
    def model_version(self) -> str:
        return f"fal:{self.app_id}"

    def as_trace(self) -> dict:
        return {"provider": "fal", "app_id": self.app_id, "request_id": self.request_id,
                "model_version": self.model_version, "elapsed_s": round(self.elapsed_s, 2), "usage": self.usage,
                "files": [asdict(f) for f in self.files], "log_path": self.log_path}


def fal_settings() -> dict:
    s = load_settings("fal")
    return {k: s.get(k) for k in ("client", "pricing")}


# --------------------------------------------------------------------------- helpers
def find_files(data: Any, key: str = "") -> list[FalFile]:
    """Every ``{"url": ..., "content_type": ...}`` object in a fal result (fal's File schema)."""
    out: list[FalFile] = []
    if isinstance(data, dict):
        if isinstance(data.get("url"), str) and data["url"].startswith(("http://", "https://")) and (
                "content_type" in data or "file_name" in data or "file_size" in data):
            out.append(FalFile(url=data["url"], content_type=data.get("content_type") or "",
                               file_name=data.get("file_name") or "", size=data.get("file_size"), key=key))
        else:
            for k, v in data.items():
                out += find_files(v, f"{key}.{k}" if key else k)
    elif isinstance(data, list):
        for i, v in enumerate(data):
            out += find_files(v, f"{key}[{i}]")
    elif isinstance(data, str) and data.startswith(("http://", "https://")):
        # some endpoints (e.g. Lyria) return a bare URL string instead of a File object
        ext = data.split("?", 1)[0].rsplit(".", 1)[-1].lower() if "." in data.rsplit("/", 1)[-1] else ""
        mime = mimetypes.types_map.get(f".{ext}", "")
        if mime.startswith(("audio/", "video/", "image/")):
            out.append(FalFile(url=data, content_type=mime, file_name=data.split("?", 1)[0].rsplit("/", 1)[-1],
                               key=key))
    return out


def estimate_cost(app_id: str, arguments: dict, data: dict, pricing: dict) -> dict:
    """Estimated cost from settings (fal bills per endpoint unit; see fal.json ``pricing``). Unknown
    endpoints are reported with ``est_cost_usd: null`` rather than a guess."""
    p = pricing.get(app_id)
    if not p:
        return {"unit": None, "units": None, "est_cost_usd": None}
    unit = p["unit"]
    if unit == "request":
        units = 1.0
    elif unit == "second":
        units = float(data.get("duration") or arguments.get(p.get("duration_arg", "duration")) or 0)
    elif unit == "1k_chars":
        units = len(str(arguments.get(p.get("text_arg", "text"), ""))) / 1000
    elif unit == "minute":
        units = float(data.get("duration") or arguments.get(p.get("duration_arg", "duration")) or 0) / 60
    elif unit == "minute_ms":
        ms = arguments.get(p.get("duration_arg", "music_length_ms"))
        if not ms:  # ElevenLabs music with a composition plan: the sections carry the length
            plan = arguments.get("composition_plan") or {}
            ms = sum(float(s.get("duration_ms") or 0) for s in plan.get("sections") or [])
        units = float(ms or 0) / 60000
    else:
        units = None
    if units == 0 and unit != "1k_chars":
        units = None  # length not found in the request: report "unknown", never a false $0
    if units is not None and p.get("round_up"):
        units = float(math.ceil(units))
    cost = round(units * p["usd"], 4) if units is not None else None
    return {"unit": unit, "units": units, "est_cost_usd": cost, "price_source": p.get("source", "")}


def _archive(task: str, app_id: str, arguments: dict, request_id: str, data: dict, files: list[FalFile],
             usage: dict, elapsed: float, status: str, error: str = "") -> str:
    payload = {"task": task, "provider": "fal", "model": app_id, "request_id": request_id,
               "arguments": arguments, "response": data, "files": [asdict(f) for f in files], "usage": usage,
               "elapsed_s": round(elapsed, 2), "status": status, "error": error, "ts": time.time()}
    digest = hashlib.sha256(json.dumps(arguments, sort_keys=True, default=str).encode()).hexdigest()[:16]
    rel = f"llm_logs/{task or 'fal'}/{int(time.time())}_{digest}.json"
    p = storage.abspath(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return rel


def _ext(f: FalFile) -> str:
    if f.file_name and "." in f.file_name:
        return "." + f.file_name.rsplit(".", 1)[1].lower()
    tail = f.url.split("?", 1)[0].rsplit("/", 1)[-1]
    if "." in tail:
        return "." + tail.rsplit(".", 1)[1].lower()
    return mimetypes.guess_extension(f.content_type or "") or ".bin"


# --------------------------------------------------------------------------- base with shared run()
class _FalBase:
    def submit(self, app_id: str, arguments: dict) -> str: ...

    def status(self, app_id: str, request_id: str) -> str: ...

    def result(self, app_id: str, request_id: str) -> dict: ...

    def cancel(self, app_id: str, request_id: str) -> None: ...

    def _download(self, f: FalFile, dest_rel: str) -> None: ...

    def run(self, app_id: str, arguments: dict, *, task: str, download_dir: str | None = None,
            timeout_s: float | None = None) -> FalResult:
        cfg = fal_settings()
        ccfg = cfg["client"]
        timeout_s = timeout_s or ccfg["run_timeout_sec"]
        t0 = time.monotonic()
        request_id, data, files = "", {}, []
        try:
            request_id = self.submit(app_id, arguments)
            while True:
                st = self.status(app_id, request_id)
                if st == "completed":
                    break
                if time.monotonic() - t0 > timeout_s:
                    try:
                        self.cancel(app_id, request_id)
                    except Exception:  # cancel is best effort
                        pass
                    raise FalError(f"{app_id} did not finish within {timeout_s:.0f} s", kind="timeout")
                time.sleep(ccfg["poll_interval_sec"])
            data = self.result(app_id, request_id)
            files = find_files(data)
            if download_dir:
                for i, f in enumerate(files):
                    rel = f"{download_dir.rstrip('/')}/{task or 'fal'}_{request_id[:12] or 'req'}_{i}{_ext(f)}"
                    self._download(f, rel)
                    f.local_path = rel
        except FalError as e:
            elapsed = time.monotonic() - t0
            _archive(task, app_id, arguments, request_id, data, files, {}, elapsed, "failed", str(e))
            raise
        elapsed = time.monotonic() - t0
        usage = estimate_cost(app_id, arguments, data, cfg["pricing"])
        log = _archive(task, app_id, arguments, request_id, data, files, usage, elapsed, "completed")
        return FalResult(request_id=request_id, app_id=app_id, data=data, files=files, elapsed_s=elapsed,
                         usage=usage, log_path=log)


# --------------------------------------------------------------------------- real client
class FalClient(_FalBase):
    def __init__(self, key: str):
        if not key:
            raise FalError("FAL_KEY is not set", kind="missing_key")
        import fal_client  # imported lazily so processes without it still import this module

        ccfg = fal_settings()["client"]
        self._fal = fal_client
        self._client = fal_client.SyncClient(key=key, default_timeout=ccfg["http_timeout_sec"])
        self._retries = ccfg["max_retries"]
        self._backoff = ccfg["retry_backoff_sec"]
        self._dl_timeout = ccfg["download_timeout_sec"]
        # fal stores request payloads for 90 days unless told otherwise (KVKK: opt out)
        self._headers = {} if ccfg.get("store_io", False) else {"X-Fal-Store-IO": "0"}

    def _call(self, fn: Callable, *args, **kwargs):
        for attempt in range(self._retries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                err = _classify(e)
                if err.kind in ("rate_limited", "unreachable") and attempt < self._retries:
                    time.sleep(self._backoff * 2 ** attempt)
                    continue
                raise err from e
        raise AssertionError("unreachable")  # pragma: no cover

    def submit(self, app_id: str, arguments: dict) -> str:
        return self._call(self._client.submit, app_id, arguments=arguments, headers=self._headers).request_id

    def status(self, app_id: str, request_id: str) -> str:
        st = self._call(self._client.status, app_id, request_id, with_logs=False)
        name = type(st).__name__
        if name == "Completed" and getattr(st, "error", None):
            raise FalError(f"{app_id} failed: {getattr(st, 'error_type', '') or ''} {st.error}"[:500], kind="failed")
        return {"Queued": "queued", "InProgress": "in_progress", "Completed": "completed"}.get(name, name.lower())

    def result(self, app_id: str, request_id: str) -> dict:
        return self._call(self._client.result, app_id, request_id)

    def cancel(self, app_id: str, request_id: str) -> None:
        self._client.cancel(app_id, request_id)

    def _download(self, f: FalFile, dest_rel: str) -> None:
        dest = storage.abspath(dest_rel)
        dest.parent.mkdir(parents=True, exist_ok=True)

        def fetch():
            with httpx.stream("GET", f.url, timeout=self._dl_timeout, follow_redirects=True) as r:
                if r.status_code != 200:
                    raise httpx.HTTPStatusError(f"download HTTP {r.status_code}", request=r.request, response=r)
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in r.iter_bytes():
                        fh.write(chunk)
                tmp.replace(dest)

        self._call(fetch)
        f.size = dest.stat().st_size


def _classify(e: Exception) -> FalError:
    if isinstance(e, FalError):
        return e
    status = getattr(e, "status_code", None)  # fal_client.FalClientHTTPError
    resp = getattr(e, "response", None)
    if status is None and resp is not None:
        status = getattr(resp, "status_code", None)
    if type(e).__name__ == "FalClientTimeoutError":
        return FalError(f"fal timed out: {str(e)[:300]}", kind="timeout")
    msg = str(e)[:400]
    if status == 429:
        return FalError(f"fal rate-limited: {msg}", kind="rate_limited")
    if status in (401, 403):
        return FalError("fal rejected the key", kind="auth")
    if status is not None and status >= 500:
        return FalError(f"fal server error {status}: {msg}", kind="unreachable")
    if status is not None:
        return FalError(f"fal request rejected ({status}): {msg}", kind="rejected")
    if isinstance(e, httpx.TransportError | ConnectionError | TimeoutError):
        return FalError(f"fal unreachable: {type(e).__name__}: {msg}", kind="unreachable")
    return FalError(f"fal call failed: {type(e).__name__}: {msg}", kind="failed")


# --------------------------------------------------------------------------- fake for tests
class FakeFal(_FalBase):
    """Deterministic stand-in. ``responders[app_id]`` is a result dict or ``callable(arguments) -> dict``;
    ``files[app_id]`` is the bytes (or a Path) written for every file found in the result. ``fail``
    raises a FalError on submit; ``steps`` is the number of status polls before completion."""

    def __init__(self, responders: dict[str, dict | Callable[[dict], dict]] | None = None,
                 files: dict[str, bytes | Path] | None = None, *, fail: FalError | None = None, steps: int = 1):
        self.responders = responders or {}
        self.file_bytes = files or {}
        self.fail = fail
        self.steps = steps
        self.calls: list[dict] = []
        self._pending: dict[str, dict] = {}

    def submit(self, app_id: str, arguments: dict) -> str:
        self.calls.append({"app_id": app_id, "arguments": dict(arguments)})
        if self.fail is not None:
            raise self.fail
        if app_id not in self.responders:
            raise FalError(f"FakeFal has no responder for {app_id}", kind="rejected")
        rid = f"fake-{len(self.calls):04d}"
        self._pending[rid] = {"app_id": app_id, "arguments": arguments, "polls": 0}
        return rid

    def status(self, app_id: str, request_id: str) -> str:
        p = self._pending[request_id]
        p["polls"] += 1
        return "completed" if p["polls"] >= self.steps else "in_progress"

    def result(self, app_id: str, request_id: str) -> dict:
        r = self.responders[app_id]
        return r(self._pending[request_id]["arguments"]) if callable(r) else json.loads(json.dumps(r))

    def cancel(self, app_id: str, request_id: str) -> None:
        self._pending.pop(request_id, None)

    def _download(self, f: FalFile, dest_rel: str) -> None:
        app_id = next((c["app_id"] for c in reversed(self.calls)), "")
        src = self.file_bytes.get(app_id, b"FAKE")
        data = src.read_bytes() if isinstance(src, Path) else src
        dest = storage.abspath(dest_rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        f.size = len(data)


# --------------------------------------------------------------------------- access
_override: _FalBase | None = None


def set_fal_override(client: _FalBase | None) -> None:
    global _override
    _override = client


def fal_key() -> str:
    return getattr(get_env(), "fal_key", "") or ""


def get_fal() -> _FalBase:
    if _override is not None:
        return _override
    return FalClient(fal_key())


def enabled() -> bool:
    """True when Fal can be used (key set, or a test override). Callers fall back without errors otherwise."""
    return _override is not None or bool(fal_key())


def download(url: str, dest_rel: str, *, content_type: str = "") -> FalFile:
    """Download one fal media URL into storage (``dest_rel`` is storage-relative); for URLs kept from an
    earlier result. ``run(download_dir=...)`` already downloads every result file."""
    f = FalFile(url=url, content_type=content_type)
    get_fal()._download(f, dest_rel)
    f.local_path = dest_rel
    return f
