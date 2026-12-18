"""Royalty-free audio libraries (DFD 4.0, UC07/UC08): Openverse and Freesound official APIs.

Only licenses that allow commercial use without share-alike / no-derivatives terms are returned (audio.json →
allowed_licenses, R9); every candidate carries its license, license URL and attribution text.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import httpx

from app.core.config import get_env
from app.core.rules import load_settings

UA = {"User-Agent": "mis492-video-automation/0.1 (academic project)"}


@dataclass
class TrackCandidate:
    provider: str
    external_id: str
    title: str
    license: str  # normalised code: cc0 | by | pdm
    license_url: str | None
    attribution_text: str
    download_url: str
    duration_sec: float | None
    landing_url: str | None
    category: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def normalise_license(code_or_url: str | None) -> str | None:
    """Map Openverse codes and Freesound license names/URLs to cc0 | by | pdm | other."""
    s = (code_or_url or "").strip().lower()
    if not s:
        return None
    if s in ("cc0", "pdm", "by"):
        return s
    if "publicdomain/zero" in s or "creative commons 0" in s:
        return "cc0"
    if "publicdomain/mark" in s:
        return "pdm"
    if re.search(r"licenses/by/|^attribution$|^attribution \d", s):
        return "by"
    return "other"


def allowed(license_code: str | None) -> bool:
    return license_code in load_settings("audio").get("allowed_licenses")


class OpenverseLibrary:
    name = "openverse"

    def __init__(self, client: httpx.Client | None = None):
        self.cfg = load_settings("audio").get("openverse")
        self.client = client or httpx.Client(timeout=20, headers=UA)

    def enabled(self) -> bool:
        return True  # anonymous access is allowed (rate-limited); client credentials raise the limit

    def _token(self) -> str | None:
        env = get_env()
        if not (env.openverse_client_id and env.openverse_client_secret):
            return None
        r = self.client.post(self.cfg["token_endpoint"], data={
            "client_id": env.openverse_client_id, "client_secret": env.openverse_client_secret,
            "grant_type": "client_credentials"})
        r.raise_for_status()
        return r.json().get("access_token")

    def search(self, query: str, category: str = "music", limit: int = 12) -> list[TrackCandidate]:
        headers = {}
        tok = self._token()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        # Openverse matches every query word and many records have no category, so the category is checked on the
        # result (missing = accepted) and an empty result retries with the last word dropped (query_backoff).
        words = query.split()
        results: list[dict] = []
        while words:
            params = {"q": " ".join(words), "license": self.cfg["license"], "page_size": self.cfg["page_size"]}
            r = self.client.get(self.cfg["endpoint"], params=params, headers=headers)
            r.raise_for_status()
            results = [it for it in r.json().get("results", [])
                       if not category or it.get("category") in (None, category)]
            if results or not self.cfg.get("query_backoff") or len(words) <= self.cfg.get("min_query_words", 1):
                break
            words = words[:-1]
        out = []
        for it in results:
            lic = normalise_license(it.get("license"))
            if not allowed(lic) or not it.get("url"):
                continue
            dur = it.get("duration")
            out.append(TrackCandidate(
                provider=self.name, external_id=str(it["id"]), title=it.get("title") or "untitled", license=lic,
                license_url=it.get("license_url"),
                attribution_text=it.get("attribution") or
                f"\"{it.get('title')}\" by {it.get('creator') or 'unknown'} ({lic.upper()}) via Openverse",
                download_url=it["url"], duration_sec=round(dur / 1000, 2) if isinstance(dur, int | float) else None,
                landing_url=it.get("foreign_landing_url"), category=it.get("category")))
            if len(out) >= limit:
                break
        return out


class FreesoundLibrary:
    name = "freesound"

    def __init__(self, client: httpx.Client | None = None):
        self.cfg = load_settings("audio").get("freesound")
        self.client = client or httpx.Client(timeout=20, headers=UA)

    def enabled(self) -> bool:
        return bool(get_env().freesound_api_key)

    def search(self, query: str, category: str = "", limit: int = 12) -> list[TrackCandidate]:
        if not self.enabled():
            return []
        params = {"query": query, "fields": self.cfg["fields"], "page_size": self.cfg["page_size"],
                  "filter": self.cfg["license_filter"], "token": get_env().freesound_api_key}
        r = self.client.get(self.cfg["endpoint"], params=params)
        r.raise_for_status()
        out = []
        for it in r.json().get("results", []):
            lic = normalise_license(it.get("license"))
            prev = (it.get("previews") or {}).get("preview-hq-mp3")
            if not allowed(lic) or not prev:
                continue
            out.append(TrackCandidate(
                provider=self.name, external_id=str(it["id"]), title=it.get("name") or "untitled", license=lic,
                license_url=it.get("license"),
                attribution_text=f"\"{it.get('name')}\" by {it.get('username')} (freesound.org) — {it.get('license')}",
                download_url=prev, duration_sec=it.get("duration"), landing_url=it.get("url"), category=category))
            if len(out) >= limit:
                break
        return out


def libraries() -> list:
    order = load_settings("audio").get("music")["providers"]
    known = {"openverse": OpenverseLibrary, "freesound": FreesoundLibrary}
    return [known[n]() for n in order if n in known]


def search_all(query: str, category: str = "music", limit: int | None = None) -> dict:
    cfg = load_settings("audio")
    limit = limit or cfg.get("music")["max_results"]
    # duration rules: a music bed is at least music.min_duration_sec, a sound effect at most sfx.max_duration_sec
    # (unknown durations are kept and checked again when the file is placed)
    if category == "music":
        def fits(c):
            return c.duration_sec is None or c.duration_sec >= cfg.get("music")["min_duration_sec"]
    else:
        def fits(c):
            return c.duration_sec is None or c.duration_sec <= cfg.get("sfx")["max_duration_sec"]
    results, status = [], {}
    for lib in libraries():
        if not lib.enabled():
            status[lib.name] = "disabled"
            continue
        try:
            found = [c for c in lib.search(query, category=category, limit=cfg.get("openverse")["page_size"])
                     if fits(c)][:limit]
            status[lib.name] = f"ok ({len(found)})"
            results.extend(found)
        except httpx.HTTPError as e:
            status[lib.name] = f"error: {type(e).__name__}"
    return {"query": query, "status": status, "candidates": [c.as_dict() for c in results[:limit]]}


def download(url: str, dst, client: httpx.Client | None = None) -> None:
    c = client or httpx.Client(timeout=60, headers=UA, follow_redirects=True)
    with c.stream("GET", url) as r:
        r.raise_for_status()
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
