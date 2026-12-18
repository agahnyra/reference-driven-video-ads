"""Check the competitor-collector keys (Reddit, X, Meta Ad Library) without ever printing their values.

Usage:
    python scripts/check_platform_keys.py                 # presence only, reads ./.env (no network)
    python scripts/check_platform_keys.py --live          # + one cheap official identity call per platform
    python scripts/check_platform_keys.py --from-environ  # read os.environ instead of .env (api container)

Live calls (only with --live, only for platforms whose keys are present):
- Reddit: app-only token request (POST /api/v1/access_token, grant_type=client_credentials). Free.
- X: GET /2/users/by/username/XDevelopers. Billed as one "User: Read" (about USD 0.010) on pay-per-use.
- Meta: GET /{version}/ads_archive with limit=1 (verifies identity confirmation + Ad Library access) and, when
  META_APP_ID and META_APP_SECRET are set, GET /debug_token to show the token expiry date. Free.

Research and setup steps:. Stdlib only, so it runs on the host as well.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from base64 import b64encode
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_GRAPH_VERSION = "v25.0"  # keep in sync with app/p7_references/collectors/meta_ad_library.py
DEFAULT_REDDIT_UA = "python:mis492-reference-collector:v0.1 (academic research)"

PLATFORMS = {
    "reddit": {"required": [["REDDIT_CLIENT_ID"], ["REDDIT_CLIENT_SECRET"]], "optional": ["REDDIT_USER_AGENT"],
               "where": "reddit.com/prefs/apps (web app/script) + approval under the Responsible Builder Policy"},
    "x": {"required": [["X_BEARER_TOKEN"]], "optional": [],
          "where": "console.x.com -> project/app -> Keys and tokens -> Bearer Token (pay-per-use credits needed)"},
    "meta_ad_library": {
        "required": [["META_ACCESS_TOKEN", "META_ADLIB_ACCESS_TOKEN"]],
        "optional": ["META_APP_ID", "META_APP_SECRET", "META_GRAPH_VERSION", "META_AD_COUNTRIES"],
        "where": "facebook.com/ID (identity confirmation) + developers.facebook.com app + Graph API Explorer token",
    },
}


def load_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.is_file():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = re.sub(r"\s+#.*$", "", val).strip().strip('"').strip("'")
        env[key.strip()] = val
    return env


class Redactor:
    """Replaces every secret value that might be echoed in an API error message."""

    def __init__(self, env: dict[str, str]) -> None:
        names = ("CLIENT_SECRET", "CLIENT_ID", "TOKEN", "APP_SECRET")
        self.values = sorted({v for k, v in env.items() if v and len(v) >= 6 and any(n in k for n in names)},
                             key=len, reverse=True)

    def __call__(self, text: str) -> str:
        for v in self.values:
            text = text.replace(v, "***")
        return text


def http(method: str, url: str, headers: dict[str, str] | None = None, data: dict | None = None,
         timeout: int = 30) -> tuple[int, dict]:
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}")
        except Exception:
            return e.code, {}
    except Exception as e:  # network error: only the type, never the URL (it may hold a token)
        return 0, {"error": type(e).__name__}


def err_text(payload: dict) -> str:
    e = payload.get("error")
    if isinstance(e, dict):
        parts = [str(e.get("message") or e.get("type") or "")]
        if e.get("code") is not None:
            parts.append(f"code={e.get('code')}")
        if e.get("error_subcode") is not None:
            parts.append(f"subcode={e.get('error_subcode')}")
        return " ".join(p for p in parts if p)[:200]
    if payload.get("title") or payload.get("detail"):  # X problem JSON
        return f"{payload.get('title', '')}: {payload.get('detail', '')}"[:200]
    return str(e or payload.get("message") or payload)[:200]


def first(env: dict[str, str], names: list[str]) -> str:
    return next((env[n] for n in names if env.get(n)), "")


# --------------------------------------------------------------------------- live checks
def live_reddit(env: dict[str, str]) -> str:
    ua = env.get("REDDIT_USER_AGENT") or DEFAULT_REDDIT_UA
    basic = b64encode(f"{env['REDDIT_CLIENT_ID']}:{env['REDDIT_CLIENT_SECRET']}".encode()).decode()
    st, p = http("POST", "https://www.reddit.com/api/v1/access_token",
                 {"Authorization": f"Basic {basic}", "User-Agent": ua}, {"grant_type": "client_credentials"})
    if st == 200 and p.get("access_token"):
        return f"OK (app-only token issued, expires_in={p.get('expires_in')} s, scope={p.get('scope')})"
    return f"FAIL http={st} {err_text(p)}"


def live_x(env: dict[str, str]) -> str:
    st, p = http("GET", "https://api.x.com/2/users/by/username/XDevelopers",
                 {"Authorization": f"Bearer {env['X_BEARER_TOKEN']}"})
    if st == 200 and (p.get("data") or {}).get("id"):
        return "OK (public user lookup works; billed as 1 User: Read)"
    if st == 402:
        return "FAIL http=402 no API credits (buy pay-per-use credits in the X Developer Console)"
    return f"FAIL http={st} {err_text(p)}"


def live_meta(env: dict[str, str]) -> str:
    token = first(env, ["META_ACCESS_TOKEN", "META_ADLIB_ACCESS_TOKEN"])
    version = env.get("META_GRAPH_VERSION") or DEFAULT_GRAPH_VERSION
    q = urllib.parse.urlencode({"search_terms": "game", "ad_type": "ALL", "ad_reached_countries": '["DE"]',
                                "ad_active_status": "ALL", "fields": "id", "limit": 1, "access_token": token})
    st, p = http("GET", f"https://graph.facebook.com/{version}/ads_archive?{q}")
    out = (f"OK (ads_archive answered on {version})" if st == 200 and "data" in p
           else f"FAIL http={st} {err_text(p)} (identity confirmation / Ad Library access / token expiry?)")
    if env.get("META_APP_ID") and env.get("META_APP_SECRET"):
        dq = urllib.parse.urlencode({"input_token": token,
                                     "access_token": f"{env['META_APP_ID']}|{env['META_APP_SECRET']}"})
        st2, p2 = http("GET", f"https://graph.facebook.com/{version}/debug_token?{dq}")
        d = p2.get("data") or {}
        if st2 == 200 and d:
            exp = d.get("expires_at")
            when = ("never" if exp == 0 else datetime.fromtimestamp(exp, UTC).date().isoformat()) if exp is not None \
                else "unknown"
            out += f"; token valid={d.get('is_valid')} type={d.get('type')} expires={when}"
        else:
            out += f"; debug_token http={st2} {err_text(p2)}"
    return out


LIVE = {"reddit": live_reddit, "x": live_x, "meta_ad_library": live_meta}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default=str(Path(__file__).resolve().parents[1] / ".env"))
    ap.add_argument("--from-environ", action="store_true", help="read os.environ instead of the .env file")
    ap.add_argument("--live", action="store_true", help="make one cheap official call per configured platform")
    args = ap.parse_args()
    env = dict(os.environ) if args.from_environ else load_env_file(Path(args.env))
    redact = Redactor(env)
    ok = True
    for platform, spec in PLATFORMS.items():
        missing = [" or ".join(alts) for alts in spec["required"] if not first(env, alts)]
        present = [" or ".join(alts) for alts in spec["required"] if first(env, alts)]
        opt = ", ".join(f"{n}={'set' if env.get(n) else 'default'}" for n in spec["optional"]) or "-"
        if missing:
            print(f"[{platform}] disabled - missing: {', '.join(missing)} (get it at: {spec['where']}); "
                  f"optional: {opt}")
            continue
        print(f"[{platform}] keys present: {', '.join(present)}; optional: {opt}")
        if platform == "reddit" and "(by /u/" not in (env.get("REDDIT_USER_AGENT") or ""):
            print("  note: Reddit asks for a User-Agent like '<platform>:<app id>:<version> (by /u/<your account>)'")
        if args.live:
            res = redact(LIVE[platform](env))
            ok &= res.startswith("OK")
            print(f"  live: {res}")
    if not args.live:
        print("(presence check only; add --live for one official identity call per configured platform)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
