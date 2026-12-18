"""Create .env from .env.example and report which features the keys enable.

Usage: python scripts/setup_env.py [--env PATH]

If .env does not exist, it is copied from .env.example and the local secrets (database password, JWT
secret, admin password) are generated. An existing .env is never modified. Key values are never printed.
Stdlib only, so it runs on the host before any container exists.
"""
from __future__ import annotations

import argparse
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ("POSTGRES_PASSWORD", "JWT_SECRET", "ADMIN_PASSWORD")

FEATURES = [
    ("Panel, database, tests", ("POSTGRES_PASSWORD", "JWT_SECRET", "ADMIN_EMAIL", "ADMIN_PASSWORD"), "all"),
    ("Clip analysis and planning", ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "GLM_API_KEY"), "any"),
    ("Voiceover and generated music", ("FAL_KEY",), "all"),
    ("Direct ElevenLabs voiceover", ("ELEVENLABS_API_KEY",), "all"),
    ("Sound-effect library", ("FREESOUND_API_KEY",), "all"),
    ("Reddit references", ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET"), "all"),
    ("X references", ("X_BEARER_TOKEN",), "all"),
    ("Meta Ad Library references", ("META_ADLIB_ACCESS_TOKEN",), "all"),
]


def parse(text: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        env[key.strip()] = re.sub(r"\s+#.*$", "", val).strip().strip('"').strip("'")
    return env


def create(path: Path) -> None:
    lines = []
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        key = line.split("=", 1)[0].strip()
        if key in GENERATED and line.strip() == f"{key}=":
            line = f"{key}={secrets.token_urlsafe(24)}"
        lines.append(line)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Created {path.name} with generated local secrets.")
    print("Sign in with ADMIN_EMAIL and ADMIN_PASSWORD from that file; add GEMINI_API_KEY to analyse footage.")


def report(env: dict[str, str]) -> bool:
    ok = True
    for name, keys, rule in FEATURES:
        present = [bool(env.get(k)) for k in keys]
        on = all(present) if rule == "all" else any(present)
        print(f"  {'on ' if on else 'off'}  {name}")
        if name == "Panel, database, tests" and not on:
            ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--env", default=str(ROOT / ".env"))
    path = Path(ap.parse_args().env)
    if not path.exists():
        create(path)
    print(f"Features enabled by {path.name}:")
    if not report(parse(path.read_text(encoding="utf-8"))):
        print("The local secrets are missing: fill them in or delete the file and run this script again.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
