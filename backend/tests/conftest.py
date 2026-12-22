from __future__ import annotations

import os
import subprocess
import uuid

import pytest
from sqlalchemy import text

from app.core.config import get_env


def _test_url() -> str:
    url = get_env().test_database_url
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    return url


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    """Tests never write into the real storage volume (ids restart at 1 in the test database)."""
    from app.core import storage

    root = tmp_path / "storage"
    root.mkdir()
    monkeypatch.setattr(storage, "root", lambda: root)
    return root


@pytest.fixture(autouse=True)
def no_n13_comprehension(request, monkeypatch):
    """The n13_comprehension check flags a plan whose headlines and voice name neither the category by 3 s nor the
    brand by 5 s (render N-13, a recommendation). Fixture plans are built from fake clips and fake headlines, so the
    check is off unless a test asks for it (@pytest.mark.n13); its rules are tested in test_n13_comprehension."""
    if request.node.get_closest_marker("n13") is None:
        from app.p4_planning import service

        monkeypatch.setattr(service, "comprehension_of", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def isolated_cost_ledger(monkeypatch):
    """Tests never count into (or reset) the shared Redis LLM cost ledger: analysis runs open the media's cost
    scope and test media ids collide with real ones."""
    from app.core.llm import budget

    ledger = budget.MemoryLedger()
    monkeypatch.setattr(budget, "default_ledger", lambda: ledger)
    return ledger


@pytest.fixture(autouse=True)
def isolated_queue(monkeypatch):
    """Jobs a test enqueues never reach the running workers: test ids collide with real plans."""
    from rq import Queue

    from app.core import queue as q

    monkeypatch.setattr(q, "queue", lambda name="default": Queue("pytest", connection=q.redis_conn()))
    yield
    Queue("pytest", connection=q.redis_conn()).delete(delete_jobs=True)


def _run_database(base_url: str):
    """One throwaway database per pytest run, so parallel test runs never truncate each other's tables or
    deadlock. Set TEST_DB_SHARED=1 to use the configured database instead."""
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url

    base = make_url(base_url)
    name = f"{base.database}_run_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    admin = create_engine(base, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    return admin, name, base.set(database=name).render_as_string(hide_password=False)


@pytest.fixture(scope="session")
def db_url():
    url = _test_url()
    admin = name = None
    if os.environ.get("TEST_DB_SHARED") != "1":
        admin, name, url = _run_database(url)
    try:
        subprocess.run(["alembic", "-x", f"db_url={url}", "upgrade", "head"], check=True,
                       cwd=os.path.dirname(os.path.dirname(__file__)), capture_output=True)
        from app.core import db as dbmod

        dbmod.set_engine(url)
        yield url
    finally:
        if admin is not None:
            from app.core import db as dbmod

            dbmod.get_engine().dispose()
            with admin.connect() as conn:
                conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            admin.dispose()


@pytest.fixture()
def db(db_url):
    import app.models  # noqa: F401  (registers all tables on Base.metadata)
    from app.core.db import Base, SessionLocal, get_engine

    # schema-qualified so that tables outside `public` (the `evaluation` schema) are truncated too
    tables = ", ".join(f'"{t.schema}"."{t.name}"' if t.schema else f'"{t.name}"'
                       for t in reversed(Base.metadata.sorted_tables))
    with get_engine().begin() as conn:
        conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    s = SessionLocal()
    yield s
    s.close()


@pytest.fixture()
def client(db):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def make_user(db):
    from app.core.security import hash_password
    from app.models import User

    def _make(role: str = "creative", email: str | None = None, password: str = "password123") -> User:
        u = User(full_name=f"{role} user", email=email or f"{role}@test.local", role=role,
                 password_hash=hash_password(password))
        db.add(u)
        db.commit()
        db.refresh(u)
        return u

    return _make


@pytest.fixture()
def auth(client, make_user):
    def _auth(role: str = "creative") -> dict:
        u = make_user(role)
        r = client.post("/api/auth/login", json={"email": u.email, "password": "password123"})
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    return _auth
