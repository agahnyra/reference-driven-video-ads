"""Migration up/down is reversible."""
import os
import subprocess

from sqlalchemy import inspect

BACKEND = os.path.dirname(os.path.dirname(__file__))


def _alembic(url: str, *args: str) -> None:
    subprocess.run(["alembic", "-x", f"db_url={url}", *args], check=True, cwd=BACKEND, capture_output=True)


def test_downgrade_base_then_upgrade_head(db_url):
    from app.core.db import get_engine
    from app.models import ERD_TABLES

    get_engine().dispose()
    _alembic(db_url, "downgrade", "base")
    left = set(inspect(get_engine()).get_table_names()) & set(ERD_TABLES.values())
    assert not left, f"tables survived downgrade: {left}"
    _alembic(db_url, "upgrade", "head")
    get_engine().dispose()
    assert set(ERD_TABLES.values()) <= set(inspect(get_engine()).get_table_names())
