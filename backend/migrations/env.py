from alembic import context
from sqlalchemy import create_engine, pool

import app.models  # noqa: F401  (registers all ERD entities)
from app.core.config import get_env
from app.core.db import Base

target_metadata = Base.metadata


def url() -> str:
    return context.get_x_argument(as_dictionary=True).get("db_url") or get_env().database_url


def run_offline() -> None:
    context.configure(url=url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_online() -> None:
    engine = create_engine(url(), poolclass=pool.NullPool)
    with engine.connect() as conn:
        context.configure(connection=conn, target_metadata=target_metadata, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


run_offline() if context.is_offline_mode() else run_online()
