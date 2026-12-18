"""Create the first admin from ADMIN_EMAIL/ADMIN_PASSWORD when no user exists."""
from sqlalchemy import func, select

from app.core.config import get_env
from app.core.db import SessionLocal
from app.core.security import hash_password
from app.models import User


def ensure_admin() -> None:
    env = get_env()
    if not env.admin_email or not env.admin_password:
        return
    with SessionLocal() as db:
        if db.scalar(select(func.count()).select_from(User)):
            return
        db.add(User(full_name="Administrator", email=env.admin_email.lower(), role="admin",
                    password_hash=hash_password(env.admin_password)))
        db.commit()
