"""F0 routes: health, auth (UC27), users (UC27), categories, projects, briefs (UC01), settings (UC28)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import admin_only, current_user, editor, get_project_or_404
from app.core import rules
from app.core.db import get_db
from app.core.queue import redis_conn
from app.core.security import create_access_token, hash_password, verify_password
from app.models import Brief, Category, Project, User
from app.p1_brief import service as brief_service
from app.p1_brief.schemas import (
    BrandKit,
    BrandKitOut,
    BrandKitPreview,
    BriefIn,
    BriefOut,
    BriefPatch,
    CategoryIn,
    CategoryOut,
    CategoryPatch,
    LoginIn,
    ProjectIn,
    ProjectOut,
    ProjectPatch,
    TokenOut,
    UserCreate,
    UserOut,
    UserPatch,
)
from app.p3_analysis.roles import brief_change_affects_roles, recompute_project_roles

router = APIRouter(prefix="/api")


# ----------------------------------------------------------------- health
@router.get("/health")
def health(db: Session = Depends(get_db)):
    db_ok = redis_ok = False
    try:
        db.execute(text("select 1"))
        db_ok = True
    except Exception:
        pass
    try:
        redis_ok = bool(redis_conn().ping())
    except Exception:
        pass
    return {"status": "ok" if db_ok and redis_ok else "degraded", "db": db_ok, "redis": redis_ok}


# ----------------------------------------------------------------- auth & users (UC27)
@router.post("/auth/login", response_model=TokenOut)
def login(body: LoginIn, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if user is None or not user.is_active or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "invalid email or password")
    return TokenOut(access_token=create_access_token(user.user_id, user.role), user=UserOut.model_validate(user))


@router.get("/auth/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return user


@router.get("/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db), _: User = Depends(admin_only)):
    return db.scalars(select(User).order_by(User.user_id)).all()


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(body: UserCreate, db: Session = Depends(get_db), _: User = Depends(admin_only)):
    user = User(full_name=body.full_name, email=body.email.lower(), role=body.role,
                password_hash=hash_password(body.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError as e:
        db.rollback()
        raise HTTPException(409, "email already exists") from e
    db.refresh(user)
    return user


@router.patch("/users/{user_id}", response_model=UserOut)
def patch_user(user_id: int, body: UserPatch, db: Session = Depends(get_db), me_: User = Depends(admin_only)):
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(404, "user not found")
    changes = body.model_dump(exclude_unset=True)
    if user.user_id == me_.user_id and (changes.get("is_active") is False or changes.get("role", "admin") != "admin"):
        raise HTTPException(422, "an admin cannot deactivate or demote themselves")
    if "password" in changes:
        user.password_hash = hash_password(changes.pop("password"))
    for k, v in changes.items():
        setattr(user, k, v)
    db.commit()
    db.refresh(user)
    return user


# ----------------------------------------------------------------- categories
@router.get("/categories", response_model=list[CategoryOut])
def list_categories(db: Session = Depends(get_db), _: User = Depends(current_user)):
    return db.scalars(select(Category).order_by(Category.name)).all()


@router.post("/categories", response_model=CategoryOut, status_code=201)
def create_category(body: CategoryIn, db: Session = Depends(get_db), _: User = Depends(editor)):
    cat = Category(**body.model_dump())
    db.add(cat)
    try:
        db.commit()
    except IntegrityError as e:
        db.rollback()
        raise HTTPException(409, "category name already exists") from e
    db.refresh(cat)
    return cat


@router.patch("/categories/{category_id}", response_model=CategoryOut)
def patch_category(category_id: int, body: CategoryPatch, db: Session = Depends(get_db),
                   _: User = Depends(editor)):
    cat = db.get(Category, category_id)
    if cat is None:
        raise HTTPException(404, "category not found")
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(cat, k, v)
    db.commit()
    db.refresh(cat)
    return cat


# ----------------------------------------------------------------- projects
@router.get("/projects", response_model=list[ProjectOut])
def list_projects(db: Session = Depends(get_db), _: User = Depends(current_user)):
    return db.scalars(select(Project).order_by(Project.project_id.desc())).all()


@router.post("/projects", response_model=ProjectOut, status_code=201)
def create_project(body: ProjectIn, db: Session = Depends(get_db), user: User = Depends(editor)):
    if db.get(Category, body.category_id) is None:
        raise HTTPException(422, "category not found")
    p = Project(name=body.name, category_id=body.category_id, user_id=user.user_id, description=body.description,
                facts=body.facts)
    db.add(p)
    db.commit()
    db.refresh(p)
    return p


@router.get("/projects/{project_id}", response_model=ProjectOut)
def get_project(project_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    return get_project_or_404(db, project_id)


@router.patch("/projects/{project_id}", response_model=ProjectOut)
def patch_project(project_id: int, body: ProjectPatch, db: Session = Depends(get_db), _: User = Depends(editor)):
    """Name and project information (Ç-34): description and the verified facts. An empty value clears a field."""
    p = get_project_or_404(db, project_id)
    for k, v in body.model_dump(exclude_unset=True).items():
        if k == "name" and v is None:
            raise HTTPException(422, "name cannot be empty")
        setattr(p, k, v)
    db.commit()
    db.refresh(p)
    return p


@router.get("/projects/{project_id}/brand-kit", response_model=BrandKitOut)
def get_brand_kit(project_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    return brief_service.brand_kit_out(get_project_or_404(db, project_id))


@router.put("/projects/{project_id}/brand-kit", response_model=BrandKitOut)
def put_brand_kit(project_id: int, body: BrandKit, db: Session = Depends(get_db), _: User = Depends(editor)):
    """Deviation Ç-20/Ç-21/Ç-23: look preset, text style, brand colours, logo, manual intro/outro clips, end card."""
    return brief_service.set_brand_kit(db, get_project_or_404(db, project_id), body)


@router.post("/projects/{project_id}/brand-kit/preview")
def preview_brand_kit(project_id: int, body: BrandKitPreview, db: Session = Depends(get_db),
                      _: User = Depends(current_user)):
    """F3x-2: still PNG of a text style or an end card with the (unsaved) brand kit, drawn by the render code."""
    from fastapi import Response

    from app.p5_render.preview import brand_kit_preview_png

    project = get_project_or_404(db, project_id)
    if body.aspect_ratio not in rules.load_settings("render").get("formats"):
        raise HTTPException(422, f"unknown aspect ratio {body.aspect_ratio}")
    if body.text_style and body.text_style not in rules.load_settings("text_styles").get("styles"):
        raise HTTPException(422, f"unknown text style {body.text_style}")
    if body.end_card_variant and body.end_card_variant not in rules.load_settings("end_cards").get("variants"):
        raise HTTPException(422, f"unknown end-card variant {body.end_card_variant}")
    return Response(brand_kit_preview_png(db, project, body), media_type="image/png")


# ----------------------------------------------------------------- briefs (UC01, DFD 1.0)
@router.get("/projects/{project_id}/briefs", response_model=list[BriefOut])
def list_briefs(project_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    get_project_or_404(db, project_id)
    return db.scalars(select(Brief).where(Brief.project_id == project_id).order_by(Brief.brief_id)).all()


@router.post("/projects/{project_id}/briefs", response_model=BriefOut, status_code=201)
def create_brief(project_id: int, body: BriefIn, db: Session = Depends(get_db), _: User = Depends(editor)):
    b = brief_service.create_brief(db, get_project_or_404(db, project_id), body)
    recompute_project_roles(db, project_id)  # Ç-10: role scores follow the latest brief's goal
    db.refresh(b)
    return b


@router.get("/briefs/{brief_id}", response_model=BriefOut)
def get_brief(brief_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    b = db.get(Brief, brief_id)
    if b is None:
        raise HTTPException(404, "brief not found")
    return b


@router.patch("/briefs/{brief_id}", response_model=BriefOut)
def patch_brief(brief_id: int, body: BriefPatch, db: Session = Depends(get_db), _: User = Depends(editor)):
    b = db.get(Brief, brief_id)
    if b is None:
        raise HTTPException(404, "brief not found")
    b = brief_service.update_brief(db, b, body)
    if brief_change_affects_roles(body.model_dump(exclude_unset=True)):  # Ç-10: goal or profile only
        recompute_project_roles(db, b.project_id)
    db.refresh(b)
    return b


# ----------------------------------------------------------------- settings (UC28, D8)
@router.get("/settings")
def list_settings(_: User = Depends(current_user)):
    return rules.list_settings()


@router.get("/settings/{name}")
def get_settings(name: str, _: User = Depends(current_user)):
    try:
        return rules.read_document(name)
    except FileNotFoundError as e:
        raise HTTPException(404, "settings file not found") from e


@router.put("/settings/{name}")
def put_settings(name: str, doc: dict, _: User = Depends(admin_only)):
    try:
        return rules.write_document(name, doc)
    except FileNotFoundError as e:
        raise HTTPException(404, "settings file not found") from e
    except rules.RuleConfigError as e:
        raise HTTPException(422, str(e)) from e
