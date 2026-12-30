"""Real SQLite accounts for the isolated process-control routers."""

from uuid import UUID, uuid4
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from app.auth import Role
from services.shared.db.deps import get_db
from services.shared.db.models import User, UserRole

ACTORS = {role: str(uuid4()) for role in Role}
ORGANIZATION = str(uuid4())


def install_directory(app):
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    User.__table__.create(engine)
    with Session(engine) as db:
        for role, actor in ACTORS.items():
            db.add(
                User(
                    id=UUID(actor),
                    organization_id=UUID(ORGANIZATION),
                    name=role.value,
                    email=role.value + "@test.local",
                    is_active=True,
                    role=UserRole.TECHNICIAN if role == Role.OPERATOR else UserRole(role.value),
                )
            )
        db.commit()

    def account_session():
        with Session(engine) as db:
            yield db

    app.dependency_overrides[get_db] = account_session
    return engine
