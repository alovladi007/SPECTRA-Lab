"""bootstrap_admin.create_admin — the production first-admin path.

seed_demo refuses ENVIRONMENT=production, so this command is the ONLY way
to create the first admin in a prod database. Pin its safety properties:
creates org+admin, refuses a second admin, validates inputs.
"""

import pytest

from bootstrap_admin import create_admin
from services.shared.db.models import Organization, User, UserRole


def test_creates_org_and_admin(db_session):
    summary = create_admin(db_session, "Prod Fab", "boss@prodfab.example", "a-long-password-123")
    assert summary["created_org"] is True
    org = db_session.query(Organization).filter_by(name="Prod Fab").one()
    user = db_session.query(User).filter_by(organization_id=org.id).one()
    assert user.role == UserRole.ADMIN
    assert user.email == "boss@prodfab.example"
    assert user.password_hash and user.password_hash != "a-long-password-123"


def test_refuses_second_admin(db_session):
    create_admin(db_session, "Prod Fab", "boss@prodfab.example", "a-long-password-123")
    with pytest.raises(ValueError, match="already has an admin"):
        create_admin(db_session, "Prod Fab", "other@prodfab.example", "another-long-pass-456")


def test_rejects_bad_inputs(db_session):
    with pytest.raises(ValueError, match="valid email"):
        create_admin(db_session, "X Fab", "not-an-email", "a-long-password-123")
    with pytest.raises(ValueError, match="at least 12"):
        create_admin(db_session, "X Fab", "a@b.co", "short")
    with pytest.raises(ValueError, match="not be empty"):
        create_admin(db_session, "   ", "a@b.co", "a-long-password-123")
