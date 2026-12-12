"""Tests verifying Pydantic v2 migration of examples/legacy_app/models.py."""

import pytest

from examples.legacy_app.models import UserModel, serialize_user


def test_user_model_uses_pydantic_v2_config_and_validator() -> None:
    # Fails until class Config -> model_config = ConfigDict(from_attributes=True)
    assert UserModel.model_config.get("from_attributes") is True

    # Fails if @validator was not migrated to @field_validator
    assert hasattr(UserModel, "__pydantic_decorators__")
    assert len(UserModel.__pydantic_decorators__.field_validators) == 1

    user = UserModel(username="alice", email="  ALICE@Example.COM ")
    assert user.email == "alice@example.com"
    assert serialize_user(user) == {"username": "alice", "email": "alice@example.com"}

    with pytest.raises(ValueError):
        UserModel(username="bob", email="invalid-email")
