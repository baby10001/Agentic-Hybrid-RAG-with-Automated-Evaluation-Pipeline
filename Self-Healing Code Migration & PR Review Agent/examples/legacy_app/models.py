"""Legacy Pydantic v1 user models requiring migration to Pydantic v2."""

from pydantic import BaseModel, validator


class UserModel(BaseModel):
    username: str
    email: str

    class Config:
        orm_mode = True

    @validator("email")
    def validate_email(cls, value: str) -> str:
        if "@" not in value:
            raise ValueError("Invalid email address")
        return value.strip().lower()


def serialize_user(user: UserModel) -> dict:
    return user.dict()
