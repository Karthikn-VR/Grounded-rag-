"""Authentication API models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TokenResponse(BaseModel):
    """A freshly issued bearer token."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int = Field(ge=0, description="Lifetime of the token in seconds.")
    username: str
