"""Minting, listing and revoking the API tokens the MCP server authenticates with.

These endpoints are reached with the ordinary login cookie, not with a token:
a token cannot mint another token. That keeps the blast radius of a leaked
token to reading one patient's data, rather than letting its holder issue
fresh credentials that survive the original being revoked.
"""
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.core.api_tokens import TOKEN_PREFIX, create_token, revoke_token
from app.db.models import ApiToken, User
from app.db.session import get_db

router = APIRouter()


class TokenCreateRequest(BaseModel):
    name: str = Field(
        default="unnamed",
        max_length=120,
        description="A label for where this token will live, e.g. 'Claude Desktop, laptop'.",
    )


class TokenCreateResponse(BaseModel):
    id: str
    name: str
    token: str = Field(description="The plaintext token. Shown once and never again.")
    created_at: str
    how_to_use: str


@router.post("", response_model=TokenCreateResponse,
             status_code=status.HTTP_201_CREATED)
async def mint_token(
    payload: TokenCreateRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Create an API token for the logged-in user.

    The plaintext is in this response and nowhere else: only its SHA-256 is
    stored. If it is lost, revoke it and mint another.
    """
    row, plaintext = await create_token(db, current_user, payload.name)
    return {
        "id": str(row.id),
        "name": row.name,
        "token": plaintext,
        "created_at": row.created_at.isoformat(),
        "how_to_use": (
            "Set CAREAI_API_TOKEN to this value in your MCP client's "
            "configuration. It is shown only once; store it as you would a "
            "password. See docs/mcp-server.md."
        ),
    }


@router.get("", response_model=List[Dict[str, Any]])
async def list_tokens(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """The user's tokens, revoked ones included. Never the plaintext.

    `prefix` is the only part of the secret shown, so a user with several
    tokens can tell which is which when revoking one.
    """
    result = await db.execute(
        select(ApiToken)
        .where(ApiToken.user_id == current_user.id)
        .order_by(ApiToken.created_at.desc())
    )
    return [
        {
            "id": str(row.id),
            "name": row.name,
            "preview": f"{TOKEN_PREFIX}{row.prefix}...",
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "last_used_at": row.last_used_at.isoformat() if row.last_used_at else None,
            "revoked_at": row.revoked_at.isoformat() if row.revoked_at else None,
            "active": row.revoked_at is None,
        }
        for row in result.scalars().all()
    ]


@router.delete("/{token_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke(
    token_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    """Revoke one of the user's tokens.

    404 covers both "no such token" and "not yours", so a valid id belonging
    to another account is indistinguishable from one that does not exist.
    """
    if not await revoke_token(db, current_user, token_id):
        raise HTTPException(status_code=404, detail="Token not found.")
