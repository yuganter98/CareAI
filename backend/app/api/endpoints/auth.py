from fastapi import APIRouter, Depends, HTTPException, Request, status, Response
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from fastapi.security import OAuth2PasswordRequestForm
from typing import Any

from app.db.session import get_db
from app.db.models import User
from app.schemas.user import UserCreate, UserResponse
from app.core.security import get_password_hash, verify_password, create_access_token
from app.core.config import settings
from app.core.cookies import clear_auth_cookie, set_auth_cookie
from app.core.rate_limit import limiter

router = APIRouter()

# Per IP, not per user: there is no user yet, and the thing being limited
# is someone enumerating or mass-creating accounts.
@router.post("/register", response_model=UserResponse)
@limiter.limit(settings.RATE_LIMIT_REGISTER)
async def register(
    request: Request,
    user_in: UserCreate,
    db: AsyncSession = Depends(get_db)
) -> Any:
    # Check if user already exists
    result = await db.execute(select(User).where(User.email == user_in.email))
    if result.scalars().first():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The user with this email already exists in the system.",
        )

    # Create the user using proper hashing
    user = User(
        name=user_in.name,
        email=user_in.email,
        password_hash=get_password_hash(user_in.password),
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user

# The endpoint brute force actually targets. Keyed on the address, since
# the caller is by definition not authenticated yet.
@router.post("/login")
@limiter.limit(settings.RATE_LIMIT_LOGIN)
async def login(
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
    form_data: OAuth2PasswordRequestForm = Depends()
) -> Any:
    """
    OAuth2 compatible token login.
    Sets an httpOnly cookie instead of returning the token in the body.
    """
    result = await db.execute(select(User).where(User.email == form_data.username))
    user = result.scalars().first()

    if not user or not verify_password(form_data.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
        )

    access_token = create_access_token(subject=str(user.id))
    set_auth_cookie(response, access_token)
    return {"message": "Login successful"}

@router.post("/logout")
async def logout(response: Response) -> Any:
    # Same attributes as the cookie was set with, or the browser keeps it
    # and the user is still logged in. See app/core/cookies.py.
    clear_auth_cookie(response)
    return {"message": "Logged out"}
