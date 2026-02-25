"""JWT creation and validation for auth."""
import time
from typing import Optional

from jose import JWTError, jwt
from config import settings


def create_access_token(
    email: str,
    role: str,
    doctor_id: Optional[int] = None,
) -> str:
    """Create a JWT with email, role, and optional doctor_id. Used after login."""
    now = int(time.time())
    expire = now + (settings.JWT_EXPIRE_MINUTES * 60)
    payload = {
        "sub": email,
        "role": role,
        "exp": expire,
        "iat": now,
    }
    if doctor_id is not None:
        payload["doctor_id"] = int(doctor_id)
    return jwt.encode(
        payload,
        settings.SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )


def decode_token(token: str) -> Optional[dict]:
    """Decode and validate JWT. Returns payload dict or None if invalid."""
    try:
        return jwt.decode(
            token,
            settings.SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
        )
    except JWTError:
        return None
