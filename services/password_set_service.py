"""
Set-password flow: create one-time token for a new doctor, send email, validate token and set password.
Token is stored in PasswordSetTokens with 12-hour expiry; deleted after use.
"""
import secrets
import logging
from typing import Optional, Tuple

from database.db import get_connection, execute_one
from services.auth_service import hash_password
from services.email_service import send_set_password_email
from config import settings

logger = logging.getLogger(__name__)


def create_set_password_token(doctor_id: int, email: str, doctor_name: str) -> Optional[str]:
    """
    Generate a secure token, store it in PasswordSetTokens with expiry (computed in DB as GETUTCDATE() + 12h),
    and send the set-password email. Returns the token (for logging) or None if email send failed.
    """
    token = secrets.token_urlsafe(32)
    hours = max(1, getattr(settings, "SET_PASSWORD_TOKEN_EXPIRE_HOURS", 12))

    with get_connection() as conn:
        cur = conn.cursor()
        # Invalidate any existing token for this doctor
        cur.execute(
            "DELETE FROM PasswordSetTokens WHERE doctor_id = ?",
            (doctor_id,),
        )
        # Use SQL Server UTC time so expiry comparison is correct regardless of server timezone
        cur.execute(
            """
            INSERT INTO PasswordSetTokens (token, doctor_id, expires_at)
            VALUES (?, ?, DATEADD(HOUR, ?, GETUTCDATE()))
            """,
            (token, doctor_id, hours),
        )
        conn.commit()

    base_url = (settings.FRONTEND_URL or "http://localhost:3000").rstrip("/")
    set_password_link = f"{base_url}/set-password?token={token}"
    ok = send_set_password_email(email, doctor_name, set_password_link)
    return token if ok else None


def get_doctor_id_for_token(token: str) -> Optional[Tuple[int, str]]:
    """
    If token exists and is not expired, return (doctor_id, email). Otherwise None.
    Does not consume the token.
    """
    if not token or not token.strip():
        return None
    row = execute_one(
        """
        SELECT p.doctor_id, d.email
        FROM PasswordSetTokens p
        JOIN Doctors d ON d.doctor_id = p.doctor_id
        WHERE p.token = ? AND p.expires_at > GETUTCDATE()
        """,
        (token.strip(),),
    )
    if not row:
        return None
    return (int(row[0]), str(row[1]).strip())


def consume_token_and_set_password(token: str, new_password: str) -> bool:
    """
    Validate token, update doctor's password_hash, and delete the token.
    Returns True if successful, False if token invalid/expired or update failed.
    """
    if not token or not token.strip() or not new_password or len(new_password.strip()) < 6:
        return False
    doctor_id_email = get_doctor_id_for_token(token.strip())
    if not doctor_id_email:
        return False
    doctor_id, _ = doctor_id_email
    password_hash = hash_password(new_password.strip())

    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            "UPDATE Doctors SET password_hash = ? WHERE doctor_id = ?",
            (password_hash, doctor_id),
        )
        cur.execute("DELETE FROM PasswordSetTokens WHERE token = ?", (token.strip(),))
        conn.commit()
    return True
