"""
Authentication service: verify doctor/admin login against Azure SQL
(Doctors, Roles, UserRoles). Passwords hashed with bcrypt.
"""
from typing import List, Optional, Tuple

from passlib.context import CryptContext
from database.db import execute_one, execute_many, get_connection

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def _is_bcrypt_hash(value: str) -> bool:
    """Bcrypt hashes start with $2a$, $2b$, or $2y$."""
    if not value or len(value) < 10:
        return False
    return value.startswith("$2a$") or value.startswith("$2b$") or value.startswith("$2y$")


def hash_password(password: str) -> str:
    """Hash a plain password for storing in the database."""
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    """Verify a plain password against a stored hash (or plain text for legacy rows)."""
    if not hashed:
        return False
    hashed = str(hashed).strip()
    if _is_bcrypt_hash(hashed):
        return pwd_context.verify(plain, hashed)
    # Legacy: password was stored in plain text; compare directly
    return plain == hashed


def get_user_by_email(email: str) -> Optional[Tuple[int, str, str, str, bool]]:
    """
    Return (doctor_id, first_name, last_name, password_hash, is_active) for the given email,
    or None if not found.
    """
    row = execute_one(
        """
        SELECT doctor_id, first_name, last_name, password_hash, is_active
        FROM Doctors
        WHERE LOWER(email) = LOWER(?)
        """,
        (email.strip(),),
    )
    return row


def get_roles_for_doctor(doctor_id: int) -> List[str]:
    """Return list of role names (e.g. ['Doctor', 'Administrator']) for the given doctor."""
    rows = execute_many(
        """
        SELECT r.role_name
        FROM UserRoles ur
        JOIN Roles r ON r.role_id = ur.role_id
        WHERE ur.doctor_id = ?
        """,
        (doctor_id,),
    )
    return [r[0] for r in rows]


def authenticate_user(email: str, password: str) -> Optional[dict]:
    """
    Verify email/password and return user info dict if valid.
    Returns None if user not found, inactive, wrong password, or has no roles.
    Returned dict: doctor_id, email, first_name, last_name, name (full), role ('doctor' | 'admin').
    """
    user_row = get_user_by_email(email)
    if not user_row:
        return None
    # pyodbc can return int/long/bit; ensure native Python types for JSON/JWT
    doctor_id = int(user_row[0])
    first_name = (user_row[1] or "").strip() if user_row[1] is not None else ""
    last_name = (user_row[2] or "").strip() if user_row[2] is not None else ""
    password_hash = user_row[3]
    is_active = bool(user_row[4]) if user_row[4] is not None else False
    if not is_active:
        return None
    stored = str(password_hash).strip() if password_hash else ""
    if not stored or not verify_password(password, stored):
        return None
    # If password was stored in plain text, replace with hash in DB for security
    if not _is_bcrypt_hash(stored):
        try:
            with get_connection() as conn:
                cur = conn.cursor()
                cur.execute(
                    "UPDATE Doctors SET password_hash = ? WHERE doctor_id = ?",
                    (hash_password(password), doctor_id),
                )
                conn.commit()
        except Exception:
            pass  # Don't fail login if update fails
    roles = get_roles_for_doctor(doctor_id)
    if not roles:
        return None
    # Prefer Administrator if they have both roles
    role = "admin" if "Administrator" in roles else "doctor"
    name = f"{first_name} {last_name}".strip() or (email.split("@")[0] if email else "")
    return {
        "doctor_id": doctor_id,
        "email": email.strip().lower(),
        "first_name": first_name,
        "last_name": last_name,
        "name": name,
        "role": role,
    }
