"""
Admin service: CRUD for Doctors in Azure SQL.
Used when an administrator creates/updates/deletes/temporarily blocks doctors.
"""
from typing import List, Optional

import secrets

from database.db import (
    get_connection,
    execute_one,
    execute_many,
    execute_insert,
)
from services.auth_service import hash_password
from services.password_set_service import create_set_password_token

# Role name -> role_id (from your Roles table: 1=Doctor, 2=Administrator)
ROLE_IDS = {"Doctor": 1, "Administrator": 2}


def list_doctors() -> List[dict]:
    """
    List all doctors with their roles and status.
    Returns list of dicts: doctor_id, first_name, last_name, name, email, is_active, status, created_at, roles.
    """
    rows = execute_many(
        """
        SELECT d.doctor_id, d.first_name, d.last_name, d.email, d.is_active, d.created_at
        FROM Doctors d
        ORDER BY d.created_at DESC
        """
    )
    result = []
    for r in rows:
        doctor_id, first_name, last_name, email, is_active, created_at = r
        roles = get_roles_for_doctor(doctor_id)
        name = f"{first_name} {last_name}".strip() or (email or "")
        result.append({
            "doctor_id": doctor_id,
            "first_name": first_name,
            "last_name": last_name,
            "name": name,
            "email": email,
            "is_active": bool(is_active),
            "status": "active" if is_active else "blocked",
            "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else str(created_at),
            "roles": roles,
        })
    return result


def get_roles_for_doctor(doctor_id: int) -> List[str]:
    """Return role names for a doctor."""
    rows = execute_many(
        """
        SELECT r.role_name FROM UserRoles ur
        JOIN Roles r ON r.role_id = ur.role_id
        WHERE ur.doctor_id = ?
        """,
        (doctor_id,),
    )
    return [row[0] for row in rows]


def get_doctor(doctor_id: int) -> Optional[dict]:
    """Get one doctor by id."""
    row = execute_one(
        """
        SELECT doctor_id, first_name, last_name, email, is_active, created_at
        FROM Doctors WHERE doctor_id = ?
        """,
        (doctor_id,),
    )
    if not row:
        return None
    doctor_id_, first_name, last_name, email, is_active, created_at = row
    roles = get_roles_for_doctor(doctor_id_)
    name = f"{first_name} {last_name}".strip() or (email or "")
    return {
        "doctor_id": doctor_id_,
        "first_name": first_name,
        "last_name": last_name,
        "name": name,
        "email": email,
        "is_active": bool(is_active),
        "status": "active" if is_active else "blocked",
        "created_at": created_at.isoformat() if hasattr(created_at, "isoformat") else str(created_at),
        "roles": roles,
    }


def create_doctor(
    first_name: str,
    last_name: str,
    email: str,
    role: str = "Doctor",
) -> dict:
    """
    Create a new doctor without a password. Assigns one role (Doctor or Administrator).
    Stores a placeholder password hash (unknowable); creates a 12-hour set-password token
    and sends "set your password" email with link. Doctor must set password via that link.
    """
    email = email.strip().lower()
    role_id = ROLE_IDS.get(role, ROLE_IDS["Doctor"])
    # Placeholder hash so DB NOT NULL is satisfied; no one can login until they set password.
    placeholder_password = secrets.token_urlsafe(32)
    password_hash = hash_password(placeholder_password)

    # Insert Doctor and get doctor_id
    new_id = execute_insert(
        """
        INSERT INTO Doctors (first_name, last_name, email, password_hash, is_active)
        OUTPUT INSERTED.doctor_id
        VALUES (?, ?, ?, ?, 1)
        """,
        (first_name.strip(), last_name.strip(), email, password_hash),
    )
    # Assign role
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO UserRoles (doctor_id, role_id) VALUES (?, ?)",
            (new_id, role_id),
        )
        conn.commit()

    # Send set-password email with one-time token (12h expiry).
    doctor_name = f"{first_name.strip()} {last_name.strip()}".strip() or email
    create_set_password_token(new_id, email, doctor_name)

    return get_doctor(new_id)


def update_doctor(
    doctor_id: int,
    first_name: Optional[str] = None,
    last_name: Optional[str] = None,
    email: Optional[str] = None,
    password: Optional[str] = None,
    is_active: Optional[bool] = None,
) -> Optional[dict]:
    """Update doctor fields. Email must stay unique. Password is hashed if provided. Returns updated doctor or None if not found."""
    doctor = get_doctor(doctor_id)
    if not doctor:
        return None

    updates = []
    params = []
    if first_name is not None:
        updates.append("first_name = ?")
        params.append(first_name)
    if last_name is not None:
        updates.append("last_name = ?")
        params.append(last_name)
    if email is not None:
        updates.append("email = ?")
        params.append(email.strip().lower())
    if password is not None and password.strip():
        updates.append("password_hash = ?")
        params.append(hash_password(password))
    if is_active is not None:
        updates.append("is_active = ?")
        params.append(1 if is_active else 0)
    if not updates:
        return doctor

    params.append(doctor_id)
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            f"UPDATE Doctors SET {', '.join(updates)} WHERE doctor_id = ?",
            params,
        )
        conn.commit()

    return get_doctor(doctor_id)


def toggle_block_doctor(doctor_id: int) -> Optional[dict]:
    """Flip is_active for the doctor. Returns updated doctor or None."""
    doctor = get_doctor(doctor_id)
    if not doctor:
        return None
    new_active = not doctor["is_active"]
    return update_doctor(doctor_id, is_active=new_active)


def delete_doctor(doctor_id: int) -> bool:
    """Delete doctor (cascades to UserRoles). Returns True if deleted."""
    doctor = get_doctor(doctor_id)
    if not doctor:
        return False
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM Doctors WHERE doctor_id = ?", (doctor_id,))
        conn.commit()
    return True
