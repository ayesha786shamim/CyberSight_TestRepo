import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.db import get_connection
from services.auth_service import hash_password


def main():
    email = input("Enter doctor/admin email to update: ").strip()
    if not email:
        print("No email entered.")
        return
    password = input("Enter new password: ").strip()
    if not password:
        print("No password entered.")
        return

    hashed = hash_password(password)
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            "UPDATE Doctors SET password_hash = ? WHERE LOWER(email) = LOWER(?)",
            (hashed, email),
        )
        if cur.rowcount == 0:
            print(f"No doctor found with email: {email}")
            return
        conn.commit()
    print(f"Password updated for: {email}")


if __name__ == "__main__":
    main()
