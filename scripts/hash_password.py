import sys
from pathlib import Path

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from services.auth_service import hash_password


def main():
    password = input("Enter password to hash: ").strip()
    if not password:
        print("No password entered.")
        return
    h = hash_password(password)
    print("Hash (use in INSERT INTO Doctors):")
    print(h)


if __name__ == "__main__":
    main()
