"""
Azure SQL Database connection using pyodbc (ODBC Driver 18 for SQL Server).
Used for auth (Doctors, Roles, UserRoles) and admin CRUD.
"""
from contextlib import contextmanager
from typing import Generator, List, Optional, Tuple, Any

import pyodbc

from config import settings


def get_connection_string() -> str:
    """Return the connection string from settings. Must be set in .env."""
    cs = (settings.DATABASE_CONNECTION_STRING or "").strip()
    if not cs:
        raise ValueError(
            "DATABASE_CONNECTION_STRING is not set. "
            "Add it to .env with your Azure SQL connection string (including Pwd=...)."
        )
    return cs


@contextmanager
def get_connection() -> Generator[pyodbc.Connection, None, None]:
    """
    Context manager for a single Azure SQL connection.
    Usage:
        with get_connection() as conn:
            cursor = conn.cursor()
            ...
    """
    cs = get_connection_string()
    # Use a longer timeout for Azure SQL (network/firewall can be slow)
    if "Connection Timeout=" in cs:
        import re
        cs = re.sub(r"Connection Timeout=\d+", "Connection Timeout=60", cs, flags=re.IGNORECASE)
    else:
        cs = cs.rstrip(";") + ";Connection Timeout=60"
    conn = pyodbc.connect(cs)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def execute_one(
    query: str,
    params: Optional[Tuple[Any, ...]] = None,
) -> Optional[Tuple[Any, ...]]:
    """Execute a query and return a single row, or None."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(query, params or ())
        return cursor.fetchone()


def execute_many(
    query: str,
    params: Optional[Tuple[Any, ...]] = None,
) -> List[Tuple[Any, ...]]:
    """Execute a query and return all rows."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(query, params or ())
        return cursor.fetchall()


def execute_insert(
    query: str,
    params: Optional[Tuple[Any, ...]] = None,
) -> int:
    """
    Execute an INSERT and return the inserted identity value (e.g. doctor_id).
    Query should end with ; SELECT SCOPE_IDENTITY() or use OUTPUT INSERTED.id.
    """
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(query, params or ())
        row = cursor.fetchone()
        if row is not None:
            return int(row[0])
        raise RuntimeError("Insert did not return identity")
