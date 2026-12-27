import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "policies.db"


@contextmanager
def get_connection():
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database():
    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS policies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'uploaded',
                extraction_error TEXT
            )
        """)

        # Safe migration for existing databases created before new columns
        columns = [
            row["name"]
            for row in connection.execute("PRAGMA table_info(policies)").fetchall()
        ]

        if "status" not in columns:
            connection.execute("""
                ALTER TABLE policies
                ADD COLUMN status TEXT NOT NULL DEFAULT 'uploaded'
            """)

        if "extraction_error" not in columns:
            connection.execute("""
                ALTER TABLE policies
                ADD COLUMN extraction_error TEXT
            """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS policy_pages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                policy_id INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                page_text TEXT NOT NULL,
                FOREIGN KEY (policy_id)
                    REFERENCES policies(id)
                    ON DELETE CASCADE,
                UNIQUE(policy_id, page_number)
            )
        """)


def add_policy(original_filename, stored_filename):
    uploaded_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO policies (
                original_filename,
                stored_filename,
                uploaded_at,
                status
            )
            VALUES (?, ?, ?, 'uploaded')
        """, (
            original_filename,
            stored_filename,
            uploaded_at
        ))

        return cursor.lastrowid


def get_all_policies():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT
                id,
                original_filename,
                uploaded_at,
                status,
                extraction_error
            FROM policies
            ORDER BY id DESC
        """).fetchall()

        return [dict(row) for row in rows]


def get_policy_by_id(policy_id):
    with get_connection() as connection:
        row = connection.execute("""
            SELECT *
            FROM policies
            WHERE id = ?
        """, (policy_id,)).fetchone()

        return dict(row) if row else None


def delete_policy(policy_id):
    with get_connection() as connection:
        row = connection.execute("""
            SELECT stored_filename
            FROM policies
            WHERE id = ?
        """, (policy_id,)).fetchone()

        if row is None:
            return None

        stored_filename = row["stored_filename"]

        connection.execute("""
            DELETE FROM policies
            WHERE id = ?
        """, (policy_id,))

        return stored_filename


def save_extracted_pages(policy_id, pages):
    """
    Save NLP-extracted page text for a policy.

    Expected format:
    [
        {"page_number": 1, "text": "..."},
        {"page_number": 2, "text": "..."}
    ]
    """

    with get_connection() as connection:

        policy = connection.execute("""
            SELECT id FROM policies WHERE id = ?
        """, (policy_id,)).fetchone()

        if policy is None:
            raise ValueError("Policy not found.")

        connection.execute("""
            DELETE FROM policy_pages
            WHERE policy_id = ?
        """, (policy_id,))

        for page in pages:
            page_number = int(page["page_number"])
            page_text = str(page["text"]).strip()

            if page_number < 1:
                raise ValueError("Page number must be positive.")

            if page_text:
                connection.execute("""
                    INSERT INTO policy_pages (
                        policy_id,
                        page_number,
                        page_text
                    )
                    VALUES (?, ?, ?)
                """, (
                    policy_id,
                    page_number,
                    page_text
                ))

        connection.execute("""
            UPDATE policies
            SET status = 'extracted',
                extraction_error = NULL
            WHERE id = ?
        """, (policy_id,))


def update_extraction_error(policy_id, error_message):
    with get_connection() as connection:
        connection.execute("""
            UPDATE policies
            SET status = 'extraction_failed',
                extraction_error = ?
            WHERE id = ?
        """, (str(error_message), policy_id))


def get_policy_pages(policy_id):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT page_number, page_text
            FROM policy_pages
            WHERE policy_id = ?
            ORDER BY page_number
        """, (policy_id,)).fetchall()

        return [dict(row) for row in rows]
