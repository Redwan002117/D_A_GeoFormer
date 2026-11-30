"""One-time: create the dashboard's tables from db/schema.sql.

Usage:
    python db/init_db.py
"""
import os
from pathlib import Path

import psycopg2

BASE_DIR = Path(__file__).resolve().parent.parent


def _database_url() -> str:
    import sys

    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))
    from db.env import database_url

    url = database_url()
    if not url:
        raise SystemExit("DATABASE_URL not set and no .env found -- copy .env.example to .env first")
    return url


def main():
    conn = psycopg2.connect(_database_url())
    cur = conn.cursor()
    cur.execute((BASE_DIR / "db" / "schema.sql").read_text())
    # CREATE TABLE IF NOT EXISTS won't add a column to a table that already
    # exists (this DB predates the storage column), so migrate explicitly.
    cur.execute("ALTER TABLE samples ADD COLUMN IF NOT EXISTS storage TEXT NOT NULL DEFAULT 'local'")
    conn.commit()
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='public' ORDER BY 1;")
    tables = [r[0] for r in cur.fetchall()]
    conn.close()
    print(f"Tables ready: {', '.join(tables)}")


if __name__ == "__main__":
    main()
