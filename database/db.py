
import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).parent / "health_identity.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def create_table():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS test_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            module TEXT NOT NULL,
            result TEXT,
            probability REAL,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def save_test(module, result, probability=None):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO test_history
        (module, result, probability, created_at)
        VALUES (?, ?, ?, ?)
    """, (
        module,
        result,
        probability,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


def get_history():
    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, module, result, probability, created_at
        FROM test_history
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()
    conn.close()

    return rows


def get_statistics():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT module, COUNT(*)
        FROM test_history
        GROUP BY module
    """)

    rows = cursor.fetchall()
    conn.close()

    return dict(rows)
