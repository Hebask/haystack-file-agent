import sqlite3
from app.config import SQLITE_PATH


def get_conn():
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS chat_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    conn.close()


def add_message(user_id: str, role: str, content: str):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO chat_history (user_id, role, content) VALUES (?, ?, ?)",
        (user_id, role, content),
    )
    conn.commit()
    conn.close()


def get_recent_history(user_id: str, limit: int = 6):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT role, content, created_at
        FROM chat_history
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (user_id, limit),
    )
    rows = cur.fetchall()
    conn.close()
    return list(reversed(rows))


def format_history_text(user_id: str, limit: int = 6) -> str:
    rows = get_recent_history(user_id, limit=limit)
    if not rows:
        return "No recent conversation history."

    lines = []
    for row in rows:
        lines.append(f"{row['role']}: {row['content']}")
    return "\n".join(lines)


def delete_user_history(user_id: str):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM chat_history WHERE user_id = ?", (user_id,))
    deleted = cur.rowcount
    conn.commit()
    conn.close()
    return deleted