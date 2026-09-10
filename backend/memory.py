import sqlite3
from pathlib import Path
from backend import config

DB_PATH = Path(config.STORAGE_DIR) / "interview.db"


def init_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS turns (
        session_id TEXT, turn_no INTEGER, question TEXT, answer TEXT,
        evaluation TEXT, category TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    con.commit(); con.close()


def save_turn(session_id, turn_no, question, answer, evaluation, category):
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "INSERT INTO turns(session_id,turn_no,question,answer,evaluation,category) VALUES(?,?,?,?,?,?)",
        (session_id, turn_no, question, answer, evaluation, category),
    )
    con.commit(); con.close()


def get_history(session_id, limit=10):
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT turn_no,question,answer,evaluation,category FROM turns "
        "WHERE session_id=? ORDER BY turn_no DESC LIMIT ?",
        (session_id, limit),
    ).fetchall()
    con.close()
    return [
        {"turn_no": r[0], "question": r[1], "answer": r[2], "evaluation": r[3], "category": r[4]}
        for r in reversed(rows)
    ]

init_db()
