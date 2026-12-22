import sqlite3
import os
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "interview_system.db")


def get_connection():
    """Returns an active SQLite database connection with row factory."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes the database schema with necessary relational tables."""
    conn = get_connection()
    cursor = conn.cursor()

    # 1. Users Table (Candidates & Interviewers)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        candidate_id TEXT PRIMARY KEY,
        username TEXT NOT NULL,
        password TEXT NOT NULL,
        target_role TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 2. Completed Interview Sessions Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS interview_sessions (
        session_id TEXT PRIMARY KEY,
        candidate_id TEXT NOT NULL,
        overall_score REAL NOT NULL,
        overall_rating REAL NOT NULL,
        performance_tier TEXT NOT NULL,
        hiring_recommendation TEXT NOT NULL,
        avg_content REAL NOT NULL,
        avg_communication REAL NOT NULL,
        avg_eye_contact REAL NOT NULL,
        avg_posture REAL NOT NULL,
        total_fillers INTEGER NOT NULL,
        avg_wpm REAL NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (candidate_id) REFERENCES users(candidate_id)
    );
    """)

    # 3. Detailed Question Responses Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS question_responses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        question_order INTEGER NOT NULL,
        question_text TEXT NOT NULL,
        transcript TEXT NOT NULL,
        content_score REAL NOT NULL,
        wpm REAL NOT NULL,
        filler_count INTEGER NOT NULL,
        eye_contact_score REAL NOT NULL,
        posture_score REAL NOT NULL,
        dominant_emotion TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (session_id) REFERENCES interview_sessions(session_id)
    );
    """)

    conn.commit()
    conn.close()


def authenticate_or_register_user(
    candidate_id: str,
    username: str,
    password: str,
    target_role: str
) -> Tuple[bool, str]:
    """
    Checks if a candidate exists:
    - If exists: verifies password.
    - If new: creates account with provided credentials.
    Returns (success: bool, message: str)
    """
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM users WHERE candidate_id = ?", (candidate_id,))
    user = cursor.fetchone()

    if user:
        if user["password"] == password:
            # Update username/role if updated
            cursor.execute(
                "UPDATE users SET username = ?, target_role = ? WHERE candidate_id = ?",
                (username, target_role, candidate_id)
            )
            conn.commit()
            conn.close()
            return True, f"Welcome back, {username}!"
        else:
            conn.close()
            return False, "Incorrect password for this Candidate ID. Please check your credentials."
    else:
        # Register new candidate
        cursor.execute(
            "INSERT INTO users (candidate_id, username, password, target_role) VALUES (?, ?, ?, ?)",
            (candidate_id, username, password, target_role)
        )
        conn.commit()
        conn.close()
        return True, f"Candidate account created successfully. Welcome, {username}!"


def save_interview_session(
    session_id: str,
    candidate_id: str,
    evaluation: Dict[str, Any],
    questions_results: List[Dict[str, Any]]
) -> bool:
    """
    Saves an entire completed 5-question interview into SQLite.
    """
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    try:
        # 1. Insert session overview
        cursor.execute("""
        INSERT OR REPLACE INTO interview_sessions (
            session_id, candidate_id, overall_score, overall_rating,
            performance_tier, hiring_recommendation, avg_content,
            avg_communication, avg_eye_contact, avg_posture,
            total_fillers, avg_wpm
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            candidate_id,
            evaluation["total_score"],
            evaluation["total_rating"],
            evaluation["tier"],
            evaluation["hiring_recommendation"],
            evaluation["avg_content"],
            evaluation["avg_communication"],
            evaluation["avg_eye_contact"],
            evaluation["avg_posture"],
            evaluation["total_filler_words"],
            evaluation["avg_wpm"]
        ))

        # 2. Insert individual question breakdowns
        for idx, item in enumerate(questions_results):
            q_info = item["question_data"]
            ev = item["evaluation"]
            pres = ev["presence"]
            comm = ev["communication"]

            cursor.execute("""
            INSERT INTO question_responses (
                session_id, question_order, question_text, transcript,
                content_score, wpm, filler_count, eye_contact_score,
                posture_score, dominant_emotion
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                idx + 1,
                q_info["question"],
                item["transcript"],
                ev["content"]["score"],
                comm["wpm"],
                comm["filler_count"],
                pres["eye_contact_score"],
                pres["posture_score"],
                ev["confidence"]["dominant_emotion"]
            ))

        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error saving to database: {e}")
        conn.rollback()
        conn.close()
        return False


def get_candidate_history(candidate_id: str) -> List[Dict[str, Any]]:
    """Returns past interview attempts for a specific candidate."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT * FROM interview_sessions 
    WHERE candidate_id = ? 
    ORDER BY created_at DESC
    """, (candidate_id,))
    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


def get_all_interviews() -> List[Dict[str, Any]]:
    """Returns all interviews across all candidates."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT s.*, u.username, u.target_role 
    FROM interview_sessions s
    JOIN users u ON s.candidate_id = u.candidate_id
    ORDER BY s.created_at DESC
    """)
    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]
