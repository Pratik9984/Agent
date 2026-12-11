import sqlite3
import os
import datetime

DB_PATH = os.path.join(os.getcwd(), "agent_history.db")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=5.0)
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db():
    """Initialize the SQLite tables (WAL mode for concurrent low-latency reads/writes)."""
    try:
        conn = _connect()
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        cursor = conn.cursor()
        
        # Create conversation history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                speaker TEXT NOT NULL,
                text TEXT NOT NULL
            )
        """)
        
        # Create command logs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS command_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                command TEXT NOT NULL,
                result TEXT NOT NULL,
                success INTEGER DEFAULT 1
            )
        """)
        
        # Create learned responses table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS learned_responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                phrase TEXT UNIQUE,
                response TEXT
            )
        """)
        
        # Create voice settings table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS voice_settings (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        
        # Create learned user facts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS learned_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                fact TEXT UNIQUE
            )
        """)
        
        # Create long term semantic memory table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS long_term_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL
            )
        """)
        
        conn.commit()
        conn.close()
        print("SQLite Database initialized successfully.")
    except Exception as e:
        print(f"[DB Error] Failed to initialize SQLite: {e}")


def log_conversation(speaker: str, text: str):
    """Log a chat query or reply statement into the conversation history."""
    try:
        conn = _connect()
        cursor = conn.cursor()
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            "INSERT INTO conversation_history (timestamp, speaker, text) VALUES (?, ?, ?)",
            (now, speaker, text)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[DB Error] Failed to log conversation: {e}")


def log_command(command: str, result: str, success: int = 1):
    """Log a executed offline command and its final output details."""
    try:
        conn = _connect()
        cursor = conn.cursor()
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            "INSERT INTO command_logs (timestamp, command, result, success) VALUES (?, ?, ?, ?)",
            (now, command, result, success)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[DB Error] Failed to log command: {e}")


def set_voice_setting(key: str, value: str):
    """Set a configuration value in the voice_settings table."""
    try:
        conn = _connect()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO voice_settings (key, value) VALUES (?, ?)",
            (key, value)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[DB Error] Failed to set voice setting: {e}")


def get_voice_setting(key: str) -> str | None:
    """Retrieve a configuration value from the voice_settings table."""
    try:
        conn = _connect()
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM voice_settings WHERE key = ?", (key,))
        row = cursor.fetchone()
        conn.close()
        return row[0] if row else None
    except Exception as e:
        print(f"[DB Error] Failed to get voice setting: {e}")
        return None
