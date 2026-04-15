# src/db.py
"""SQLite database: auth, profiles, meal logs, user foods. All local to project folder."""
import sqlite3
import hashlib
import os
import sys
import importlib.util

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG_PATH = os.path.join(_PROJECT_ROOT, 'config.py')
_spec = importlib.util.spec_from_file_location('app_config', _CONFIG_PATH)
config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(config)


def _hash_pw(password):
    return hashlib.sha256(password.encode()).hexdigest()


def get_connection():
    os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                display_name TEXT,
                email TEXT,
                created_at TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                daily_calorie_target INTEGER,
                protein_target REAL,
                goal TEXT,
                dietary_restrictions TEXT,
                created_at TEXT DEFAULT (datetime('now')),
                updated_at TEXT DEFAULT (datetime('now')),
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
            CREATE TABLE IF NOT EXISTS meal_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                meal_type TEXT NOT NULL,
                food_identifier TEXT,
                calories REAL, protein REAL, carbs REAL, fat REAL,
                fiber REAL, sugar REAL,
                serving_amount REAL DEFAULT 1.0,
                created_at TEXT DEFAULT (datetime('now')),
                FOREIGN KEY (profile_id) REFERENCES profiles(id)
            );
            CREATE INDEX IF NOT EXISTS idx_ml_pd ON meal_log(profile_id, date);
            CREATE TABLE IF NOT EXISTS user_foods (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                Description TEXT NOT NULL,
                Category TEXT DEFAULT 'User',
                Calories REAL, Protein REAL, Carbohydrates REAL, Fat REAL,
                Fiber REAL, Sugar REAL, Diet_Class INTEGER DEFAULT 0,
                created_at TEXT DEFAULT (datetime('now'))
            );
        """)
        conn.commit()
    finally:
        conn.close()
    # Fresh DB may already have email column; migration adds it for old DBs + index
    conn = get_connection()
    try:
        _migrate_users_email(conn)
    finally:
        conn.close()


def _migrate_users_email(conn):
    """Add email column + unique index for existing databases."""
    cols = [r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()]
    if "email" not in cols:
        conn.execute("ALTER TABLE users ADD COLUMN email TEXT")
        conn.commit()
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email) "
        "WHERE email IS NOT NULL AND TRIM(email) != ''"
    )
    conn.commit()


def _valid_email(s):
    s = (s or "").strip()
    if len(s) < 5 or "@" not in s:
        return False
    local, _, domain = s.partition("@")
    return bool(local and domain and "." in domain)


# ── Auth helpers ──────────────────────────────────────────────
def register_user(username, password, display_name=None, email=None):
    """
    Create account. Returns 'ok' | 'invalid' | 'no_email' | 'bad_email' |
    'username_taken' | 'email_taken' | 'error'.
    """
    init_db()
    conn = get_connection()
    try:
        u = (username or "").strip().lower()
        e = (email or "").strip().lower() if email else ""
        if not u or not password:
            return "invalid"
        if not e:
            return "no_email"
        if not _valid_email(e):
            return "bad_email"
        if conn.execute("SELECT 1 FROM users WHERE username=?", (u,)).fetchone():
            return "username_taken"
        if conn.execute("SELECT 1 FROM users WHERE email=?", (e,)).fetchone():
            return "email_taken"
        conn.execute(
            "INSERT INTO users (username, password_hash, display_name, email) VALUES (?,?,?,?)",
            (u, _hash_pw(password), (display_name or username).strip() or u, e),
        )
        conn.commit()
        return "ok"
    except sqlite3.IntegrityError:
        return "error"
    finally:
        conn.close()


def authenticate_user(username_or_email, password):
    """Login with username or email + password. Return user dict or None."""
    init_db()
    conn = get_connection()
    try:
        ident = (username_or_email or "").strip().lower()
        ph = _hash_pw(password)
        row = conn.execute(
            "SELECT * FROM users WHERE password_hash=? AND (username=? OR email=?)",
            (ph, ident, ident),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


# ── Food helpers ──────────────────────────────────────────────
def add_user_food(description, category, calories, protein, carbohydrates, fat, fiber, sugar, diet_class=0):
    init_db()
    conn = get_connection()
    try:
        cur = conn.execute(
            "INSERT INTO user_foods (Description,Category,Calories,Protein,Carbohydrates,Fat,Fiber,Sugar,Diet_Class) VALUES (?,?,?,?,?,?,?,?,?)",
            (description, category or 'User', calories, protein, carbohydrates, fat, fiber, sugar, diet_class)
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_user_foods():
    init_db()
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT Description,Category,Calories,Protein,Carbohydrates,Fat,Fiber,Sugar,Diet_Class FROM user_foods"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ── Seed synthetic demo data ──────────────────────────────────
def seed_demo_data():
    """Create demo user, profile, and 14 days of meal logs if not already seeded."""
    init_db()
    conn = get_connection()
    try:
        exists = conn.execute("SELECT id FROM users WHERE username='demo'").fetchone()
        if exists:
            conn.execute(
                "UPDATE users SET email=? WHERE username='demo' AND (email IS NULL OR TRIM(email)='')",
                ('demo@nutriai.local',),
            )
            conn.commit()
            return
        # Demo user: demo / demo123 — email for login-by-email demos
        conn.execute(
            "INSERT INTO users (username, password_hash, display_name, email) VALUES (?,?,?,?)",
            ('demo', _hash_pw('demo123'), 'Demo User', 'demo@nutriai.local'),
        )
        conn.commit()
        uid = conn.execute("SELECT id FROM users WHERE username='demo'").fetchone()['id']
        conn.execute(
            "INSERT INTO profiles (user_id,name,daily_calorie_target,protein_target,goal,dietary_restrictions) VALUES (?,?,?,?,?,?)",
            (uid, 'Demo Profile', 2000, 60, 'balanced', '[]')
        )
        conn.commit()
        pid = conn.execute("SELECT id FROM profiles WHERE user_id=?", (uid,)).fetchone()['id']

        # 14 days of synthetic logs
        from datetime import date, timedelta
        import random
        random.seed(42)
        meals = [
            ("breakfast", [
                ("Oatmeal with berries", 310, 10, 55, 6, 5, 8),
                ("Scrambled eggs on toast", 350, 18, 28, 16, 2, 3),
                ("Greek yogurt with honey", 200, 14, 25, 4, 0, 18),
                ("Banana smoothie", 250, 8, 45, 4, 3, 22),
            ]),
            ("lunch", [
                ("Grilled chicken salad", 420, 35, 18, 22, 5, 4),
                ("Tuna sandwich", 480, 28, 42, 18, 3, 5),
                ("Lentil soup with bread", 390, 20, 55, 8, 12, 6),
                ("Veggie wrap", 360, 12, 48, 14, 6, 5),
            ]),
            ("dinner", [
                ("Salmon with rice", 520, 32, 48, 18, 2, 1),
                ("Pasta with tomato sauce", 550, 16, 72, 14, 4, 10),
                ("Chicken stir-fry", 460, 30, 40, 16, 5, 6),
                ("Bean curry with naan", 580, 22, 65, 18, 10, 5),
            ]),
            ("snack", [
                ("Apple", 95, 0.5, 25, 0.3, 4, 19),
                ("Mixed nuts", 180, 5, 8, 16, 2, 1),
                ("Protein bar", 220, 20, 24, 8, 3, 6),
                ("Dark chocolate square", 110, 1.5, 13, 7, 2, 9),
            ]),
        ]
        today = date.today()
        for d in range(14):
            dt = str(today - timedelta(days=13 - d))
            for mt, options in meals:
                item = random.choice(options)
                conn.execute(
                    "INSERT INTO meal_log (profile_id,date,meal_type,food_identifier,calories,protein,carbs,fat,fiber,sugar) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (pid, dt, mt, item[0], item[1], item[2], item[3], item[4], item[5], item[6])
                )
        conn.commit()
    finally:
        conn.close()
