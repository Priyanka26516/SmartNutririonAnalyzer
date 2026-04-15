# src/user_store.py
"""User profile CRUD scoped to a user_id."""
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.db import get_connection, init_db


def _ensure_db():
    init_db()


def create_profile(user_id, name, daily_calorie_target=None, protein_target=None, goal='balanced', dietary_restrictions=None):
    _ensure_db()
    r = json.dumps(dietary_restrictions or []) if isinstance(dietary_restrictions, list) else (dietary_restrictions or '[]')
    conn = get_connection()
    try:
        cur = conn.execute(
            "INSERT INTO profiles (user_id,name,daily_calorie_target,protein_target,goal,dietary_restrictions) VALUES (?,?,?,?,?,?)",
            (user_id, name, daily_calorie_target, protein_target, goal, r)
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_profile(profile_id):
    _ensure_db()
    conn = get_connection()
    try:
        row = conn.execute('SELECT * FROM profiles WHERE id=?', (profile_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d['dietary_restrictions'] = json.loads(d['dietary_restrictions'] or '[]')
        except (TypeError, json.JSONDecodeError):
            d['dietary_restrictions'] = []
        return d
    finally:
        conn.close()


def update_profile(profile_id, **kwargs):
    _ensure_db()
    p = get_profile(profile_id)
    if not p:
        return False
    for k in ('name', 'daily_calorie_target', 'protein_target', 'goal', 'dietary_restrictions'):
        if k in kwargs and kwargs[k] is not None:
            p[k] = kwargs[k]
    r = json.dumps(p['dietary_restrictions']) if isinstance(p['dietary_restrictions'], list) else p['dietary_restrictions']
    conn = get_connection()
    try:
        conn.execute(
            "UPDATE profiles SET name=?, daily_calorie_target=?, protein_target=?, goal=?, dietary_restrictions=?, updated_at=datetime('now') WHERE id=?",
            (p['name'], p['daily_calorie_target'], p['protein_target'], p['goal'], r, profile_id)
        )
        conn.commit()
        return True
    finally:
        conn.close()


def list_profiles(user_id=None):
    _ensure_db()
    conn = get_connection()
    try:
        if user_id:
            rows = conn.execute('SELECT * FROM profiles WHERE user_id=? ORDER BY id', (user_id,)).fetchall()
        else:
            rows = conn.execute('SELECT * FROM profiles ORDER BY id').fetchall()
        out = []
        for row in rows:
            d = dict(row)
            try:
                d['dietary_restrictions'] = json.loads(d['dietary_restrictions'] or '[]')
            except (TypeError, json.JSONDecodeError):
                d['dietary_restrictions'] = []
            out.append(d)
        return out
    finally:
        conn.close()


def get_or_create_default_profile(user_id):
    _ensure_db()
    profiles = list_profiles(user_id)
    if profiles:
        return profiles[0]['id']
    return create_profile(user_id, 'Default', 2000, 50, 'balanced', [])
