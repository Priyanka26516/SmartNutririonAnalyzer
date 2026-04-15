# src/meal_logger.py
"""Log daily meals and retrieve totals for health tracking."""
import sys
import os
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.db import get_connection, init_db


def _ensure_db():
    init_db()


def log_meal(profile_id, date, meal_type, food_identifier, calories, protein, carbs, fat, fiber=0, sugar=0, serving_amount=1.0):
    """Log a single meal entry. date: YYYY-MM-DD."""
    _ensure_db()
    conn = get_connection()
    try:
        conn.execute(
            """INSERT INTO meal_log (profile_id, date, meal_type, food_identifier, calories, protein, carbs, fat, fiber, sugar, serving_amount)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (profile_id, date, meal_type, food_identifier, calories, protein, carbs, fat, fiber, sugar, serving_amount)
        )
        conn.commit()
        return True
    finally:
        conn.close()


def get_logs_for_date(profile_id, date):
    """Return list of meal log rows for a date."""
    _ensure_db()
    conn = get_connection()
    try:
        rows = conn.execute(
            'SELECT * FROM meal_log WHERE profile_id = ? AND date = ? ORDER BY meal_type, created_at',
            (profile_id, date)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_logs_for_date_range(profile_id, start_date, end_date):
    """Return list of meal log rows for date range."""
    _ensure_db()
    conn = get_connection()
    try:
        rows = conn.execute(
            'SELECT * FROM meal_log WHERE profile_id = ? AND date >= ? AND date <= ? ORDER BY date, meal_type',
            (profile_id, start_date, end_date)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_daily_totals(profile_id, date):
    """Return dict with total calories, protein, carbs, fat, fiber, sugar for the date."""
    logs = get_logs_for_date(profile_id, date)
    out = {'calories': 0, 'protein': 0, 'carbs': 0, 'fat': 0, 'fiber': 0, 'sugar': 0}
    for row in logs:
        out['calories'] += row.get('calories') or 0
        out['protein'] += row.get('protein') or 0
        out['carbs'] += row.get('carbs') or 0
        out['fat'] += row.get('fat') or 0
        out['fiber'] += row.get('fiber') or 0
        out['sugar'] += row.get('sugar') or 0
    return out


def get_weekly_or_monthly_totals(profile_id, start_date, end_date):
    """Return list of daily totals for each date in range."""
    logs = get_logs_for_date_range(profile_id, start_date, end_date)
    by_date = {}
    for row in logs:
        d = row.get('date')
        if d not in by_date:
            by_date[d] = {'calories': 0, 'protein': 0, 'carbs': 0, 'fat': 0, 'fiber': 0, 'sugar': 0}
        by_date[d]['calories'] += row.get('calories') or 0
        by_date[d]['protein'] += row.get('protein') or 0
        by_date[d]['carbs'] += row.get('carbs') or 0
        by_date[d]['fat'] += row.get('fat') or 0
        by_date[d]['fiber'] += row.get('fiber') or 0
        by_date[d]['sugar'] += row.get('sugar') or 0
    return [{'date': d, **v} for d, v in sorted(by_date.items())]


def get_average_nutrients_over_period(profile_id, start_date, end_date):
    """Return average daily calories, protein, etc. over the period."""
    daily = get_weekly_or_monthly_totals(profile_id, start_date, end_date)
    if not daily:
        return None
    n = len(daily)
    return {
        'calories': sum(x['calories'] for x in daily) / n,
        'protein': sum(x['protein'] for x in daily) / n,
        'carbs': sum(x['carbs'] for x in daily) / n,
        'fat': sum(x['fat'] for x in daily) / n,
        'fiber': sum(x['fiber'] for x in daily) / n,
        'sugar': sum(x['sugar'] for x in daily) / n,
    }
