# src/illness_recommendations.py
"""Illness-based food recommendations: LLM-first with rule-based fallback."""
import sys
import os
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _llm_recommend(condition: str):
    """Call LLM for 5-8 foods with reasons. Return list of {food, reason} or None."""
    try:
        from src.llm_client import call_llm
        system = """You are a nutrition expert. For someone who is unwell, suggest 5-8 suitable foods that may help.
Return a JSON object with key "foods" which is an array of objects, each with "food" and "reason" (short one line)."""
        user = f"The person has: {condition}. Suggest suitable foods with brief reasons."
        out = call_llm(system, user, json_mode=True)
        if out and isinstance(out, dict) and 'foods' in out:
            return out['foods']
        if out and isinstance(out, list):
            return out
    except Exception:
        pass
    return None


def _rule_based_recommend(food_db: pd.DataFrame, condition: str):
    """Fallback: filter DB by condition rules and return top foods with reason."""
    if food_db is None or food_db.empty:
        return []
    c = condition.lower()
    out = []
    if 'cold' in c or 'flu' in c:
        if 'Vitamin_C' in food_db.columns:
            top = food_db.nlargest(8, 'Vitamin_C')
        else:
            top = food_db.nlargest(8, 'Calories').head(8)
        for _, row in top.iterrows():
            out.append({'food': row.get('Description', row.get('Food', 'Unknown')), 'reason': 'Vitamin C may support immunity.'})
    elif 'stomach' in c or 'nausea' in c or 'digest' in c:
        low_fat = food_db[food_db['Fat'] < food_db['Fat'].quantile(0.3)]
        low_fiber = low_fat[low_fat['Fiber'] < 3].head(8)
        for _, row in low_fiber.iterrows():
            out.append({'food': row.get('Description', row.get('Food', 'Unknown')), 'reason': 'Bland, easy to digest.'})
    elif 'energy' in c or 'tired' in c:
        balanced = food_db[(food_db['Protein'] >= 5) & (food_db['Carbohydrates'] >= 10)].head(8)
        for _, row in balanced.iterrows():
            out.append({'food': row.get('Description', row.get('Food', 'Unknown')), 'reason': 'Balanced carbs and protein for energy.'})
    else:
        healthy = food_db[food_db.get('Diet_Class', 0) == 0].head(8)
        for _, row in healthy.iterrows():
            out.append({'food': row.get('Description', row.get('Food', 'Unknown')), 'reason': 'Nutritious option.'})
    return out[:8]


def get_illness_recommendations(condition: str, food_db: pd.DataFrame = None):
    """Return list of {food, reason}. Uses LLM first, then rule-based."""
    recs = _llm_recommend(condition)
    if recs:
        return recs
    return _rule_based_recommend(food_db if food_db is not None else pd.DataFrame(), condition)


def get_improvement_areas(average_nutrients: dict, profile_goals: dict):
    """Compare averages to goals and return list of improvement bullets. Optional LLM."""
    if not average_nutrients or not profile_goals:
        return _rule_based_improvements(average_nutrients, profile_goals)
    try:
        from src.llm_client import call_llm
        system = """You are a nutrition coach. Given the user's average daily intake and their goals, give 3-5 short actionable improvement bullets.
Return a JSON object with key "bullets" which is an array of strings."""
        user = f"Average daily: {average_nutrients}. Goals: {profile_goals}. Return 3-5 short improvement bullets only."
        out = call_llm(system, user, json_mode=True)
        if out and isinstance(out, dict) and 'bullets' in out:
            return out['bullets']
    except Exception:
        pass
    return _rule_based_improvements(average_nutrients, profile_goals)


def _rule_based_improvements(avg: dict, goals: dict):
    """Simple over/under target bullets."""
    if not avg or not goals:
        return []
    bullets = []
    cal_t = goals.get('daily_calorie_target') or goals.get('calorie_target')
    pro_t = goals.get('protein_target')
    if cal_t and avg.get('calories'):
        if avg['calories'] > cal_t * 1.1:
            bullets.append("Reduce daily calories to meet your target.")
        elif avg['calories'] < cal_t * 0.9:
            bullets.append("Increase calorie intake toward your goal.")
    if pro_t and avg.get('protein'):
        if avg['protein'] < pro_t * 0.9:
            bullets.append("Add more protein-rich foods to meet your target.")
    if not bullets:
        bullets.append("Keep tracking and aim for consistent balance.")
    return bullets
