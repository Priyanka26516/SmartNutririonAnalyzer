# src/nutrient_lookup.py
"""Food search by name/description and LLM-based nutrient prediction when no DB match."""
import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Lazy import to avoid loading llm_client at module load
def _get_llm_client():
    try:
        from src.llm_client import call_llm
        return call_llm
    except Exception:
        return None


def _has_llm_credentials():
    try:
        from src.api_key_store import has_llm_credentials
        return has_llm_credentials()
    except Exception:
        return False


def search_foods(food_db: pd.DataFrame, query: str, limit: int = 15):
    """Search food database by Description and Category. Returns list of dicts with key nutrient columns."""
    if food_db is None or food_db.empty or not str(query).strip():
        return []
    q = str(query).strip().lower()
    desc = food_db.get('Description', pd.Series(dtype=str)).fillna('').str.lower()
    cat = food_db.get('Category', pd.Series(dtype=str)).fillna('').str.lower()
    mask = desc.str.contains(q, na=False, regex=False) | cat.str.contains(q, na=False, regex=False)
    matches = food_db.loc[mask].head(limit)
    out = []
    for _, row in matches.iterrows():
        out.append({
            'name': row.get('Description', row.get('Food', 'Unknown')),
            'category': row.get('Category', ''),
            'calories': float(row.get('Calories', 0)),
            'protein': float(row.get('Protein', 0)),
            'carbohydrates': float(row.get('Carbohydrates', 0)),
            'fat': float(row.get('Fat', 0)),
            'fiber': float(row.get('Fiber', 0)),
            'sugar': float(row.get('Sugar', 0)),
        })
    return out


def predict_nutrients_from_description(description: str):
    """
    Use LLM to estimate nutrients per 100g for a food description.

    Always returns (nutrients_dict | None, reason) — never a bare None.

    reason when first value is None:
      - "no_client" — LLM helper could not be loaded (import error).
      - "no_key" — no API keys set in the app (sidebar API configuration).
      - "llm_empty" — client ran but got no usable JSON (API error, quota, bad response, etc.).
      - "error" — unexpected exception during prediction.

    When first value is a dict, reason is "llm".
    """
    try:
        call_llm = _get_llm_client()
        if not call_llm:
            return None, "no_client"
        if not _has_llm_credentials():
            return None, "no_key"
        system = """You are a nutrition expert. Given a food name or short description, estimate the nutritional content per 100 grams.
Return a JSON object with exactly these keys (numbers only): calories, protein, carbohydrates, fat, fiber, sugar.
Use reasonable estimates for typical prepared food. All values are per 100g."""
        user = f"Food: {description.strip()}"
        out = call_llm(system, user, json_mode=True)
        if out and isinstance(out, dict):
            return {
                'calories': float(out.get('calories', 0)),
                'protein': float(out.get('protein', 0)),
                'carbohydrates': float(out.get('carbohydrates', 0)),
                'fat': float(out.get('fat', 0)),
                'fiber': float(out.get('fiber', 0)),
                'sugar': float(out.get('sugar', 0)),
            }, "llm"
        return None, "llm_empty"
    except Exception:
        return None, "error"


def get_category_fallback_nutrients(food_db: pd.DataFrame, description: str):
    """Fallback: return average nutrients for first matching category in DB."""
    if food_db is None or food_db.empty:
        return None
    q = str(description).strip().lower()
    for _, row in food_db.iterrows():
        if q in str(row.get('Category', '')).lower() or q in str(row.get('Description', '')).lower():
            cat = row.get('Category', '')
            subset = food_db[food_db['Category'] == cat]
            if len(subset) > 0:
                return {
                    'calories': float(subset['Calories'].mean()),
                    'protein': float(subset['Protein'].mean()),
                    'carbohydrates': float(subset['Carbohydrates'].mean()),
                    'fat': float(subset['Fat'].mean()),
                    'fiber': float(subset['Fiber'].mean()),
                    'sugar': float(subset['Sugar'].mean()),
                }
    # global average
    return {
        'calories': float(food_db['Calories'].mean()),
        'protein': float(food_db['Protein'].mean()),
        'carbohydrates': float(food_db['Carbohydrates'].mean()),
        'fat': float(food_db['Fat'].mean()),
        'fiber': float(food_db['Fiber'].mean()),
        'sugar': float(food_db['Sugar'].mean()),
    }
