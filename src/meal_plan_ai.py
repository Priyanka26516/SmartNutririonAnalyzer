# src/meal_plan_ai.py
"""Fully AI-generated meal plans via Gemini (or OpenAI). No database catalog lookup."""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def generate_meal_plan(food_db=None, calorie_target=2000, protein_target=50, goal="balanced"):
    """
    Ask Gemini to create a full one-day meal plan from scratch.

    Returns (plan, source, reason):
      plan   – list of meal dicts or []
      source – "ai" | "rules"
      reason – "ok" | "no_key" | "llm_empty" | "bad_json" | "error"
    """
    try:
        from src.api_key_store import has_llm_credentials
        from src.llm_client import call_llm
    except Exception as e:
        print(f"[meal_plan_ai] import error: {e}")
        return _rules_fallback(food_db, calorie_target, protein_target, goal), "rules", "import_error"

    if not has_llm_credentials():
        return _rules_fallback(food_db, calorie_target, protein_target, goal), "rules", "no_key"

    goal_descriptions = {
        "balanced":          "well-balanced macros with a mix of proteins, complex carbs, healthy fats, and vegetables",
        "weight_management": "lower calorie density, high fiber, high satiety, lean proteins, minimal sugar",
        "high_protein":      "high protein intake, lean meats, legumes, dairy — maximise protein per meal",
    }
    goal_desc = goal_descriptions.get((goal or "balanced").lower(), goal_descriptions["balanced"])

    system_prompt = (
        "You are an expert dietitian. Create a realistic, tasty ONE-day meal plan "
        f"with exactly 3 meals: Breakfast, Lunch, and Dinner.\n"
        f"Total day targets: ~{int(calorie_target)} kcal, ~{int(protein_target)}g protein.\n"
        f"Goal: {goal_desc}.\n\n"
        "Return ONLY valid JSON (no markdown, no extra text) with this exact shape:\n"
        '{"meals": ['
        '{"meal": "Breakfast", "items": [{"name": "...", "grams": 150, "calories": 250, "protein": 10, "carbs": 30, "fat": 8}]}, '
        '{"meal": "Lunch", ...}, '
        '{"meal": "Dinner", ...}'
        "]}"
    )
    user_prompt = (
        f"Generate the meal plan now. "
        f"Calorie target: {int(calorie_target)} kcal. "
        f"Protein target: {int(protein_target)}g. "
        f"Goal: {goal}."
    )

    try:
        out = call_llm(system_prompt, user_prompt, json_mode=True)
    except Exception as e:
        print(f"[meal_plan_ai] call_llm raised: {e}")
        return _rules_fallback(food_db, calorie_target, protein_target, goal), "rules", "error"

    if not out or not isinstance(out, dict):
        print(f"[meal_plan_ai] LLM did not return a dict: {repr(out)[:300]}")
        return _rules_fallback(food_db, calorie_target, protein_target, goal), "rules", "llm_empty"

    raw_meals = out.get("meals")
    if not raw_meals or not isinstance(raw_meals, list):
        print(f"[meal_plan_ai] 'meals' missing or not a list. keys={list(out.keys())}")
        return _rules_fallback(food_db, calorie_target, protein_target, goal), "rules", "bad_json"

    plan = []
    for m in raw_meals:
        meal_name  = m.get("meal", "Meal")
        items_raw  = m.get("items") or []
        items = []
        total_cal = total_pro = 0.0
        for it in items_raw:
            name    = str(it.get("name", ""))
            grams   = float(it.get("grams",    0))
            cal     = float(it.get("calories", 0))
            pro     = float(it.get("protein",  0))
            carbs   = float(it.get("carbs",    it.get("carbohydrates", 0)))
            fat     = float(it.get("fat",      0))
            if not name:
                continue
            items.append({
                "name":     name,
                "grams":    round(grams,  0),
                "calories": round(cal,    1),
                "protein":  round(pro,    1),
                "carbs":    round(carbs,  1),
                "fat":      round(fat,    1),
            })
            total_cal += cal
            total_pro += pro
        if items:
            plan.append({
                "meal":           meal_name,
                "items":          items,
                "total_calories": round(total_cal, 0),
                "total_protein":  round(total_pro,  1),
            })

    if not plan:
        print("[meal_plan_ai] Parsed response but no valid meals found.")
        return _rules_fallback(food_db, calorie_target, protein_target, goal), "rules", "empty_plan"

    return plan, "ai", "ok"


def refresh_meal_plan(food_db=None, calorie_target=2000, protein_target=50, goal="balanced"):
    return generate_meal_plan(food_db, calorie_target, protein_target, goal)


def _rules_fallback(food_db, calorie_target, protein_target, goal, n_meals=3):
    """Simple DB-based random plan used only when LLM is unavailable."""
    import pandas as pd
    if food_db is None or (hasattr(food_db, "empty") and food_db.empty):
        return []
    per_meal = calorie_target / n_meals
    plan = []
    for meal_name in ["Breakfast", "Lunch", "Dinner"]:
        pool = food_db.sample(min(60, len(food_db)), replace=True)
        items, total_cal, total_pro = [], 0.0, 0.0
        for _, row in pool.iterrows():
            if total_cal >= per_meal * 1.05:
                break
            c = float(row.get("Calories", 0))
            p = float(row.get("Protein",  0))
            if c <= 0:
                continue
            items.append({
                "name":     str(row.get("Description", row.get("Food", "Unknown"))),
                "calories": c,
                "protein":  p,
                "carbs":    float(row.get("Carbohydrates", 0)),
                "fat":      float(row.get("Fat", 0)),
                "grams":    100,
            })
            total_cal += c
            total_pro += p
        plan.append({
            "meal":           meal_name,
            "items":          items[:4],
            "total_calories": round(total_cal, 0),
            "total_protein":  round(total_pro,  1),
        })
    return plan
