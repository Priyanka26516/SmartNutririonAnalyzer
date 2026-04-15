import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys, os
from datetime import date, timedelta

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# Clear any stale module caches so Streamlit always loads fresh code.
for _m in ("src.meal_planner", "src.meal_plan_ai", "src.db"):
    sys.modules.pop(_m, None)

import config
from src.recommendation_engine import NutritionRecommendationEngine
from src.nutrient_lookup import search_foods, predict_nutrients_from_description, get_category_fallback_nutrients
from src.user_store import list_profiles, get_profile, create_profile, update_profile, get_or_create_default_profile
from src.meal_plan_ai import generate_meal_plan, refresh_meal_plan
from src.meal_logger import log_meal, get_daily_totals, get_average_nutrients_over_period, get_weekly_or_monthly_totals
from src.illness_recommendations import get_illness_recommendations, get_improvement_areas
from src.db import init_db, add_user_food, get_user_foods, seed_demo_data, register_user, authenticate_user
from src.api_settings import load_api_settings, save_api_settings
from src.api_key_store import set_llm_api_keys

st.set_page_config(page_title="NutriAI", page_icon="🥗", layout="wide", initial_sidebar_state="expanded")

# ── Global CSS: theme-aware (follows system light/dark) ───────
st.markdown("""<style>
    /* Layout — wide mode + readable measure; no empty third-column gap from lopsided columns */
    .block-container{padding:1rem clamp(1rem,3vw,2rem) 1rem clamp(1rem,3vw,2rem) !important;max-width:min(1200px,100%)}
    section[data-testid="stSidebar"] .block-container{padding-top:.5rem;max-width:100%}
    @media (max-width:768px){
        .block-container{padding:.75rem 1rem !important}
    }
    /* Typography */
    h1,h2,h3{margin:0 0 .4rem 0 !important;letter-spacing:-.02em}
    h1{font-size:1.6rem !important}
    h2{font-size:1.25rem !important}
    h3{font-size:1.05rem !important}
    p,li,.stMarkdown{font-size:.92rem;line-height:1.5}
    /* Buttons — inherit theme colors, no hardcoded bg */
    .stButton>button{border-radius:6px;font-weight:500;font-size:.85rem;padding:.35rem 1rem;transition:all .15s}
    .stButton>button[kind="primary"]{background:#10b981 !important;color:#fff !important;border-color:#10b981 !important}
    .stButton>button[kind="primary"]:hover{background:#059669 !important}
    /* Metrics */
    [data-testid="stMetricValue"]{font-size:1.3rem !important}
    [data-testid="stMetricLabel"]{font-size:.78rem !important;text-transform:uppercase;letter-spacing:.04em;opacity:.7}
    /* Forms */
    .stTextInput>div>div>input,.stNumberInput>div>div>input,.stSelectbox>div>div{font-size:.88rem;border-radius:6px}
    /* Tabs */
    .stTabs [data-baseweb="tab"]{font-size:.85rem;padding:.4rem .8rem}
    /* Classification badges */
    .badge{display:inline-block;padding:2px 10px;border-radius:12px;font-size:.82rem;font-weight:600}
    .badge-healthy{background:#d1fae5;color:#065f46}
    .badge-moderate{background:#fef3c7;color:#92400e}
    .badge-unhealthy{background:#fee2e2;color:#991b1b}
    /* Recommendation pill — semi-transparent so it works in both themes */
    .rec-pill{background:rgba(16,185,129,.1);padding:.4rem .8rem;border-radius:6px;margin:.25rem 0;border-left:3px solid #10b981;font-size:.88rem}
</style>""", unsafe_allow_html=True)


# ── DB init + seed ────────────────────────────────────────────
init_db()
seed_demo_data()


# ── Caching ───────────────────────────────────────────────────
@st.cache_resource
def load_engine():
    try:
        return NutritionRecommendationEngine()
    except Exception as e:
        st.error(f"Model load error: {e}")
        return None

@st.cache_data
def load_food_database():
    try:
        df = pd.read_csv(config.PROCESSED_DATA_PATH)
        uf = get_user_foods()
        if uf:
            df = pd.concat([df, pd.DataFrame(uf)], ignore_index=True)
        return df
    except Exception as e:
        st.error(f"DB load error: {e}")
        return None


# ── Persistent local session ──────────────────────────────────
_SESSION_FILE = os.path.join(config.DATA_DIR, '.session')

def _save_session(user_id):
    """Write logged-in user id to a local file so login survives refresh."""
    try:
        with open(_SESSION_FILE, 'w') as f:
            f.write(str(user_id))
    except Exception:
        pass

def _load_session():
    """Read saved user id from local file. Returns user dict or None."""
    try:
        if os.path.exists(_SESSION_FILE):
            with open(_SESSION_FILE, 'r') as f:
                uid = int(f.read().strip())
            from src.db import get_connection
            conn = get_connection()
            row = conn.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
            conn.close()
            if row:
                return dict(row)
    except Exception:
        pass
    return None

def _clear_session():
    """Remove local session file on logout."""
    try:
        if os.path.exists(_SESSION_FILE):
            os.remove(_SESSION_FILE)
    except Exception:
        pass


def _ensure_api_keys_hydrated():
    """Load saved API keys from disk into session_state once per session (after login)."""
    if "api_keys_hydrated" not in st.session_state:
        d = load_api_settings()
        st.session_state["api_gemini_key"] = d.get("gemini", "") or ""
        st.session_state["api_openai_key"] = d.get("openai", "") or ""
        st.session_state["api_keys_hydrated"] = True


# ── Auth gate ─────────────────────────────────────────────────
def show_auth():
    """Login / Signup screen. Returns True once logged in."""
    if st.session_state.get('user'):
        return True

    # Try restoring from local file (persists across browser refresh)
    saved = _load_session()
    if saved:
        st.session_state.user = saved
        st.session_state.active_profile_id = get_or_create_default_profile(saved['id'])
        return True

    st.markdown('<div style="text-align:center;margin-top:4rem"><h1>🥗 NutriAI</h1><p style="opacity:.6">AI-Powered Nutrition Analysis</p></div>', unsafe_allow_html=True)
    tab_login, tab_signup = st.tabs(["Log in", "Sign up"])

    with tab_login:
        with st.form("login"):
            u = st.text_input("Username or email", placeholder="demo or demo@nutriai.local")
            p = st.text_input("Password", type="password", placeholder="demo123")
            col1, col2 = st.columns([1, 2])
            with col1:
                go_btn = st.form_submit_button("Log in", type="primary", use_container_width=True)
            with col2:
                st.caption("Demo: **demo** / **demo123** (or email **demo@nutriai.local**)")
            if go_btn:
                user = authenticate_user(u, p)
                if user:
                    st.session_state.user = user
                    st.session_state.active_profile_id = get_or_create_default_profile(user['id'])
                    _save_session(user['id'])
                    st.experimental_rerun()
                else:
                    st.error("Invalid credentials")

    with tab_signup:
        with st.form("signup"):
            nu = st.text_input("Choose username", key="su_u")
            ne = st.text_input("Email", key="su_e", placeholder="you@example.com")
            nd = st.text_input("Display name", key="su_d")
            np_ = st.text_input("Password", type="password", key="su_p")
            np2 = st.text_input("Confirm password", type="password", key="su_p2")
            if st.form_submit_button("Create account", type="primary", use_container_width=True):
                if not nu or not np_:
                    st.warning("Fill username and password")
                elif np_ != np2:
                    st.warning("Passwords don't match")
                else:
                    res = register_user(nu, np_, nd, ne)
                    if res == "ok":
                        st.success("Account created. Log in now.")
                    elif res == "no_email":
                        st.warning("Email is required")
                    elif res == "bad_email":
                        st.warning("Enter a valid email address")
                    elif res == "username_taken":
                        st.error("Username already taken")
                    elif res == "email_taken":
                        st.error("Email already registered")
                    else:
                        st.error("Could not create account. Try again.")
    return False


# ── Badge helper ──────────────────────────────────────────────
def badge(class_name):
    m = {'Healthy': 'badge-healthy', 'Moderate Risk': 'badge-moderate', 'Unhealthy': 'badge-unhealthy'}
    st.markdown(f'<span class="badge {m.get(class_name, "")}">{class_name}</span>', unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────
def main():
    if not show_auth():
        return

    _ensure_api_keys_hydrated()

    user = st.session_state.user
    engine = load_engine()
    food_db = load_food_database()
    if engine is None:
        st.stop()
    pid = st.session_state.get('active_profile_id')

    # Sidebar nav
    with st.sidebar:
        st.markdown(f"**{user.get('display_name', user['username'])}**")
        if user.get("email"):
            st.caption(user["email"])
        with st.expander("API configuration", expanded=False):
            st.caption(
                "LLM features use keys you enter here only (not environment variables). "
                "Saved locally in `data/api_settings.json` on this machine."
            )
            st.text_input(
                "Gemini API key",
                type="password",
                key="api_gemini_key",
                help="If set, Gemini is used first for AI features.",
            )
            st.text_input(
                "OpenAI API key",
                type="password",
                key="api_openai_key",
                help="Used when the Gemini key is empty.",
            )
            if st.button("Save API keys", use_container_width=True):
                save_api_settings(
                    st.session_state.get("api_gemini_key", ""),
                    st.session_state.get("api_openai_key", ""),
                )
                st.success("Saved.")
        set_llm_api_keys(
            gemini=st.session_state.get("api_gemini_key", ""),
            openai=st.session_state.get("api_openai_key", ""),
        )
        pages = ["Food Analysis", "Meal Plan", "Health Tracking", "Profile", "Database", "Add Food", "Stats", "About"]
        icons = ["🔍", "🍽️", "📋", "👤", "📊", "➕", "📈", "ℹ️"]
        if 'page' not in st.session_state:
            st.session_state.page = "Food Analysis"
        for ic, pg in zip(icons, pages):
            if st.button(
                f"{ic}  {pg}",
                key=f"nav_{pg}",
                use_container_width=True,
                type="primary" if st.session_state.page == pg else "secondary",
            ):
                st.session_state.page = pg
                st.experimental_rerun()
        st.markdown("---")
        if st.button("Logout", use_container_width=True):
            _clear_session()
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.experimental_rerun()

    page = st.session_state.page

    # ── FOOD ANALYSIS ─────────────────────────────────────────
    if page == "Food Analysis":
        st.markdown("## 🔍 Food Analysis")
        st.caption(
            "All macros below are **per 100 g** (same as the nutrition model). "
            "Look up a food in the app database, or get estimated numbers—then **Analyze** runs the classifier on those values."
        )
        with st.expander("How this page works", expanded=False):
            st.markdown(
                """
1. **Search the database** — Finds rows in the built-in food list that match your text. Pick one to copy its **exact** nutrients per 100 g into the form below.
2. **Estimate with AI** — Uses an LLM if you added API keys under **API configuration** in the sidebar (saved on this device). If the LLM call fails or no keys are set, fills from **database averages** instead.
3. **Edit the numbers** if you need to (e.g. different portion idea).
4. **Analyze** — Runs the **machine learning** health model on whatever is in the form (not a second AI call).
"""
            )

        st.markdown("##### Step 1 — Find or estimate nutrients")
        q = st.text_input(
            "Food name or description",
            placeholder="e.g. grilled chicken, banana smoothie, oatmeal",
            help="Used for database search or as the text sent to the AI (estimate).",
        )
        b1, b2 = st.columns(2)
        with b1:
            search_btn = st.button(
                "Search database",
                use_container_width=True,
                help="Match your text against food names and categories in this app’s dataset. Choose a result to fill the form.",
            )
        with b2:
            ai_btn = st.button(
                "Estimate with AI",
                use_container_width=True,
                help="Fills macros using an LLM (if configured) or database averages as fallback. Estimates are approximate, per 100 g.",
            )

        if search_btn and q and food_db is not None:
            m = search_foods(food_db, q, 10)
            st.session_state.search_results = m
        if ai_btn and q:
            with st.spinner("Calling AI or database averages (per 100 g)…"):
                _pred = predict_nutrients_from_description(q)
                if (
                    not isinstance(_pred, tuple)
                    or len(_pred) != 2
                ):
                    est, llm_reason = None, "llm_empty"
                else:
                    est, llm_reason = _pred
                st.session_state.pop("macro_source_detail", None)
                if est:
                    st.session_state["macro_source"] = "ai"
                    st.session_state.pop("macro_source_detail", None)
                elif food_db is not None:
                    est = get_category_fallback_nutrients(food_db, q)
                    if est:
                        st.session_state["macro_source"] = "avg"
                        st.session_state["macro_source_detail"] = llm_reason
                    else:
                        st.session_state.pop("macro_source", None)
                else:
                    st.session_state.pop("macro_source", None)
            if est:
                for k in ('calories', 'protein', 'fat', 'fiber', 'sugar'):
                    st.session_state[k] = est.get(k, 0)
                st.session_state['carbs'] = est.get('carbohydrates', 0)
                st.session_state.pop('search_results', None)
                st.experimental_rerun()
            else:
                st.warning(
                    "No estimate available. Set a Gemini or OpenAI key in **API configuration** (sidebar), click **Save API keys**, or try **Search database** with different words."
                )

        if st.session_state.get('search_results') is not None:
            sr = st.session_state.search_results
            st.markdown("##### Step 1b — Pick a database match")
            if sr:
                names = [f"{m['name'][:55]} — {m['calories']:.0f} kcal" for m in sr]
                idx = st.selectbox(
                    "Matching foods",
                    range(len(names)),
                    format_func=lambda i: names[i],
                    help="Choose one row; its per-100 g values will be copied into the form.",
                )
                if st.button("Use this food"):
                    m = sr[idx]
                    st.session_state.calories = m['calories']
                    st.session_state.protein = m['protein']
                    st.session_state.carbs = m.get('carbohydrates', m.get('carbs', 0))
                    st.session_state.fat = m['fat']
                    st.session_state.fiber = m['fiber']
                    st.session_state.sugar = m['sugar']
                    st.session_state["macro_source"] = "db"
                    st.session_state.pop("macro_source_detail", None)
                    st.session_state.pop('search_results', None)
                    st.experimental_rerun()
            else:
                st.info("No foods matched that text. Try different keywords or use **Estimate with AI**.")

        src = st.session_state.get("macro_source")
        detail = st.session_state.get("macro_source_detail")
        if src == "ai":
            st.info("**Values below** were filled from an **AI estimate** (approximate, per 100 g). You can edit them before analyzing.")
        elif src == "avg":
            if detail == "no_client":
                st.warning(
                    "**You used Estimate with AI**, but the LLM client could not be loaded. "
                    "**Values below** are **database averages** (category or whole dataset) instead. "
                    "Fix any import errors, or use **Search database** for exact rows."
                )
            elif detail == "no_key":
                st.warning(
                    "**You used Estimate with AI**, but **no API keys are set**. "
                    "Open **API configuration** in the sidebar, paste a Gemini or OpenAI key, click **Save API keys**, then try again. "
                    "**Values below** are **database averages** only."
                )
            elif detail == "error":
                st.warning(
                    "**You used Estimate with AI**, but something **crashed while calling the LLM**. "
                    "**Values below** are **database averages** as a fallback. Check the terminal for errors."
                )
            else:
                st.warning(
                    "**You used Estimate with AI**, but the **LLM did not return usable data** "
                    "(invalid key, network error, quota, or bad response). "
                    "**Values below** are **database averages** as a fallback. Check keys under **API configuration**."
                )
        elif src == "db":
            st.success("**Values below** come from the **selected database row** (per 100 g). You can edit them before analyzing.")

        st.markdown("---")
        st.markdown("##### Step 2 — Macros (per 100 g) & analyze")
        st.caption("Edit if needed, then run the classifier on these numbers.")
        with st.form("analyze"):
            row1 = st.columns(3)
            cal = row1[0].number_input("Calories", 0.0, 1000.0, float(st.session_state.get('calories', 250)), 10.0)
            pro = row1[1].number_input("Protein", 0.0, 100.0, float(st.session_state.get('protein', 10)), 1.0)
            car = row1[2].number_input("Carbs", 0.0, 100.0, float(st.session_state.get('carbs', 30)), 1.0)
            row2 = st.columns(3)
            ft = row2[0].number_input("Fat", 0.0, 100.0, float(st.session_state.get('fat', 8)), 1.0)
            fib = row2[1].number_input("Fiber", 0.0, 50.0, float(st.session_state.get('fiber', 2)), 0.5)
            sug = row2[2].number_input("Sugar", 0.0, 100.0, float(st.session_state.get('sugar', 5)), 1.0)
            run = st.form_submit_button(
                "Run analysis (ML model)",
                type="primary",
                use_container_width=True,
                help="Classifies this food and shows health score, chart, and tips using the trained model—not the LLM.",
            )

        if run:
            report = engine.analyze_food(cal, pro, car, ft, fib, sug)
            cls_name = report['classification']['class_name']

            r1, r2 = st.columns([1, 1])
            with r1:
                badge(cls_name)
                hs = (fib*2+pro*1.5)-(sug*0.8+ft*0.5+(cal/100)*0.3)
                st.metric("Health Score", f"{hs:.1f}")
                for nutrient, assessment in report['nutritional_assessment'].items():
                    st.caption(f"**{nutrient.title()}**: {assessment}")
            with r2:
                fig = go.Figure(go.Scatterpolar(
                    r=[pro, car, ft, fib, cal/10],
                    theta=['Protein','Carbs','Fat','Fiber','Cal/10'],
                    fill='toself', line_color='#10b981'
                ))
                fig.update_layout(height=280, margin=dict(t=20,b=20,l=40,r=40),
                    polar=dict(radialaxis=dict(visible=True, range=[0, max(pro,car,ft,fib,cal/10)*1.3 or 10])))
                st.plotly_chart(fig, use_container_width=True)

            for rec in report['recommendations']:
                st.markdown(f'<div class="rec-pill">{rec}</div>', unsafe_allow_html=True)

            if cls_name in ("Moderate Risk", "Unhealthy"):
                alts = engine.find_similar_foods(cal, pro, car, ft, n=3, healthier_only=True)
                if alts:
                    st.markdown("### Healthier alternatives")
                    for a in alts:
                        st.write(f"- **{a['name']}**: {a['calories']:.0f} kcal, {a['protein']:.1f}g protein")

    # ── MEAL PLAN ─────────────────────────────────────────────
    elif page == "Meal Plan":
        st.markdown("## 🍽️ Meal Plan")
        profile = get_profile(pid) if pid else None
        dc = (profile.get("daily_calorie_target") if profile else None) or 2000
        dp = (profile.get("protein_target") if profile else None) or 50
        with st.form("mp"):
            c1, c2, c3 = st.columns(3)
            cal_t = c1.number_input("Calories", 800, 5000, int(dc), 100)
            pro_t = c2.number_input("Protein (g)", 0, 300, int(dp), 5)
            goal  = c3.selectbox("Goal", ["balanced", "weight_management", "high_protein"],
                                 format_func=lambda x: x.replace("_", " ").title())
            if st.form_submit_button("Generate", type="primary", use_container_width=True):
                with st.spinner("Asking Gemini to build your meal plan…"):
                    plan, src, reason = generate_meal_plan(food_db, cal_t, pro_t, goal)
                st.session_state.meal_plan        = plan
                st.session_state.meal_plan_source = src
                st.session_state.meal_plan_reason = reason
                st.session_state.mp_params        = (cal_t, pro_t, goal)

        src    = st.session_state.get("meal_plan_source")
        reason = st.session_state.get("meal_plan_reason", "")
        if src == "ai":
            st.success("Generated by Gemini AI.")
        elif src == "rules":
            msgs = {
                "no_key":       "No Gemini API key — open **API configuration** in the sidebar and save your key.",
                "llm_empty":    "Gemini returned an empty response (check your key or quota).",
                "bad_json":     "Gemini response format was unexpected.",
                "empty_plan":   "Gemini returned no valid meals.",
                "error":        "Error calling Gemini — see terminal.",
                "import_error": "Could not load the LLM client.",
            }
            st.warning("Showing database fallback. " + msgs.get(reason, reason or "Unknown reason."))

        if st.session_state.get("meal_plan"):
            for meal in st.session_state.meal_plan:
                with st.expander(
                    f"**{meal['meal']}** — {meal['total_calories']:.0f} kcal  |  {meal['total_protein']:.1f}g protein"
                ):
                    for it in meal["items"]:
                        g = it.get("grams")
                        suffix = f" ({g:.0f} g)" if g else ""
                        st.write(
                            f"- **{it['name']}**{suffix}: "
                            f"{it['calories']:.0f} kcal, "
                            f"{it['protein']:.1f}g protein, "
                            f"{it.get('carbs', 0):.1f}g carbs, "
                            f"{it.get('fat', 0):.1f}g fat"
                        )
            if st.button("Regenerate"):
                params = st.session_state.get("mp_params", (2000, 50, "balanced"))
                with st.spinner("Asking Gemini for a fresh plan…"):
                    plan, rsrc, rreason = refresh_meal_plan(food_db, *params)
                st.session_state.meal_plan        = plan
                st.session_state.meal_plan_source = rsrc
                st.session_state.meal_plan_reason = rreason
                st.experimental_rerun()

    # ── HEALTH TRACKING ───────────────────────────────────────
    elif page == "Health Tracking":
        st.markdown("## 📋 Health Tracking")
        tab1, tab2, tab3 = st.tabs(["Log", "Today", "Progress"])

        with tab1:
            c1, c2 = st.columns(2)
            log_date = c1.date_input("Date", value=date.today(), label_visibility="collapsed")
            mt = c2.selectbox("Meal", ["breakfast","lunch","dinner","snack"], label_visibility="collapsed")
            sq = st.text_input("Search food", placeholder="type to search...", label_visibility="collapsed")
            if sq and food_db is not None:
                ms = search_foods(food_db, sq, 8)
                if ms:
                    ns = [f"{m['name'][:50]} — {m['calories']:.0f} kcal" for m in ms]
                    ix = st.selectbox("Pick", range(len(ns)), format_func=lambda i: ns[i], label_visibility="collapsed")
                    sv = st.number_input("Servings (x100g)", 0.1, 10.0, 1.0, 0.1)
                    if st.button("Log it", type="primary"):
                        m = ms[ix]
                        log_meal(pid, str(log_date), mt, m['name'],
                                 m['calories']*sv, m['protein']*sv, m.get('carbohydrates', m.get('carbs',0))*sv,
                                 m['fat']*sv, m['fiber']*sv, m['sugar']*sv, sv)
                        st.success("Logged")

        with tab2:
            t = get_daily_totals(pid, str(date.today()))
            mc = st.columns(4)
            mc[0].metric("Calories", f"{t['calories']:.0f}")
            mc[1].metric("Protein", f"{t['protein']:.1f}g")
            mc[2].metric("Carbs", f"{t['carbs']:.1f}g")
            mc[3].metric("Fat", f"{t['fat']:.1f}g")

        with tab3:
            c1, c2 = st.columns(2)
            sd = c1.date_input("From", date.today()-timedelta(days=14), key="ps")
            ed = c2.date_input("To", date.today(), key="pe")
            dt = get_weekly_or_monthly_totals(pid, str(sd), str(ed))
            if dt:
                df = pd.DataFrame(dt)
                fig = px.bar(df, x='date', y='calories', height=260,
                             color_discrete_sequence=['#10b981'])
                fig.update_layout(margin=dict(t=10,b=30,l=40,r=10), xaxis_title="", yaxis_title="kcal")
                st.plotly_chart(fig, use_container_width=True)
                avg = get_average_nutrients_over_period(pid, str(sd), str(ed))
                profile = get_profile(pid)
                goals = {'daily_calorie_target': profile.get('daily_calorie_target'), 'protein_target': profile.get('protein_target')} if profile else {}
                for b in get_improvement_areas(avg, goals):
                    st.markdown(f'<div class="rec-pill">{b}</div>', unsafe_allow_html=True)
            else:
                st.info("No meals logged in this period")

            st.markdown("---")
            st.markdown("#### Feeling unwell?")
            cond = st.selectbox("Condition", ["cold / flu","upset stomach","low energy","general recovery"], label_visibility="collapsed")
            if st.button("Get suggestions"):
                for r in get_illness_recommendations(cond, food_db):
                    st.write(f"- **{r.get('food','')}**: {r.get('reason','')}")

    # ── PROFILE ───────────────────────────────────────────────
    elif page == "Profile":
        st.markdown("## 👤 Profile")
        uid = user['id']
        profiles = list_profiles(uid)
        if not profiles:
            with st.form("cp"):
                n = st.text_input("Name", value=user.get('display_name',''))
                c = st.number_input("Daily calorie target", 1000, 5000, 2000, 100)
                p = st.number_input("Protein target (g)", 0, 300, 50, 5)
                g = st.selectbox("Goal", ["balanced","weight_management","high_protein"], format_func=lambda x: x.replace("_"," ").title())
                if st.form_submit_button("Create", type="primary"):
                    create_profile(uid, n, c, p, g, [])
                    st.session_state.active_profile_id = get_or_create_default_profile(uid)
                    st.experimental_rerun()
        else:
            p = profiles[0]
            st.session_state.active_profile_id = p['id']
            with st.form("ep"):
                n = st.text_input("Name", value=p.get('name',''))
                c = st.number_input("Daily calorie target", 1000, 5000, int(p.get('daily_calorie_target') or 2000), 100)
                pr = st.number_input("Protein target (g)", 0, 300, int(p.get('protein_target') or 50), 5)
                gl = ["balanced","weight_management","high_protein"]
                gi = gl.index(p.get('goal','balanced')) if p.get('goal','balanced') in gl else 0
                g = st.selectbox("Goal", gl, index=gi, format_func=lambda x: x.replace("_"," ").title())
                if st.form_submit_button("Save", type="primary"):
                    update_profile(p['id'], name=n, daily_calorie_target=c, protein_target=pr, goal=g)
                    st.success("Saved")

    # ── DATABASE ──────────────────────────────────────────────
    elif page == "Database":
        st.markdown("## 📊 Database Explorer")
        if food_db is not None:
            c1, c2, c3 = st.columns(3)
            df_filter = c1.multiselect("Class", ["Healthy","Moderate Risk","Unhealthy"], default=["Healthy","Moderate Risk","Unhealthy"])
            cal_r = c2.slider("Calories", 0, int(food_db['Calories'].max()), (0, int(food_db['Calories'].max())))
            sort = c3.selectbox("Sort", ['Calories','Protein','Carbohydrates','Fat','Health_Score'])
            cm = {"Healthy":0,"Moderate Risk":1,"Unhealthy":2}
            fdb = food_db[food_db['Diet_Class'].isin([cm[x] for x in df_filter])]
            fdb = fdb[(fdb['Calories']>=cal_r[0])&(fdb['Calories']<=cal_r[1])]
            fdb = fdb.sort_values(sort, ascending=False)
            dc = ['Calories','Protein','Carbohydrates','Fat','Fiber','Sugar','Diet_Class']
            dc = [c for c in dc if c in fdb.columns]
            dd = fdb[dc].head(100).copy()
            if 'Diet_Class' in dd.columns:
                dd['Diet_Class'] = dd['Diet_Class'].map(config.DIET_CLASSES)
            st.dataframe(dd, use_container_width=True, height=400)

    # ── ADD FOOD ──────────────────────────────────────────────
    elif page == "Add Food":
        st.markdown("## ➕ Add Food")
        with st.form("af"):
            nm = st.text_input("Food name")
            cat = st.text_input("Category", value="User")
            af1 = st.columns(3)
            cal = af1[0].number_input("Cal", 0.0, 1000.0, 200.0, 10.0)
            pro = af1[1].number_input("Prot", 0.0, 100.0, 5.0, 0.5)
            car = af1[2].number_input("Carb", 0.0, 100.0, 30.0, 0.5)
            af2 = st.columns(3)
            ft = af2[0].number_input("Fat", 0.0, 100.0, 8.0, 0.5)
            fb = af2[1].number_input("Fib", 0.0, 50.0, 1.0, 0.5)
            sg = af2[2].number_input("Sug", 0.0, 100.0, 10.0, 0.5)
            if st.form_submit_button("Add", type="primary"):
                if nm.strip():
                    add_user_food(nm.strip(), cat.strip() or 'User', cal, pro, car, ft, fb, sg, 0)
                    load_food_database.clear()
                    st.success("Added")
                else:
                    st.warning("Enter a name")

    # ── STATS ─────────────────────────────────────────────────
    elif page == "Stats":
        st.markdown("## 📈 Statistics")
        if food_db is not None:
            mc = st.columns(4)
            mc[0].metric("Total foods", f"{len(food_db):,}")
            mc[1].metric("Healthy %", f"{(food_db['Diet_Class']==0).mean()*100:.1f}%")
            mc[2].metric("Avg cal", f"{food_db['Calories'].mean():.0f}")
            mc[3].metric("Avg protein", f"{food_db['Protein'].mean():.1f}g")
            c1, c2 = st.columns(2)
            with c1:
                cc = food_db['Diet_Class'].value_counts().sort_index()
                fig = px.pie(values=cc.values, names=[config.DIET_CLASSES[i] for i in cc.index],
                             color_discrete_sequence=['#10b981','#f59e0b','#ef4444'], height=280)
                fig.update_layout(margin=dict(t=10,b=10,l=10,r=10))
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                avg_cls = food_db.groupby('Diet_Class')[['Calories','Protein','Fat','Sugar']].mean()
                avg_cls.index = [config.DIET_CLASSES[i] for i in avg_cls.index]
                fig = px.bar(avg_cls, barmode='group', height=280)
                fig.update_layout(margin=dict(t=10,b=30,l=40,r=10))
                st.plotly_chart(fig, use_container_width=True)

    # ── ABOUT ─────────────────────────────────────────────────
    elif page == "About":
        st.markdown("""## ℹ️ About
**NutriAI** uses machine learning to classify foods and provide personalized nutrition recommendations.

**Features**: Food search & AI estimation, meal planning, health tracking, illness suggestions, user profiles.

**Stack**: Streamlit, Scikit-learn, Plotly, SQLite, Google Gemini (optional).

**Demo account**: `demo` / `demo123` — pre-loaded with 14 days of meal data.
""")


if __name__ == "__main__":
    main()
