# AI-Based Nutrition Analysis System

## LLM setup (Gemini)

The app uses **Google Gemini** when a Gemini API key is provided.

1. **Option A – Environment variable (recommended)**  
   In your terminal before running the app:
   ```bash
   export GEMINI_API_KEY="your_api_key_here"
   streamlit run app/streamlit_app.py
   ```

2. **Option B – Streamlit secrets**  
   Create `.streamlit/secrets.toml` in the project root and add:
   ```toml
   GEMINI_API_KEY = "your_api_key_here"
   ```
   Do not commit this file or share your key. Add `.streamlit/secrets.toml` to `.gitignore` if you use git.

If no Gemini key is set, the app can fall back to OpenAI when `OPENAI_API_KEY` is set; otherwise LLM features (nutrient-from-text, illness suggestions, improvement areas) use rule-based fallbacks.

## Running the app

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Python version

Use Python 3.8–3.11 (3.10 or 3.11 recommended). See `requirements.txt` for dependencies.
