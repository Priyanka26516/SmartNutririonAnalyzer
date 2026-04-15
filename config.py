
# config.py
import os

# ============================================
# PROJECT CONFIGURATION
# ============================================

# Project Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Dataset Paths
DATASET_PATH = os.path.join(RAW_DATA_DIR, 'nutrition_dataset.csv')
PROCESSED_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, 'cleaned_nutrition_data.csv')

# Model Paths
MODEL_PATH = os.path.join(MODELS_DIR, 'nutrition_classifier.pkl')
SCALER_PATH = os.path.join(MODELS_DIR, 'scaler.pkl')

# ============================================
# NUTRITIONAL THRESHOLDS (per 100g serving)
# ============================================

# Calorie thresholds
CALORIE_LOW = 100
CALORIE_MODERATE = 300
CALORIE_HIGH = 500

# Protein thresholds
PROTEIN_LOW = 5
PROTEIN_MODERATE = 10
PROTEIN_HIGH = 20

# Fat thresholds
FAT_LOW = 5
FAT_MODERATE = 15
FAT_HIGH = 25

# Sugar thresholds
SUGAR_LOW = 5
SUGAR_MODERATE = 15
SUGAR_HIGH = 25

# Fiber thresholds (higher is better)
FIBER_LOW = 2
FIBER_MODERATE = 5
FIBER_HIGH = 10

# ============================================
# MODEL PARAMETERS
# ============================================

TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

# Classification Labels
DIET_CLASSES = {
    0: 'Healthy',
    1: 'Moderate Risk',
    2: 'Unhealthy'
}

# Feature columns
FEATURE_COLUMNS = [
    'Calories', 'Protein', 'Carbohydrates', 'Fat', 
    'Fiber', 'Sugar', 'Calorie_Density',
    'Protein_Ratio', 'Carb_Ratio', 'Fat_Ratio', 'Health_Score'
]

# ============================================
# LLM CONFIGURATION (API keys are set in the app UI only — see sidebar)
# ============================================
# Gemini REST model id (v1beta generateContent). Override with GEMINI_MODEL or NUTRITION_GEMINI_MODEL.
# Example: gemini-3-flash-preview (check Google AI Studio for current free-tier models).
GEMINI_MODEL = (
    os.environ.get("GEMINI_MODEL")
    or os.environ.get("NUTRITION_GEMINI_MODEL")
    or "gemini-3-flash-preview"
)
LLM_MODEL = os.environ.get('NUTRITION_LLM_MODEL', 'gpt-4o-mini')
LLM_BASE_URL = os.environ.get('NUTRITION_LLM_BASE_URL', None)  # Optional for compatible endpoints

# ============================================
# USER DATA (SQLite) - local to this project folder only
# ============================================
# DB lives in project/data/; directory is created on first use. No external config.
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, 'nutrition_app.db')