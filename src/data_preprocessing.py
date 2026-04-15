
# src/data_preprocessing.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class NutritionDataPreprocessor:
    """
    Complete data preprocessing pipeline for nutrition dataset
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.df = None
    
    def load_data(self, filepath=None):
        """Load nutrition dataset from CSV"""
        if filepath is None:
            filepath = config.DATASET_PATH
        
        print(f"Loading dataset from: {filepath}")
        
        try:
            self.df = pd.read_csv(filepath)
            print(f"✓ Dataset loaded successfully")
            print(f"  - Rows: {self.df.shape[0]}")
            print(f"  - Columns: {self.df.shape[1]}")
            print(f"\nColumn names: {list(self.df.columns)}")
            return self.df
        except FileNotFoundError:
            print(f"✗ ERROR: Dataset not found at {filepath}")
            print(f"  Please download dataset and place it in data/raw/")
            raise
    
    def clean_data(self):
        """Clean data: handle missing values, duplicates, outliers"""
        print("\n" + "="*60)
        print("CLEANING DATA")
        print("="*60)
        
        initial_rows = self.df.shape[0]
        
        # Remove duplicates
        self.df = self.df.drop_duplicates()
        print(f"✓ Removed duplicates: {initial_rows - self.df.shape[0]} rows")
        
        # Identify numeric columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        print(f"✓ Numeric columns found: {len(numeric_cols)}")
        
        # Handle missing values in numeric columns
        for col in numeric_cols:
            missing = self.df[col].isnull().sum()
            if missing > 0:
                median_val = self.df[col].median()
                self.df[col].fillna(median_val, inplace=True)
                print(f"  - Filled {missing} missing values in '{col}' with median: {median_val:.2f}")
        
        # Remove rows with negative values
        before_negative = self.df.shape[0]
        for col in numeric_cols:
            self.df = self.df[self.df[col] >= 0]
        print(f"✓ Removed negative values: {before_negative - self.df.shape[0]} rows")
        
        # Remove extreme outliers (values > 99.9 percentile)
        before_outliers = self.df.shape[0]
        for col in numeric_cols:
            percentile_99 = self.df[col].quantile(0.999)
            self.df = self.df[self.df[col] <= percentile_99]
        print(f"✓ Removed extreme outliers: {before_outliers - self.df.shape[0]} rows")
        
        print(f"\n✓ Final cleaned dataset: {self.df.shape[0]} rows")
        return self.df
    
    def standardize_column_names(self):
        """Standardize column names for consistency"""
        print("\n" + "="*60)
        print("STANDARDIZING COLUMN NAMES")
        print("="*60)
        
        # Convert all columns to lowercase for matching
        self.df.columns = self.df.columns.str.lower().str.strip()
        
        # Common column name variations (expanded to handle your dataset)
        column_mapping = {
            # Energy/Calories
            'data.kilocalories': 'Calories',
            'energy': 'Calories',
            'energy_kcal': 'Calories',
            'kilocalories': 'Calories',
            
            # Protein
            'data.protein': 'Protein',
            'protein_g': 'Protein',
            
            # Carbohydrates
            'data.carbohydrate': 'Carbohydrates',
            'carbohydrate': 'Carbohydrates',
            'carbohydrate_g': 'Carbohydrates',
            'carbs': 'Carbohydrates',
            'total_carbohydrate': 'Carbohydrates',
            
            # Fat
            'data.fat.total lipid': 'Fat',
            'fat_g': 'Fat',
            'total_fat': 'Fat',
            'total lipid': 'Fat',
            
            # Fiber
            'data.fiber': 'Fiber',
            'fiber_g': 'Fiber',
            'dietary_fiber': 'Fiber',
            
            # Sugar
            'data.sugar total': 'Sugar',
            'sugars_g': 'Sugar',
            'sugars': 'Sugar',
            'total_sugars': 'Sugar',
            'sugar total': 'Sugar',
            
            # Keep other useful columns with cleaner names
            'data.fat.saturated fat': 'Saturated_Fat',
            'data.fat.monosaturated fat': 'Monounsaturated_Fat',
            'data.fat.polysaturated fat': 'Polyunsaturated_Fat',
            'data.cholesterol': 'Cholesterol',
            'data.major minerals.sodium': 'Sodium',
            'data.vitamins.vitamin c': 'Vitamin_C',
        }
        
        # Rename columns
        self.df.rename(columns=column_mapping, inplace=True)
        
        # Capitalize first letter of each column (for consistency)
        self.df.columns = self.df.columns.str.replace('_', ' ').str.title().str.replace(' ', '_')
        
        print(f"✓ Standardized columns")
        print(f"\nKey columns mapped:")
        key_cols = ['Calories', 'Protein', 'Carbohydrates', 'Fat', 'Fiber', 'Sugar']
        for col in key_cols:
            if col in self.df.columns:
                print(f"  ✓ {col}")
            else:
                print(f"  ✗ {col} (not found)")
        
        return self.df
        
    def create_features(self):
        """Create engineered features for better model performance"""
        print("\n" + "="*60)
        print("CREATING ENGINEERED FEATURES")
        print("="*60)
        
        # Ensure minimum required columns exist
        required = ['Calories', 'Protein', 'Carbohydrates', 'Fat']
        missing = [col for col in required if col not in self.df.columns]
        
        if missing:
            print(f"✗ ERROR: Missing required columns: {missing}")
            print(f"  Available columns: {list(self.df.columns)}")
            raise ValueError(f"Missing required columns: {missing}")
        
        # Feature 1: Calorie Density (per 100g)
        self.df['Calorie_Density'] = self.df['Calories'] / 100
        print("✓ Created: Calorie_Density")
        
        # Feature 2: Macro Nutrient Ratios
        # Protein contributes 4 cal/g, Carbs 4 cal/g, Fat 9 cal/g
        self.df['Protein_Ratio'] = (self.df['Protein'] * 4) / (self.df['Calories'] + 0.01)
        self.df['Carb_Ratio'] = (self.df['Carbohydrates'] * 4) / (self.df['Calories'] + 0.01)
        self.df['Fat_Ratio'] = (self.df['Fat'] * 9) / (self.df['Calories'] + 0.01)
        print("✓ Created: Protein_Ratio, Carb_Ratio, Fat_Ratio")
        
        # Feature 3: Health Score (composite metric)
        self.df['Health_Score'] = 0.0
        
        # Positive contributions
        if 'Fiber' in self.df.columns:
            self.df['Health_Score'] += self.df['Fiber'] * 2.0  # Fiber is good
        self.df['Health_Score'] += self.df['Protein'] * 1.5  # Protein is good
        
        # Negative contributions
        if 'Sugar' in self.df.columns:
            self.df['Health_Score'] -= self.df['Sugar'] * 0.8  # Sugar is bad
        self.df['Health_Score'] -= self.df['Fat'] * 0.5  # Excessive fat is bad
        self.df['Health_Score'] -= (self.df['Calories'] / 100) * 0.3  # High calories
        
        print("✓ Created: Health_Score")
        
        # Feature 4: Protein-to-Carb Ratio
        self.df['Protein_Carb_Ratio'] = self.df['Protein'] / (self.df['Carbohydrates'] + 0.01)
        print("✓ Created: Protein_Carb_Ratio")
        
        # Feature 5: Sugar-to-Fiber Ratio
        if 'Sugar' in self.df.columns and 'Fiber' in self.df.columns:
            self.df['Sugar_Fiber_Ratio'] = self.df['Sugar'] / (self.df['Fiber'] + 0.01)
            print("✓ Created: Sugar_Fiber_Ratio")
        
        print(f"\n✓ Total features in dataset: {self.df.shape[1]}")
        return self.df
    
    def create_labels(self):
        """
        Create classification labels based on nutritional thresholds
        0 = Healthy, 1 = Moderate Risk, 2 = Unhealthy
        """
        print("\n" + "="*60)
        print("CREATING CLASSIFICATION LABELS")
        print("="*60)
        
        def classify_nutrition(row):
            """Multi-criteria classification"""
            risk_score = 0
            
            # Criterion 1: High Calories
            if row.get('Calories', 0) > config.CALORIE_HIGH:
                risk_score += 2
            elif row.get('Calories', 0) > config.CALORIE_MODERATE:
                risk_score += 1
            
            # Criterion 2: High Sugar
            if row.get('Sugar', 0) > config.SUGAR_HIGH:
                risk_score += 2
            elif row.get('Sugar', 0) > config.SUGAR_MODERATE:
                risk_score += 1
            
            # Criterion 3: High Fat
            if row.get('Fat', 0) > config.FAT_HIGH:
                risk_score += 2
            elif row.get('Fat', 0) > config.FAT_MODERATE:
                risk_score += 1
            
            # Criterion 4: Low Fiber (bad)
            if row.get('Fiber', 0) < config.FIBER_LOW:
                risk_score += 1
            
            # Criterion 5: Low Protein (bad)
            if row.get('Protein', 0) < config.PROTEIN_LOW:
                risk_score += 1
            
            # Classification based on total risk score
            if risk_score >= 5:
                return 2  # Unhealthy
            elif risk_score >= 2:
                return 1  # Moderate Risk
            else:
                return 0  # Healthy
        
        # Apply classification
        self.df['Diet_Class'] = self.df.apply(classify_nutrition, axis=1)
        
        # Display distribution
        print("\nLabel Distribution:")
        label_counts = self.df['Diet_Class'].value_counts().sort_index()
        for label, count in label_counts.items():
            class_name = config.DIET_CLASSES[label]
            percentage = (count / len(self.df)) * 100
            print(f"  {label} ({class_name}): {count} samples ({percentage:.1f}%)")
        
        return self.df
    
    def prepare_features(self):
        """Prepare final feature set for model training"""
        print("\n" + "="*60)
        print("PREPARING FEATURES FOR MODEL")
        print("="*60)
        
        # Define feature columns
        feature_cols = [
            'Calories', 'Protein', 'Carbohydrates', 'Fat',
            'Calorie_Density', 'Protein_Ratio', 'Carb_Ratio', 'Fat_Ratio',
            'Health_Score', 'Protein_Carb_Ratio'
        ]
        
        # Add optional features if they exist
        optional_features = ['Fiber', 'Sugar', 'Sugar_Fiber_Ratio']
        for feat in optional_features:
            if feat in self.df.columns:
                feature_cols.append(feat)
        
        # Verify all features exist
        available_features = [col for col in feature_cols if col in self.df.columns]
        
        print(f"✓ Selected {len(available_features)} features:")
        for feat in available_features:
            print(f"  - {feat}")
        
        # Prepare X and y
        X = self.df[available_features].copy()
        y = self.df['Diet_Class'].copy()
        
        # Handle any remaining NaN values
        X.fillna(X.median(), inplace=True)
        
        print(f"\n✓ Feature matrix shape: {X.shape}")
        print(f"✓ Target vector shape: {y.shape}")
        
        return X, y, available_features
    
    def save_processed_data(self, filepath=None):
        """Save processed dataset to CSV"""
        if filepath is None:
            filepath = config.PROCESSED_DATA_PATH
        
        self.df.to_csv(filepath, index=False)
        print(f"\n✓ Processed data saved to: {filepath}")

def preprocess_pipeline():
    """
    Complete preprocessing pipeline
    Returns: X, y, feature_names, preprocessor object
    """
    print("\n" + "="*60)
    print("NUTRITION DATA PREPROCESSING PIPELINE")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = NutritionDataPreprocessor()
    
    # Step 1: Load data
    preprocessor.load_data()
    
    # Step 2: Standardize column names
    preprocessor.standardize_column_names()
    
    # Step 3: Clean data
    preprocessor.clean_data()
    
    # Step 4: Create features
    preprocessor.create_features()
    
    # Step 5: Create labels
    preprocessor.create_labels()
    
    # Step 6: Save processed data
    preprocessor.save_processed_data()
    
    # Step 7: Prepare features for ML
    X, y, feature_names = preprocessor.prepare_features()
    
    print("\n" + "="*60)
    print("✓ PREPROCESSING COMPLETED SUCCESSFULLY")
    print("="*60)
    
    return X, y, feature_names, preprocessor

if __name__ == "__main__":
    # Run preprocessing pipeline
    X, y, features, preprocessor = preprocess_pipeline()
    print(f"\n✓ Ready for model training!")
    print(f"  - Features: {len(features)}")
    print(f"  - Samples: {len(X)}")
    print(f"  - Classes: {len(y.unique())}")