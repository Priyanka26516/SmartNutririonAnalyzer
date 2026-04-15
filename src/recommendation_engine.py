# src/recommendation_engine.py
import pandas as pd
import numpy as np
import joblib
import json
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class NutritionRecommendationEngine:
    """
    Recommendation engine for nutrition alternatives and meal planning
    """
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.food_database = None
        self.feature_names = None
        self.load_model()
        self.load_food_database()
    
    def load_model(self):
        """Load trained model and scaler"""
        try:
            self.model = joblib.load(config.MODEL_PATH)
            self.scaler = joblib.load(config.SCALER_PATH)
            
            # Load feature names to ensure correct order
            feature_names_path = os.path.join(
                os.path.dirname(config.MODEL_PATH), 
                'feature_names.json'
            )
            if os.path.exists(feature_names_path):
                with open(feature_names_path, 'r') as f:
                    self.feature_names = json.load(f)
                print(f"✓ Model loaded with {len(self.feature_names)} features")
            else:
                # Fallback: define features manually (must match training exactly)
                self.feature_names = [
                    'Calories', 'Protein', 'Carbohydrates', 'Fat',
                    'Calorie_Density', 'Protein_Ratio', 'Carb_Ratio', 'Fat_Ratio',
                    'Health_Score', 'Protein_Carb_Ratio', 'Fiber', 'Sugar',
                    'Sugar_Fiber_Ratio'
                ]
                print(f"⚠ Using default feature names: {len(self.feature_names)} features")
            
            print("✓ Model and scaler loaded successfully")
        except FileNotFoundError:
            print("✗ ERROR: Model files not found. Please train model first.")
            raise
    
    def load_food_database(self):
        """Load processed food database"""
        try:
            self.food_database = pd.read_csv(config.PROCESSED_DATA_PATH)
            print(f"✓ Food database loaded: {len(self.food_database)} items")
        except FileNotFoundError:
            print("✗ ERROR: Processed data not found. Please run preprocessing first.")
            raise
    
    def create_features_from_input(self, calories, protein, carbs, fat, fiber, sugar):
        """
        Create feature vector matching EXACTLY what was used during training
        This must match the feature engineering in data_preprocessing.py
        """
        # Basic features
        features_dict = {
            'Calories': calories,
            'Protein': protein,
            'Carbohydrates': carbs,
            'Fat': fat,
            'Fiber': fiber,
            'Sugar': sugar,
        }
        
        # Engineered features (MUST match training exactly)
        features_dict['Calorie_Density'] = calories / 100
        features_dict['Protein_Ratio'] = (protein * 4) / (calories + 0.01)
        features_dict['Carb_Ratio'] = (carbs * 4) / (calories + 0.01)
        features_dict['Fat_Ratio'] = (fat * 9) / (calories + 0.01)
        
        # Health Score (composite metric - match preprocessing exactly)
        health_score = 0.0
        health_score += fiber * 2.0  # Fiber is good
        health_score += protein * 1.5  # Protein is good
        health_score -= sugar * 0.8  # Sugar is bad
        health_score -= fat * 0.5  # Excessive fat is bad
        health_score -= (calories / 100) * 0.3  # High calories is bad
        features_dict['Health_Score'] = health_score
        
        features_dict['Protein_Carb_Ratio'] = protein / (carbs + 0.01)
        features_dict['Sugar_Fiber_Ratio'] = sugar / (fiber + 0.01)
        
        # Create feature vector in EXACT order used during training
        feature_vector = [features_dict[name] for name in self.feature_names]
        
        return feature_vector
    
    def predict_food_class(self, food_features):
        """
        Predict diet class for given food features
        Returns: class (0=Healthy, 1=Moderate, 2=Unhealthy)
        """
        # Verify feature count
        if len(food_features) != len(self.feature_names):
            raise ValueError(
                f"Feature mismatch: Got {len(food_features)} features but model expects {len(self.feature_names)}. "
                f"Expected: {self.feature_names}"
            )
        
        # Scale features
        features_scaled = self.scaler.transform([food_features])
        
        # Predict
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        return prediction, probabilities
    
    def analyze_food(self, calories, protein, carbs, fat, fiber=0, sugar=0):
        """
        Analyze a food item and provide detailed nutritional assessment
        """
        # Create feature vector using the same engineering as training
        features = self.create_features_from_input(
            calories, protein, carbs, fat, fiber, sugar
        )
        
        # Predict
        diet_class, probabilities = self.predict_food_class(features)
        
        # Create analysis report
        report = {
            'input': {
                'calories': calories,
                'protein': protein,
                'carbohydrates': carbs,
                'fat': fat,
                'fiber': fiber,
                'sugar': sugar
            },
            'classification': {
                'class': diet_class,
                'class_name': config.DIET_CLASSES[diet_class],
                'confidence': {
                    'Healthy': probabilities[0],
                    'Moderate Risk': probabilities[1],
                    'Unhealthy': probabilities[2]
                }
            },
            'nutritional_assessment': self._assess_nutrition(calories, protein, carbs, fat, fiber, sugar),
            'recommendations': self._generate_recommendations(diet_class, calories, protein, carbs, fat, fiber, sugar)
        }
        
        return report
    
    def _assess_nutrition(self, calories, protein, carbs, fat, fiber, sugar):
        """Assess individual nutritional components"""
        assessment = {}
        
        # Calorie assessment
        if calories < config.CALORIE_LOW:
            assessment['calories'] = "Low calorie - Good for weight management"
        elif calories < config.CALORIE_MODERATE:
            assessment['calories'] = "Moderate calories - Balanced energy"
        elif calories < config.CALORIE_HIGH:
            assessment['calories'] = "High calorie - Consider portion control"
        else:
            assessment['calories'] = "Very high calorie - Limit consumption"
        
        # Protein assessment
        if protein < config.PROTEIN_LOW:
            assessment['protein'] = "Low protein - Consider adding protein sources"
        elif protein < config.PROTEIN_MODERATE:
            assessment['protein'] = "Moderate protein - Adequate for most needs"
        elif protein < config.PROTEIN_HIGH:
            assessment['protein'] = "High protein - Great for muscle building"
        else:
            assessment['protein'] = "Very high protein - Excellent protein source"
        
        # Fat assessment
        if fat < config.FAT_LOW:
            assessment['fat'] = "Low fat - Heart healthy option"
        elif fat < config.FAT_MODERATE:
            assessment['fat'] = "Moderate fat - Balanced fat content"
        elif fat < config.FAT_HIGH:
            assessment['fat'] = "High fat - Monitor intake"
        else:
            assessment['fat'] = "Very high fat - Limit consumption"
        
        # Sugar assessment
        if sugar < config.SUGAR_LOW:
            assessment['sugar'] = "Low sugar - Excellent choice"
        elif sugar < config.SUGAR_MODERATE:
            assessment['sugar'] = "Moderate sugar - Acceptable levels"
        elif sugar < config.SUGAR_HIGH:
            assessment['sugar'] = "High sugar - Reduce intake"
        else:
            assessment['sugar'] = "Very high sugar - Avoid or minimize"
        
        # Fiber assessment
        if fiber < config.FIBER_LOW:
            assessment['fiber'] = "Low fiber - Add more fiber sources"
        elif fiber < config.FIBER_MODERATE:
            assessment['fiber'] = "Moderate fiber - Good digestive health"
        elif fiber < config.FIBER_HIGH:
            assessment['fiber'] = "High fiber - Excellent for digestion"
        else:
            assessment['fiber'] = "Very high fiber - Outstanding fiber content"
        
        return assessment
    
    def _generate_recommendations(self, diet_class, calories, protein, carbs, fat, fiber, sugar):
        """Generate personalized recommendations based on classification"""
        recommendations = []
        
        if diet_class == 2:  # Unhealthy
            recommendations.append("⚠️ This food is classified as UNHEALTHY. Consider healthier alternatives.")
            recommendations.append("Limit consumption and practice portion control.")
            
            if calories > config.CALORIE_HIGH:
                recommendations.append(f"High calorie content ({calories} kcal). Try lower-calorie alternatives.")
            if sugar > config.SUGAR_HIGH:
                recommendations.append(f"Very high sugar ({sugar}g). Look for low-sugar options.")
            if fat > config.FAT_HIGH:
                recommendations.append(f"High fat content ({fat}g). Choose lean alternatives.")
            if fiber < config.FIBER_LOW:
                recommendations.append("Low fiber. Add vegetables or whole grains to your meal.")
        
        elif diet_class == 1:  # Moderate Risk
            recommendations.append("⚠️ This food has MODERATE nutritional value. Consume in moderation.")
            recommendations.append("Balance with healthier options throughout the day.")
            
            if sugar > config.SUGAR_MODERATE:
                recommendations.append("Moderate sugar content. Monitor daily sugar intake.")
            if protein < config.PROTEIN_MODERATE:
                recommendations.append("Consider pairing with protein-rich foods.")
        
        else:  # Healthy
            recommendations.append("✓ This is a HEALTHY food choice! Great selection.")
            recommendations.append("Incorporate regularly into your balanced diet.")
            
            if protein > config.PROTEIN_HIGH:
                recommendations.append("Excellent protein source for muscle maintenance.")
            if fiber > config.FIBER_MODERATE:
                recommendations.append("Good fiber content supports digestive health.")
        
        return recommendations
    
    def find_similar_foods(self, calories, protein, carbs, fat, n=5, healthier_only=True):
        """
        Find similar foods from database
        If healthier_only=True, only return foods with better classification
        """
        # Calculate current food's health score
        current_health_score = (
            (protein * 1.5) + 
            - (fat * 0.5) - 
            (calories / 100 * 0.3)
        )
        
        # Calculate similarity score for each food in database
        similarities = []
        
        for idx, row in self.food_database.iterrows():
            # Calculate Euclidean distance
            distance = np.sqrt(
                (calories - row.get('Calories', 0))**2 +
                (protein - row.get('Protein', 0))**2 +
                (carbs - row.get('Carbohydrates', 0))**2 +
                (fat - row.get('Fat', 0))**2
            )
            
            food_health_score = row.get('Health_Score', 0)
            
            # Only include if healthier (higher health score)
            if healthier_only and food_health_score <= current_health_score:
                continue
            
            similarities.append({
                'index': idx,
                'distance': distance,
                'health_score': food_health_score
            })
        
        # Sort by distance (most similar first)
        similarities.sort(key=lambda x: x['distance'])
        
        # Get top N similar foods
        similar_foods = []
        for sim in similarities[:n]:
            food_row = self.food_database.iloc[sim['index']]
            similar_foods.append({
                'name': food_row.get('Food', 'Unknown'),
                'calories': food_row.get('Calories', 0),
                'protein': food_row.get('Protein', 0),
                'carbs': food_row.get('Carbohydrates', 0),
                'fat': food_row.get('Fat', 0),
                'fiber': food_row.get('Fiber', 0),
                'sugar': food_row.get('Sugar', 0),
                'health_score': food_row.get('Health_Score', 0),
                'diet_class': food_row.get('Diet_Class', 0)
            })
        
        return similar_foods


# Example usage
if __name__ == "__main__":
    # Initialize recommendation engine
    engine = NutritionRecommendationEngine()
    
    # Example food analysis
    print("\n" + "="*60)
    print("EXAMPLE FOOD ANALYSIS")
    print("="*60)
    
    # Analyze a sample food (e.g., pizza)
    report = engine.analyze_food(
        calories=300,
        protein=12,
        carbs=35,
        fat=11,
        fiber=2,
        sugar=4
    )
    
    print(f"\nClassification: {report['classification']['class_name']}")
    print(f"\nConfidence Scores:")
    for class_name, prob in report['classification']['confidence'].items():
        print(f"  {class_name}: {prob:.2%}")
    
    print(f"\nNutritional Assessment:")
    for nutrient, assessment in report['nutritional_assessment'].items():
        print(f"  {nutrient.title()}: {assessment}")
    
    print(f"\nRecommendations:")
    for rec in report['recommendations']:
        print(f"  • {rec}")
    
    # Find healthier alternatives
    print(f"\n{'='*60}")
    print("HEALTHIER ALTERNATIVES")
    print(f"{'='*60}")
    
    alternatives = engine.find_similar_foods(
        calories=300,
        protein=12,
        carbs=35,
        fat=11,
        n=5,
        healthier_only=True
    )
    
    if alternatives:
        for i, food in enumerate(alternatives, 1):
            print(f"\n{i}. {food['name']}")
            print(f"   Calories: {food['calories']} | Protein: {food['protein']}g | Carbs: {food['carbs']}g")
            print(f"   Fat: {food['fat']}g | Fiber: {food['fiber']}g | Class: {config.DIET_CLASSES[food['diet_class']]}")
    else:
        print("No healthier alternatives found in database.")