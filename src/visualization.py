# src/visualization.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


class NutritionVisualizer:
    """
    Visualization tools for nutrition analysis
    """
    
    def __init__(self, data=None):
        self.data = data
        if data is None:
            self.load_data()
    
    def load_data(self):
        """Load processed dataset"""
        try:
            self.data = pd.read_csv(config.PROCESSED_DATA_PATH)
            print(f"✓ Data loaded: {len(self.data)} records")
        except FileNotFoundError:
            print("✗ ERROR: Processed data not found")
            raise
    
    def plot_class_distribution(self, save_path=None):
        """Plot distribution of diet classes"""
        plt.figure(figsize=(10, 6))
        
        class_counts = self.data['Diet_Class'].value_counts().sort_index()
        class_names = [config.DIET_CLASSES[i] for i in class_counts.index]
        
        colors = ['#2ecc71', '#f39c12', '#e74c3c']
        
        plt.bar(class_names, class_counts.values, color=colors, alpha=0.8, edgecolor='black')
        plt.xlabel('Diet Classification', fontsize=12, fontweight='bold')
        plt.ylabel('Number of Foods', fontsize=12, fontweight='bold')
        plt.title('Distribution of Diet Classifications', fontsize=14, fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for i, (name, count) in enumerate(zip(class_names, class_counts.values)):
            plt.text(i, count + 50, str(count), ha='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved: {save_path}")
        
        plt.show()
    
    def plot_nutrient_distributions(self, save_path=None):
        """Plot distributions of key nutrients"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Nutrient Distributions', fontsize=16, fontweight='bold')
        
        nutrients = ['Calories', 'Protein', 'Carbohydrates', 'Fat', 'Fiber', 'Sugar']
        
        for idx, nutrient in enumerate(nutrients):
            row = idx // 3
            col = idx % 3
            
            if nutrient in self.data.columns:
                axes[row, col].hist(self.data[nutrient], bins=50, 
                                   color='steelblue', alpha=0.7, edgecolor='black')
                axes[row, col].set_xlabel(f'{nutrient} (g)', fontweight='bold')
                axes[row, col].set_ylabel('Frequency', fontweight='bold')
                axes[row, col].set_title(f'{nutrient} Distribution', fontweight='bold')
                axes[row, col].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved: {save_path}")
        
        plt.show()
    
    def plot_nutrient_by_class(self, nutrient='Calories', save_path=None):
        """Plot nutrient levels across diet classes"""
        plt.figure(figsize=(10, 6))
        
        class_names = [config.DIET_CLASSES[i] for i in sorted(self.data['Diet_Class'].unique())]
        colors = ['#2ecc71', '#f39c12', '#e74c3c']
        
        sns.violinplot(data=self.data, x='Diet_Class', y=nutrient, palette=colors)
        
        plt.xlabel('Diet Classification', fontsize=12, fontweight='bold')
        plt.ylabel(f'{nutrient} (g)', fontsize=12, fontweight='bold')
        plt.title(f'{nutrient} Distribution by Diet Class', fontsize=14, fontweight='bold')
        plt.xticks(range(len(class_names)), class_names)
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved: {save_path}")
        
        plt.show()
    
    def plot_correlation_heatmap(self, save_path=None):
        """Plot correlation heatmap of nutrients"""
        plt.figure(figsize=(12, 10))
        
        # Select numeric columns
        numeric_cols = ['Calories', 'Protein', 'Carbohydrates', 'Fat', 'Fiber', 'Sugar']
        available_cols = [col for col in numeric_cols if col in self.data.columns]
        
        # Calculate correlation matrix
        corr_matrix = self.data[available_cols].corr()
        
        # Create heatmap
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        
        plt.title('Nutrient Correlation Heatmap', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved: {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Healthy', 'Moderate', 'Unhealthy'],
                   yticklabels=['Healthy', 'Moderate', 'Unhealthy'],
                   cbar_kws={"shrink": 0.8})
        
        plt.xlabel('Predicted Class', fontsize=12, fontweight='bold')
        plt.ylabel('Actual Class', fontsize=12, fontweight='bold')
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved: {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self, model, feature_names, top_n=10, save_path=None):
        """Plot feature importance"""
        if not hasattr(model, 'feature_importances_'):
            print("Model does not have feature_importances_ attribute")
            return
        
        # Get feature importances
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        plt.figure(figsize=(10, 6))
        
        plt.barh(range(top_n), importances[indices], color='steelblue', alpha=0.8, edgecolor='black')
        plt.yticks(range(top_n), [feature_names[i] for i in indices])
        plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
        plt.ylabel('Features', fontsize=12, fontweight='bold')
        plt.title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved: {save_path}")
        
        plt.show()
    
    def plot_interactive_scatter(self, x_col='Calories', y_col='Protein'):
        """Create interactive scatter plot using Plotly"""
        class_names = self.data['Diet_Class'].map(config.DIET_CLASSES)
        
        fig = px.scatter(
            self.data,
            x=x_col,
            y=y_col,
            color=class_names,
            color_discrete_map={
                'Healthy': '#2ecc71',
                'Moderate Risk': '#f39c12',
                'Unhealthy': '#e74c3c'
            },
            title=f'{x_col} vs {y_col} by Diet Classification',
            labels={x_col: f'{x_col} (g)', y_col: f'{y_col} (g)'},
            hover_data=['Fiber', 'Sugar', 'Fat']
        )
        
        fig.update_layout(
            font=dict(size=12),
            title_font=dict(size=16, family='Arial Black'),
            height=600
        )
        
        fig.show()
    
    def plot_nutrient_radar(self, food_data, food_name="Food Item"):
        """Create radar chart for a single food item"""
        categories = ['Protein', 'Carbs', 'Fat', 'Fiber', 'Calories/10']
        
        values = [
            food_data.get('protein', 0),
            food_data.get('carbs', 0),
            food_data.get('fat', 0),
            food_data.get('fiber', 0),
            food_data.get('calories', 0) / 10
        ]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name=food_name,
            line_color='steelblue'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, max(values) * 1.2])
            ),
            title=f'Nutritional Profile: {food_name}',
            font=dict(size=12),
            height=500
        )
        
        fig.show()
    
    def create_dashboard_summary(self):
        """Create comprehensive dashboard summary"""
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Class Distribution
        ax1 = fig.add_subplot(gs[0, :2])
        class_counts = self.data['Diet_Class'].value_counts().sort_index()
        class_names = [config.DIET_CLASSES[i] for i in class_counts.index]
        colors = ['#2ecc71', '#f39c12', '#e74c3c']
        ax1.bar(class_names, class_counts.values, color=colors, alpha=0.8, edgecolor='black')
        ax1.set_title('Diet Class Distribution', fontweight='bold')
        ax1.set_ylabel('Count')
        ax1.grid(axis='y', alpha=0.3)
        
        # 2. Average Nutrients by Class
        ax2 = fig.add_subplot(gs[0, 2])
        avg_calories = self.data.groupby('Diet_Class')['Calories'].mean()
        ax2.bar(range(len(avg_calories)), avg_calories.values, color=colors, alpha=0.8)
        ax2.set_xticks(range(len(class_names)))
        ax2.set_xticklabels(class_names, rotation=45, ha='right')
        ax2.set_title('Avg Calories by Class', fontweight='bold')
        ax2.set_ylabel('Calories')
        ax2.grid(axis='y', alpha=0.3)
        
        # 3. Protein Distribution
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.hist(self.data['Protein'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax3.set_title('Protein Distribution', fontweight='bold')
        ax3.set_xlabel('Protein (g)')
        ax3.set_ylabel('Frequency')
        ax3.grid(alpha=0.3)
        
        # 4. Fat Distribution
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.hist(self.data['Fat'], bins=50, color='coral', alpha=0.7, edgecolor='black')
        ax4.set_title('Fat Distribution', fontweight='bold')
        ax4.set_xlabel('Fat (g)')
        ax4.set_ylabel('Frequency')
        ax4.grid(alpha=0.3)
        
        # 5. Carbs Distribution
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.hist(self.data['Carbohydrates'], bins=50, color='gold', alpha=0.7, edgecolor='black')
        ax5.set_title('Carbohydrates Distribution', fontweight='bold')
        ax5.set_xlabel('Carbs (g)')
        ax5.set_ylabel('Frequency')
        ax5.grid(alpha=0.3)
        
        # 6. Health Score Distribution
        ax6 = fig.add_subplot(gs[2, :])
        for cls in sorted(self.data['Diet_Class'].unique()):
            subset = self.data[self.data['Diet_Class'] == cls]
            ax6.hist(subset['Health_Score'], bins=50, alpha=0.6, 
                    label=config.DIET_CLASSES[cls], color=colors[cls])
        ax6.set_title('Health Score Distribution by Class', fontweight='bold')
        ax6.set_xlabel('Health Score')
        ax6.set_ylabel('Frequency')
        ax6.legend()
        ax6.grid(alpha=0.3)
        
        fig.suptitle('Nutrition Analysis Dashboard', fontsize=18, fontweight='bold', y=0.995)
        plt.savefig('nutrition_dashboard.png', dpi=300, bbox_inches='tight')
        print("✓ Dashboard saved: nutrition_dashboard.png")
        plt.show()


# Example usage
if __name__ == "__main__":
    print("\n" + "="*60)
    print("NUTRITION VISUALIZATION DEMO")
    print("="*60)
    
    # Initialize visualizer
    viz = NutritionVisualizer()
    
    # Create various visualizations
    print("\n1. Creating class distribution plot...")
    viz.plot_class_distribution()
    
    print("\n2. Creating nutrient distributions...")
    viz.plot_nutrient_distributions()
    
    print("\n3. Creating correlation heatmap...")
    viz.plot_correlation_heatmap()
    
    print("\n4. Creating comprehensive dashboard...")
    viz.create_dashboard_summary()
    
    print("\n✓ Visualization complete!")