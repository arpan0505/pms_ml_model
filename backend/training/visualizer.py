import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import pandas as pd
from sklearn.metrics import confusion_matrix

def save_confusion_matrix(y_true, y_pred, labels, output_path):
    """
    Generate and save a heatmap of the confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(12, 10))
    
    # Professional aesthetic: Blues colormap with integer counts
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=labels, 
        yticklabels=labels,
        cbar_kws={'label': 'Count'}
    )
    
    plt.title('Treatment Classification: Confusion Matrix', fontsize=16, pad=20)
    plt.ylabel('Actual Treatment', fontsize=12)
    plt.xlabel('Predicted Treatment', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [OK] Confusion matrix saved -> {output_path}")

def save_feature_importance(pipeline, output_path, top_n=15):
    """
    Generate and save a bar chart of feature importances.
    """
    try:
        model = pipeline.named_steps["model"]
        preprocessor = pipeline.named_steps["preprocess"]

        feature_names = preprocessor.get_feature_names_out()
        # Clean up sklear names
        feature_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]

        importances = model.feature_importances_
        
        # Sort and take top_n
        indices = np.argsort(importances)[::-1][:top_n]
        top_importances = importances[indices]
        top_names = [feature_names[i] for i in indices]

        plt.figure(figsize=(12, 8))
        
        # Professional aesthetic: Gradient-like purple-blue bars
        sns.barplot(x=top_importances, y=top_names, palette='viridis', hue=top_names, legend=False)
        
        plt.title(f'Top {top_n} Predictive Features', fontsize=16, pad=20)
        plt.xlabel('Importance Score (XGBoost)', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        plt.tight_layout()

        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"  [OK] Feature importance saved -> {output_path}")
    except Exception as e:
        print(f"  [Error] Could not generate importance plot: {e}")

def save_class_distribution(y, output_path):
    """
    Save a bar chart showing the distribution of treatment classes.
    """
    counts = pd.Series(y).value_counts().sort_values(ascending=False)
    plt.figure(figsize=(12, 6))
    
    sns.barplot(x=counts.values, y=counts.index, palette='magma', hue=counts.index, legend=False)
    
    plt.title('Treatment Class Distribution (Total Dataset)', fontsize=15, pad=15)
    plt.xlabel('Number of Road Sections', fontsize=12)
    plt.ylabel('Treatment Type', fontsize=12)
    plt.grid(axis='x', linestyle=':', alpha=0.6)
    plt.tight_layout()

    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [OK] Class distribution saved -> {output_path}")
