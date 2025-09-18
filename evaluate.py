"""
Telco Customer Churn Prediction - Model Evaluation Script
=========================================================

Model evaluation script for the Workflow-CI public repository.
Provides comprehensive model performance analysis.

Author: SHAH FIRIZKI AZMI
Repository: https://github.com/2200018178-FIRIZKI/telco-churn-workflow-ci
Date: September 18, 2025
"""

import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate Telco Churn Prediction Model')
    parser.add_argument('--model-path', type=str, default='models/model.pkl',
                       help='Path to trained model file')
    parser.add_argument('--data-path', type=str, 
                       default='data/preprocessed/telco_churn_preprocessing.csv',
                       help='Path to preprocessed test data')
    parser.add_argument('--scaler-path', type=str, default='models/scaler.pkl',
                       help='Path to fitted scaler')
    parser.add_argument('--output-dir', type=str, default='evaluation',
                       help='Output directory for evaluation results')
    parser.add_argument('--test-size', type=float, default=0.2,
                       help='Test set size (must match training)')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random state (must match training)')
    
    return parser.parse_args()


def load_artifacts(model_path, scaler_path):
    """Load trained model and preprocessing artifacts."""
    print(f"📦 Loading model from: {model_path}")
    print(f"📦 Loading scaler from: {scaler_path}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    print("✅ Artifacts loaded successfully")
    return model, scaler


def load_test_data(data_path, test_size, random_state):
    """Load and prepare test data."""
    print(f"📊 Loading test data from: {data_path}")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    df = pd.read_csv(data_path)
    print(f"✅ Data loaded: {df.shape}")
    
    # Split data (must match training split)
    from sklearn.model_selection import train_test_split
    
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"✅ Test set prepared: {X_test.shape}")
    return X_test, y_test


def make_predictions(model, scaler, X_test):
    """Make predictions on test data."""
    print("🔮 Making predictions...")
    
    # Scale test data
    X_test_scaled = scaler.transform(X_test)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    print(f"✅ Predictions completed for {len(y_pred)} samples")
    return y_pred, y_pred_proba


def calculate_metrics(y_test, y_pred, y_pred_proba):
    """Calculate comprehensive evaluation metrics."""
    print("📊 Calculating evaluation metrics...")
    
    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred)),
        'recall': float(recall_score(y_test, y_pred)),
        'f1_score': float(f1_score(y_test, y_pred)),
        'roc_auc': float(roc_auc_score(y_test, y_pred_proba))
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    metrics['confusion_matrix'] = {
        'true_negatives': int(cm[0, 0]),
        'false_positives': int(cm[0, 1]),
        'false_negatives': int(cm[1, 0]),
        'true_positives': int(cm[1, 1])
    }
    
    # Classification report
    metrics['classification_report'] = classification_report(y_test, y_pred, output_dict=True)
    
    print("✅ Metrics calculation completed")
    return metrics


def create_visualizations(y_test, y_pred, y_pred_proba, metrics, output_dir):
    """Create evaluation visualizations."""
    print("📈 Creating evaluation visualizations...")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('Model Evaluation Dashboard - SHAH FIRIZKI AZMI', 
                 fontsize=16, fontweight='bold')
    
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[0, 0], cmap='Blues',
                cbar_kws={'label': 'Count'})
    axes[0, 0].set_title('Confusion Matrix')
    axes[0, 0].set_xlabel('Predicted Label')
    axes[0, 0].set_ylabel('True Label')
    
    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, 
                   label=f'ROC Curve (AUC = {metrics["roc_auc"]:.3f})')
    axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curve')
    axes[0, 1].legend(loc="lower right")
    
    # 3. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    axes[0, 2].plot(recall, precision, color='blue', lw=2,
                   label=f'PR Curve (F1 = {metrics["f1_score"]:.3f})')
    axes[0, 2].set_xlabel('Recall')
    axes[0, 2].set_ylabel('Precision')
    axes[0, 2].set_title('Precision-Recall Curve')
    axes[0, 2].legend(loc="upper right")
    
    # 4. Performance Metrics Bar Chart
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    metric_values = [
        metrics['accuracy'], metrics['precision'], metrics['recall'],
        metrics['f1_score'], metrics['roc_auc']
    ]
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    bars = axes[1, 0].bar(metric_names, metric_values, color=colors, alpha=0.8)
    axes[1, 0].set_title('Performance Metrics')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, height + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 5. Prediction Distribution
    axes[1, 1].hist(y_pred_proba[y_test == 0], bins=30, alpha=0.7, 
                   label='Not Churn', color='blue', density=True)
    axes[1, 1].hist(y_pred_proba[y_test == 1], bins=30, alpha=0.7, 
                   label='Churn', color='red', density=True)
    axes[1, 1].set_xlabel('Prediction Probability')
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].set_title('Prediction Probability Distribution')
    axes[1, 1].legend()
    
    # 6. Summary Text
    axes[1, 2].axis('off')
    summary_text = f"""
Model Evaluation Summary
======================

🎯 Overall Performance:
• Accuracy:  {metrics['accuracy']:.4f}
• Precision: {metrics['precision']:.4f}
• Recall:    {metrics['recall']:.4f}
• F1-Score:  {metrics['f1_score']:.4f}
• ROC-AUC:   {metrics['roc_auc']:.4f}

📊 Confusion Matrix:
• True Negatives:  {metrics['confusion_matrix']['true_negatives']}
• False Positives: {metrics['confusion_matrix']['false_positives']}
• False Negatives: {metrics['confusion_matrix']['false_negatives']}
• True Positives:  {metrics['confusion_matrix']['true_positives']}

📅 Evaluation Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}
👨‍💻 Author: SHAH FIRIZKI AZMI
🏗️ Repository: telco-churn-workflow-ci
"""
    
    axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes,
                   fontsize=10, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
    
    # Save visualization
    plt.tight_layout()
    viz_path = os.path.join(output_dir, 'evaluation_dashboard.png')
    plt.savefig(viz_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Evaluation dashboard saved: {viz_path}")
    return viz_path


def save_evaluation_results(metrics, output_dir):
    """Save evaluation results to files."""
    print(f"💾 Saving evaluation results to: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save metrics as JSON
    metrics_path = os.path.join(output_dir, 'evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save summary report
    report_path = os.path.join(output_dir, 'evaluation_report.txt')
    with open(report_path, 'w') as f:
        f.write("Telco Customer Churn Model - Evaluation Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Evaluation Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Author: SHAH FIRIZKI AZMI\n")
        f.write(f"Repository: telco-churn-workflow-ci\n\n")
        
        f.write("Performance Metrics:\n")
        f.write("-" * 20 + "\n")
        f.write(f"Accuracy:  {metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {metrics['precision']:.4f}\n")
        f.write(f"Recall:    {metrics['recall']:.4f}\n")
        f.write(f"F1-Score:  {metrics['f1_score']:.4f}\n")
        f.write(f"ROC-AUC:   {metrics['roc_auc']:.4f}\n\n")
        
        f.write("Confusion Matrix:\n")
        f.write("-" * 17 + "\n")
        cm = metrics['confusion_matrix']
        f.write(f"True Negatives:  {cm['true_negatives']}\n")
        f.write(f"False Positives: {cm['false_positives']}\n")
        f.write(f"False Negatives: {cm['false_negatives']}\n")
        f.write(f"True Positives:  {cm['true_positives']}\n\n")
        
        f.write("Classification Report:\n")
        f.write("-" * 22 + "\n")
        cr = metrics['classification_report']
        for class_name, class_metrics in cr.items():
            if isinstance(class_metrics, dict):
                f.write(f"\nClass {class_name}:\n")
                f.write(f"  Precision: {class_metrics.get('precision', 'N/A'):.4f}\n")
                f.write(f"  Recall:    {class_metrics.get('recall', 'N/A'):.4f}\n")
                f.write(f"  F1-Score:  {class_metrics.get('f1-score', 'N/A'):.4f}\n")
    
    print(f"✅ Evaluation metrics saved: {metrics_path}")
    print(f"✅ Evaluation report saved: {report_path}")
    
    return metrics_path, report_path


def main():
    """Main evaluation pipeline."""
    print("=" * 70)
    print("📊 TELCO CHURN PREDICTION - MODEL EVALUATION")
    print("=" * 70)
    
    # Parse arguments
    args = parse_arguments()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load artifacts
    model, scaler = load_artifacts(args.model_path, args.scaler_path)
    
    # Load test data
    X_test, y_test = load_test_data(args.data_path, args.test_size, args.random_state)
    
    # Make predictions
    y_pred, y_pred_proba = make_predictions(model, scaler, X_test)
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
    
    # Create visualizations
    viz_path = create_visualizations(y_test, y_pred, y_pred_proba, metrics, args.output_dir)
    
    # Save results
    metrics_path, report_path = save_evaluation_results(metrics, args.output_dir)
    
    # Display results
    print("=" * 70)
    print("🏆 EVALUATION RESULTS")
    print("=" * 70)
    print(f"📊 Model Performance:")
    print(f"   • Accuracy:  {metrics['accuracy']:.4f}")
    print(f"   • Precision: {metrics['precision']:.4f}")
    print(f"   • Recall:    {metrics['recall']:.4f}")
    print(f"   • F1-Score:  {metrics['f1_score']:.4f}")
    print(f"   • ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"\n📁 Output Files:")
    print(f"   ✅ Metrics: {metrics_path}")
    print(f"   ✅ Report: {report_path}")
    print(f"   ✅ Dashboard: {viz_path}")
    print("=" * 70)
    print("✅ EVALUATION COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()