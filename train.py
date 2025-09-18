"""
Telco Customer Churn Prediction - Training Script
=================================================

MLflow training script for the Workflow-CI public repository.
Supports automated training pipeline with CI/CD integration.

Author: SHAH FIRIZKI AZMI
Repository: https://github.com/2200018178-FIRIZKI/telco-churn-workflow-ci
Date: September 18, 2025
"""

import argparse
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import mlflow
import mlflow.sklearn
import joblib
import os
from datetime import datetime


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Telco Churn Prediction Model')
    parser.add_argument('--data-path', type=str, default='data/preprocessed/telco_churn_preprocessing.csv',
                       help='Path to preprocessed data file')
    parser.add_argument('--model-type', type=str, default='RandomForest',
                       choices=['RandomForest', 'XGBoost', 'LightGBM'],
                       help='Model type to train')
    parser.add_argument('--n-estimators', type=int, default=100,
                       help='Number of estimators for ensemble models')
    parser.add_argument('--max-depth', type=int, default=10,
                       help='Maximum depth of trees')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random state for reproducibility')
    parser.add_argument('--test-size', type=float, default=0.2,
                       help='Test set size (0.0 to 1.0)')
    parser.add_argument('--output-dir', type=str, default='models',
                       help='Output directory for model artifacts')
    
    return parser.parse_args()


def load_and_validate_data(data_path):
    """Load and validate preprocessed data."""
    print(f"📊 Loading data from: {data_path}")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    df = pd.read_csv(data_path)
    print(f"✅ Data loaded successfully: {df.shape}")
    
    # Validate data quality
    if 'Churn' not in df.columns:
        raise ValueError("Target column 'Churn' not found in data")
    
    if 'customerID' in df.columns:
        print("⚠️  Warning: customerID column found in preprocessed data")
    
    # Check for missing values
    missing_values = df.isnull().sum().sum()
    if missing_values > 0:
        print(f"⚠️  Warning: {missing_values} missing values found")
    
    print(f"✅ Data validation completed")
    return df


def prepare_features_target(df):
    """Prepare features and target variables."""
    print("🔧 Preparing features and target...")
    
    # Separate features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    print(f"✅ Features: {X.shape[1]} columns")
    print(f"✅ Target distribution: {y.value_counts().to_dict()}")
    
    return X, y


def create_model(model_type, n_estimators, max_depth, random_state):
    """Create model based on specified type."""
    print(f"🤖 Creating {model_type} model...")
    
    if model_type == 'RandomForest':
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
    elif model_type == 'XGBoost':
        try:
            import xgboost as xgb
            model = xgb.XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                eval_metric='logloss'
            )
        except ImportError:
            print("⚠️  XGBoost not available, falling back to RandomForest")
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=-1
            )
    elif model_type == 'LightGBM':
        try:
            import lightgbm as lgb
            model = lgb.LGBMClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                verbose=-1
            )
        except ImportError:
            print("⚠️  LightGBM not available, falling back to RandomForest")
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=-1
            )
    
    return model


def train_and_evaluate(model, X_train, X_test, y_train, y_test):
    """Train model and calculate evaluation metrics."""
    print("🚀 Training model...")
    
    # Train model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    print("📊 Model Performance:")
    for metric_name, score in metrics.items():
        print(f"   • {metric_name.capitalize()}: {score:.4f}")
    
    return model, metrics, y_pred, y_pred_proba


def save_model_artifacts(model, scaler, metrics, output_dir):
    """Save model artifacts to disk."""
    print(f"💾 Saving model artifacts to: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(output_dir, 'model.pkl')
    joblib.dump(model, model_path)
    
    # Save scaler
    scaler_path = os.path.join(output_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    
    # Save metrics
    metrics_path = os.path.join(output_dir, 'metrics.json')
    import json
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"✅ Model saved: {model_path}")
    print(f"✅ Scaler saved: {scaler_path}")
    print(f"✅ Metrics saved: {metrics_path}")
    
    return model_path, scaler_path, metrics_path


def main():
    """Main training pipeline."""
    print("=" * 70)
    print("🏗️  TELCO CHURN PREDICTION - TRAINING PIPELINE")
    print("=" * 70)
    
    # Parse arguments
    args = parse_arguments()
    
    # Start MLflow run
    mlflow.set_experiment("telco-churn-workflow-ci")
    
    with mlflow.start_run():
        # Log parameters
        mlflow.log_param("model_type", args.model_type)
        mlflow.log_param("n_estimators", args.n_estimators)
        mlflow.log_param("max_depth", args.max_depth)
        mlflow.log_param("random_state", args.random_state)
        mlflow.log_param("test_size", args.test_size)
        mlflow.log_param("data_path", args.data_path)
        
        # Load and validate data
        df = load_and_validate_data(args.data_path)
        
        # Prepare features and target
        X, y = prepare_features_target(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Create and train model
        model = create_model(args.model_type, args.n_estimators, args.max_depth, args.random_state)
        model, metrics, y_pred, y_pred_proba = train_and_evaluate(
            model, X_train_scaled, X_test_scaled, y_train, y_test
        )
        
        # Log metrics to MLflow
        for metric_name, score in metrics.items():
            mlflow.log_metric(metric_name, score)
        
        # Save artifacts
        model_path, scaler_path, metrics_path = save_model_artifacts(
            model, scaler, metrics, args.output_dir
        )
        
        # Log artifacts to MLflow
        mlflow.sklearn.log_model(model, "model")
        mlflow.log_artifact(scaler_path, "preprocessing")
        mlflow.log_artifact(metrics_path, "evaluation")
        
        # Add custom tags
        mlflow.set_tag("author", "SHAH FIRIZKI AZMI")
        mlflow.set_tag("repository", "telco-churn-workflow-ci")
        mlflow.set_tag("version", "1.0.0")
        mlflow.set_tag("training_date", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        mlflow.set_tag("data_quality", "verified")
        
        print("=" * 70)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print(f"🔗 MLflow Run ID: {mlflow.active_run().info.run_id}")
        print("=" * 70)


if __name__ == "__main__":
    main()