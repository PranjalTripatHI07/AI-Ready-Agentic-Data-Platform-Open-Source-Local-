#!/usr/bin/env python3
"""
Machine Learning Pipeline
Trains a logistic regression model to predict if a user will make a purchase.
Uses features from the feature engineering pipeline.
"""

import os
import json
import pickle
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')

# Configuration
import os as os_module
BASE_PATH = os_module.path.dirname(os_module.path.dirname(os_module.path.abspath(__file__)))
FEATURES_PATH = os_module.path.join(BASE_PATH, "data/features/user_features")
MODEL_PATH = os_module.path.join(BASE_PATH, "data/models")
MODEL_FILE = os_module.path.join(MODEL_PATH, "purchase_predictor.pkl")
SCALER_FILE = os_module.path.join(MODEL_PATH, "scaler.pkl")
METRICS_FILE = os_module.path.join(MODEL_PATH, "metrics.json")

# Feature columns for training (excluding target and metadata)
FEATURE_COLUMNS = [
    "purchases_last_24h",
    "total_purchases",
    "total_revenue",
    "avg_order_value",
    "max_purchase_value",
    "min_purchase_value",
    "total_events",
    "view_count",
    "cart_count",
    "unique_products",
    "activity_span_hours",
    "events_per_hour",
    "view_to_cart_ratio",
    "cart_to_purchase_ratio",
    "overall_conversion"
]

TARGET_COLUMN = "is_purchaser"


def load_features():
    """
    Load feature data from Delta Lake using pandas.
    Falls back to parquet if delta-rs not available.
    """
    print(f"Loading features from: {FEATURES_PATH}")
    
    try:
        # Try to read as parquet (Delta Lake stores as parquet internally)
        import glob
        parquet_files = glob.glob(f"{FEATURES_PATH}/*.parquet")
        
        if parquet_files:
            df = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
        else:
            # Try with delta-rs if available
            try:
                from deltalake import DeltaTable
                dt = DeltaTable(FEATURES_PATH)
                df = dt.to_pandas()
            except ImportError:
                raise FileNotFoundError(f"No parquet files found in {FEATURES_PATH}")
        
        print(f"✓ Loaded {len(df)} records")
        return df
    except Exception as e:
        print(f"✗ Failed to load features: {e}")
        raise


def prepare_data(df):
    """
    Prepare data for training - split features and target.
    """
    print("\nPreparing data for training...")
    
    # Select only feature columns that exist
    available_features = [col for col in FEATURE_COLUMNS if col in df.columns]
    
    if len(available_features) < len(FEATURE_COLUMNS):
        missing = set(FEATURE_COLUMNS) - set(available_features)
        print(f"  Warning: Missing features: {missing}")
    
    print(f"  Using {len(available_features)} features")
    
    # Extract features and target
    X = df[available_features].copy()
    y = df[TARGET_COLUMN].copy()
    
    # Handle missing values and infinity
    import numpy as np
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    # Print class distribution
    print(f"\nClass distribution:")
    print(f"  Non-purchasers (0): {(y == 0).sum()} ({(y == 0).mean()*100:.1f}%)")
    print(f"  Purchasers (1): {(y == 1).sum()} ({(y == 1).mean()*100:.1f}%)")
    
    return X, y, available_features


def train_model(X, y):
    """
    Train logistic regression model with train/test split.
    """
    print("\nTraining model...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(y.unique()) > 1 else None
    )
    
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train logistic regression
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight='balanced',  # Handle class imbalance
        solver='lbfgs'
    )
    
    model.fit(X_train_scaled, y_train)
    print("✓ Model trained")
    
    return model, scaler, X_train_scaled, X_test_scaled, y_train, y_test


def evaluate_model(model, X_test, y_test, feature_names):
    """
    Evaluate model performance and return metrics.
    """
    print("\nEvaluating model...")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if len(model.classes_) > 1 else model.predict_proba(X_test)[:, 0]
    
    # Calculate metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_pred_proba)) if len(np.unique(y_test)) > 1 else 0.0,
        "training_date": datetime.now().isoformat(),
        "n_samples": int(len(y_test)),
        "n_features": int(len(feature_names))
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    
    # Feature importance (coefficients)
    feature_importance = dict(zip(feature_names, model.coef_[0].tolist()))
    metrics["feature_importance"] = feature_importance
    
    # Print results
    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE METRICS")
    print("=" * 60)
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1_score']:.4f}")
    print(f"  ROC AUC:   {metrics['roc_auc']:.4f}")
    print("=" * 60)
    
    print("\nConfusion Matrix:")
    print(f"  TN: {cm[0][0]:>6}  FP: {cm[0][1]:>6}")
    print(f"  FN: {cm[1][0]:>6}  TP: {cm[1][1]:>6}")
    
    print("\nTop 5 Important Features:")
    sorted_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
    for feature, importance in sorted_features[:5]:
        print(f"  {feature}: {importance:.4f}")
    
    return metrics


def save_artifacts(model, scaler, metrics, feature_names):
    """
    Save model, scaler, and metrics to disk.
    """
    print(f"\nSaving artifacts to: {MODEL_PATH}")
    
    # Create directory if not exists
    os.makedirs(MODEL_PATH, exist_ok=True)
    
    # Save model
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    print(f"  ✓ Model saved: {MODEL_FILE}")
    
    # Save scaler
    with open(SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"  ✓ Scaler saved: {SCALER_FILE}")
    
    # Save metrics
    metrics["feature_names"] = feature_names
    with open(METRICS_FILE, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✓ Metrics saved: {METRICS_FILE}")


def main():
    """
    Main function to run the ML training pipeline.
    """
    print("=" * 60)
    print("Machine Learning Training Pipeline")
    print("=" * 60)
    print(f"Features Path: {FEATURES_PATH}")
    print(f"Model Path: {MODEL_PATH}")
    print("=" * 60)
    
    # Load features
    df = load_features()
    
    # Prepare data
    X, y, feature_names = prepare_data(df)
    
    # Check if we have enough data
    if len(X) < 10:
        print(f"\n⚠ Warning: Only {len(X)} samples. Need more data for reliable training.")
        print("Generating synthetic training anyway for demonstration...")
    
    # Train model
    model, scaler, X_train, X_test, y_train, y_test = train_model(X, y)
    
    # Evaluate model
    metrics = evaluate_model(model, X_test, y_test, feature_names)
    
    # Save artifacts
    save_artifacts(model, scaler, metrics, feature_names)
    
    print("\n" + "=" * 60)
    print("ML Training Pipeline Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
