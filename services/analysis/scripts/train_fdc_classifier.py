#!/usr/bin/env python3
"""
Train FDC Fault Classifier

Trains a Random Forest classifier to identify fault types from process features.
Fault types: normal, temperature_excursion, pressure_deviation, gas_flow_anomaly,
            temperature_instability, multiple_faults
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_synthetic_training_data(n_samples=5000):
    """
    Generate synthetic training data for fault classification.
    In production, this would be replaced with historical fault data.

    Args:
        n_samples: Number of samples to generate

    Returns:
        DataFrame with features and labels
    """
    np.random.seed(42)

    data = []

    # Define fault scenarios
    fault_scenarios = {
        "normal": {
            "temperature_deviation": (0, 5),
            "pressure_deviation": (0, 10),
            "flow_deviation": (0, 3),
            "temperature_std": (0, 2),
            "pressure_std": (0, 5),
            "flow_rate_std": (0, 2),
            "weight": 0.4,  # 40% normal operation
        },
        "temperature_excursion": {
            "temperature_deviation": (15, 40),
            "pressure_deviation": (0, 10),
            "flow_deviation": (0, 3),
            "temperature_std": (1, 5),
            "pressure_std": (0, 5),
            "flow_rate_std": (0, 2),
            "weight": 0.15,
        },
        "pressure_deviation": {
            "temperature_deviation": (0, 5),
            "pressure_deviation": (25, 80),
            "flow_deviation": (0, 5),
            "temperature_std": (0, 3),
            "pressure_std": (5, 20),
            "flow_rate_std": (0, 3),
            "weight": 0.15,
        },
        "gas_flow_anomaly": {
            "temperature_deviation": (0, 8),
            "pressure_deviation": (0, 15),
            "flow_deviation": (8, 25),
            "temperature_std": (0, 3),
            "pressure_std": (0, 8),
            "flow_rate_std": (3, 15),
            "weight": 0.15,
        },
        "temperature_instability": {
            "temperature_deviation": (0, 10),
            "pressure_deviation": (0, 15),
            "flow_deviation": (0, 5),
            "temperature_std": (7, 20),
            "pressure_std": (0, 5),
            "flow_rate_std": (0, 3),
            "weight": 0.10,
        },
        "multiple_faults": {
            "temperature_deviation": (12, 35),
            "pressure_deviation": (22, 70),
            "flow_deviation": (6, 20),
            "temperature_std": (3, 15),
            "pressure_std": (5, 18),
            "flow_rate_std": (2, 12),
            "weight": 0.05,
        },
    }

    # Generate samples for each fault type
    for fault_type, params in fault_scenarios.items():
        n_fault_samples = int(n_samples * params["weight"])

        for _ in range(n_fault_samples):
            sample = {
                "fault_type": fault_type,
            }

            for feature in [
                "temperature_deviation",
                "pressure_deviation",
                "flow_deviation",
                "temperature_std",
                "pressure_std",
                "flow_rate_std",
            ]:
                low, high = params[feature]
                sample[feature] = np.random.uniform(low, high)

            data.append(sample)

    df = pd.DataFrame(data)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    logger.info(f"Generated {len(df)} synthetic samples")
    logger.info(f"Class distribution:\n{df['fault_type'].value_counts()}")

    return df


def train_classifier(df):
    """
    Train Random Forest fault classifier.

    Args:
        df: Training data DataFrame

    Returns:
        Trained classifier
    """
    # Prepare features and labels
    feature_columns = [
        "temperature_deviation",
        "pressure_deviation",
        "flow_deviation",
        "temperature_std",
        "pressure_std",
        "flow_rate_std",
    ]

    X = df[feature_columns].values
    y = df["fault_type"].values

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    logger.info(f"Training set: {X_train.shape[0]} samples")
    logger.info(f"Test set: {X_test.shape[0]} samples")

    # Train Random Forest classifier
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )

    logger.info("Training Random Forest classifier...")
    clf.fit(X_train, y_train)

    # Evaluate
    train_score = clf.score(X_train, y_train)
    test_score = clf.score(X_test, y_test)

    logger.info(f"Training accuracy: {train_score:.3f}")
    logger.info(f"Test accuracy: {test_score:.3f}")

    # Cross-validation
    cv_scores = cross_val_score(clf, X_train, y_train, cv=5)
    logger.info(f"Cross-validation scores: {cv_scores}")
    logger.info(f"Mean CV score: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    # Classification report
    y_pred = clf.predict(X_test)
    logger.info("\nClassification Report:")
    logger.info("\n" + classification_report(y_test, y_pred))

    # Confusion matrix
    logger.info("\nConfusion Matrix:")
    logger.info("\n" + str(confusion_matrix(y_test, y_pred)))

    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': clf.feature_importances_
    }).sort_values('importance', ascending=False)

    logger.info("\nFeature Importance:")
    logger.info("\n" + str(feature_importance))

    return clf


def main():
    """Train and save FDC fault classifier."""
    # Generate training data
    df = generate_synthetic_training_data(n_samples=5000)

    # Train classifier
    clf = train_classifier(df)

    # Save model
    model_dir = Path("/app/models")
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "fdc_fault_classifier.pkl"
    joblib.dump(clf, model_path)

    logger.info(f"\nModel saved to: {model_path}")
    logger.info("FDC fault classifier training complete!")


if __name__ == "__main__":
    main()
