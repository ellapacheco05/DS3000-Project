"""Evaluation helpers for the evasive action models."""
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate


def evaluate_evasive_model(model, X_test, y_test):
    """Print and return binary-classification metrics for evasive action."""
    predictions = model.predict(X_test)
    results = {
        "accuracy": accuracy_score(y_test, predictions),
        "majority_baseline_accuracy": y_test.value_counts(normalize=True).max(),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }
    if hasattr(model, "predict_proba") and y_test.nunique() == 2:
        results["roc_auc"] = roc_auc_score(
            y_test, model.predict_proba(X_test)[:, 1]
        )

    true_negatives, false_positives, false_negatives, true_positives = (
        confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    )
    results.update(
        {
            "true_negatives": true_negatives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "true_positives": true_positives,
        }
    )
    for name, value in results.items():
        print(f"{name}: {value:.3f}" if isinstance(value, float) else f"{name}: {value}")
    return results


def check_model_generalization(model, X, y, k=5):
    """Compare train and validation metrics across stratified folds."""
    folds = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    scoring = ["precision", "recall", "f1", "roc_auc"]
    scores = cross_validate(
        model,
        X,
        y,
        cv=folds,
        scoring=scoring,
        return_train_score=True,
    )

    summary = {}
    for metric in scoring:
        train_scores = scores[f"train_{metric}"]
        test_scores = scores[f"test_{metric}"]
        summary[metric] = {
            "train_mean": train_scores.mean(),
            "test_mean": test_scores.mean(),
            "test_std": test_scores.std(),
        }
        print(
            f"{metric}: train {train_scores.mean():.3f} | "
            f"test {test_scores.mean():.3f} (+/- {test_scores.std():.3f})"
        )
    return pd.DataFrame(summary).T
