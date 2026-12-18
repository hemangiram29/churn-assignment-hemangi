"""Tasks 2, 3, and 4: Model training, imbalance handling, evaluation, and feature importance."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier

from src.preprocessing import build_preprocessor, load_and_clean_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


def _evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute precision, recall, F1, ROC-AUC, accuracy, and confusion matrix on the test set."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    return {
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }


def _extract_top_features(model: Pipeline, top_n: int = 5) -> list[dict]:
    """Extract the top N most influential transformed features from the trained model."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(classifier, "feature_importances_"):
        scores = np.asarray(classifier.feature_importances_, dtype=float)
        metric_kind = "importance"
    elif hasattr(classifier, "coef_"):
        raw_coef = np.asarray(classifier.coef_[0], dtype=float)
        scores = np.abs(raw_coef)
        metric_kind = "abs_coefficient"
    else:
        return []

    top_indices = np.argsort(scores)[::-1][:top_n]
    results = []
    for idx in top_indices:
        clean_name = feature_names[idx].replace("num__", "").replace("cat__", "")
        entry = {
            "feature": clean_name,
            "score": round(float(scores[idx]), 4),
            "metric": metric_kind,
        }
        if hasattr(classifier, "coef_"):
            entry["direction"] = "increases_churn" if classifier.coef_[0][idx] > 0 else "decreases_churn"
        results.append(entry)
    return results


def train_and_evaluate(
    data_path: str | Path = DEFAULT_DATA_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
) -> dict:
    """Split data cleanly, train baseline & stronger models, evaluate, and save best model."""
    X, y = load_and_clean_dataset(data_path)

    # Stratified split BEFORE any preprocessing fit to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(1, pos_count)

    candidates = {
        "Logistic Regression (balanced)": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM (weighted)": LGBMClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            verbose=-1,
        ),
    }

    trained_pipelines: dict[str, Pipeline] = {}
    results: dict[str, dict] = {}

    print("\n=== Model Evaluation on Held-Out Test Set (20%, n={}) ===".format(len(y_test)))
    for name, clf in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        metrics = _evaluate_model(pipe, X_test, y_test)
        trained_pipelines[name] = pipe
        results[name] = metrics

        cm = metrics["confusion_matrix"]
        print(f"\n[{name}]")
        print(
            f"  Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f} | Accuracy: {metrics['accuracy']:.4f}"
        )
        print(f"  Confusion Matrix -> TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}")

    # Choose best model by ROC-AUC (tie-breaker: Recall for retention use case)
    best_name = max(
        results,
        key=lambda m: (results[m]["roc_auc"], results[m]["recall"]),
    )
    best_pipeline = trained_pipelines[best_name]
    top_features = _extract_top_features(best_pipeline, top_n=5)

    # Also inspect Logistic Regression top directional features for clear interpretability
    baseline_top_features = _extract_top_features(
        trained_pipelines["Logistic Regression (balanced)"],
        top_n=5,
    )

    print(f"\nSelected Best Model: {best_name} (ROC-AUC={results[best_name]['roc_auc']:.4f})")
    print("\nTop 5 Churn-Driving Features (Best Model):")
    for rank, feat in enumerate(top_features, start=1):
        print(f"  {rank}. {feat['feature']} ({feat['metric']}={feat['score']:.4f})")

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    payload = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "scale_pos_weight": round(float(scale_pos_weight), 4),
        "best_model": best_name,
        "models": results,
        "top_5_features": top_features,
        "baseline_top_5_features": baseline_top_features,
    }
    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nSaved best model to: {model_path}")
    print(f"Saved metrics report to: {metrics_path}")
    return payload


if __name__ == "__main__":
    train_and_evaluate()
