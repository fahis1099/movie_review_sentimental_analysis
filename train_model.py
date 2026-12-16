import html
import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "IMDB Dataset.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zA-Z']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def evaluate(model, X_test, y_test, name):
    predictions = model.predict(X_test)
    scores = model.decision_function(X_test) if hasattr(model, "decision_function") else model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, pos_label="positive")),
        "recall": float(recall_score(y_test, predictions, pos_label="positive")),
        "f1": float(f1_score(y_test, predictions, pos_label="positive")),
        "roc_auc": float(roc_auc_score((y_test == "positive").astype(int), scores)),
    }

    matrix = confusion_matrix(y_test, predictions, labels=["negative", "positive"])
    metrics["confusion_matrix"] = matrix.astype(int).tolist()
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["negative", "positive"],
        yticklabels=["negative", "positive"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png")
    plt.close()

    binary_labels = (y_test == "positive").astype(int)
    false_positive, true_positive, _ = roc_curve(binary_labels, scores)
    curve_points = np.linspace(0.0, 1.0, 101)
    metrics["roc_curve"] = [
        {"fpr": float(fpr), "tpr": float(tpr)}
        for fpr, tpr in zip(curve_points, np.interp(curve_points, false_positive, true_positive))
    ]
    plt.figure(figsize=(6, 5))
    plt.plot(false_positive, true_positive, label=f"AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{name} ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / f"{name.lower().replace(' ', '_')}_roc_curve.png")
    plt.close()

    metrics["classification_report"] = classification_report(
        y_test,
        predictions,
        target_names=["negative", "positive"],
    )
    return metrics


def main():
    data = pd.read_csv(DATA_PATH)
    data = data.dropna(subset=["review", "sentiment"])
    data["review"] = data["review"].map(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        data["review"],
        data["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=data["sentiment"],
    )

    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    logistic = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=42),
        {"C": [0.5, 1.0, 2.0]},
        cv=3,
        scoring=make_scorer(f1_score, pos_label="positive"),
        n_jobs=-1,
    )
    logistic.fit(X_train_tfidf, y_train)
    logistic_metrics = evaluate(logistic.best_estimator_, X_test_tfidf, y_test, "Logistic Regression")

    linear_svm = GridSearchCV(
        LinearSVC(random_state=42),
        {"C": [0.25, 0.5, 1.0]},
        cv=3,
        scoring=make_scorer(f1_score, pos_label="positive"),
        n_jobs=-1,
    )
    linear_svm.fit(X_train_tfidf, y_train)
    linear_metrics = evaluate(linear_svm.best_estimator_, X_test_tfidf, y_test, "Linear SVM")

    rbf_sample_count = min(10000, X_train_tfidf.shape[0])
    rbf_svm = SVC(kernel="rbf", C=2.0, gamma="scale")
    rbf_svm.fit(X_train_tfidf[:rbf_sample_count], y_train.iloc[:rbf_sample_count])
    rbf_metrics = evaluate(rbf_svm, X_test_tfidf, y_test, "RBF SVM")

    results = {
        "dataset_size": int(len(data)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_counts": {
            str(label): int(count)
            for label, count in data["sentiment"].value_counts().items()
        },
        "feature_count": int(len(vectorizer.get_feature_names_out())),
        "split_ratio": 0.2,
        "logistic_regression": {
            "best_params": logistic.best_params_,
            **logistic_metrics,
        },
        "linear_svm": {
            "best_params": linear_svm.best_params_,
            **linear_metrics,
        },
        "rbf_svm": {
            "training_sample_size": rbf_sample_count,
            "params": {"C": 2.0, "gamma": "scale"},
            **rbf_metrics,
        },
    }

    with (REPORT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(linear_svm.best_estimator_, MODEL_DIR / "sentiment_model.joblib")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
