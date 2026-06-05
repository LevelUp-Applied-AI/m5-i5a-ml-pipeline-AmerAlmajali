"""
Module 5 Week A — Integration: ML Evaluation Pipeline

Build a structured evaluation pipeline that compares 5 model
configurations using cross-validation with ColumnTransformer + Pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    make_scorer,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


NUMERIC_FEATURES = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "senior_citizen",
    "has_partner",
    "has_dependents",
]

CATEGORICAL_FEATURES = ["gender", "contract_type", "internet_service", "payment_method"]


def load_and_prepare(filepath="data/telecom_churn.csv"):
    """Load data and separate features from target.

    Returns:
        Tuple of (X, y) where X is a DataFrame of features
        and y is a Series of the target (churned).
    """
    df = pd.read_csv(filepath)
    x = df.drop(columns=["customer_id", "churned"])
    y = df["churned"]
    return (x, y)
    # TODO: Load CSV, drop customer_id, separate features and target
    pass


def build_preprocessor():
    """Build a ColumnTransformer for numeric and categorical features.

    Returns:
        ColumnTransformer that scales numeric features and
        one-hot encodes categorical features.
    """
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(drop="first", handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor
    # TODO: Create a ColumnTransformer with StandardScaler for numeric
    #       and OneHotEncoder for categorical columns
    pass


def define_models():
    """Define the 5 model configurations to compare.

    Two dummy baselines are included to teach two different lessons:
    most_frequent demonstrates the accuracy inflation problem on imbalanced
    data; stratified shows what random guessing in proportion to class
    frequencies looks like, so F1 carries meaningful signal when comparing.

    Returns:
        Dictionary mapping model name to (preprocessor, model) Pipeline.
    """
    preprocessor = build_preprocessor()

    models = {
        "LogReg_default": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "model",
                    LogisticRegression(
                        C=1.0, random_state=42, max_iter=1000, class_weight="balanced"
                    ),
                ),
            ]
        ),
        "LogReg_L1": Pipeline(
            [
                ("preprocessor", build_preprocessor()),  # fresh copy per pipeline
                (
                    "model",
                    LogisticRegression(
                        C=0.1,
                        l1_ratio=1.0,  # l1_ratio=1.0 is equivalent to pure L1
                        solver="saga",
                        random_state=42,
                        max_iter=1000,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "RidgeClassifier": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("model", RidgeClassifier(alpha=1.0, class_weight="balanced")),
            ]
        ),
        "Dummy_most_frequent": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Dummy_stratified": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("model", DummyClassifier(strategy="stratified", random_state=42)),
            ]
        ),
    }
    return models
    # TODO: Create 5 Pipelines, each using the preprocessor + a model:
    #   1. "LogReg_default" — LogisticRegression with default C
    #   2. "LogReg_L1" — LogisticRegression with C=0.1, penalty='l1', solver='saga'
    #   3. "RidgeClassifier" — RidgeClassifier
    #   4. "Dummy_most_frequent" — DummyClassifier(strategy='most_frequent')
    #   5. "Dummy_stratified" — DummyClassifier(strategy='stratified', random_state=42)
    pass


def evaluate_models(models, X_train, y_train, cv=5, random_state=42):
    """Run cross-validation on all models and return results.

    Args:
        models: Dictionary of {name: Pipeline}.
        X_train : Feature DataFrame.
        y_train: Target Series.
        cv: Number of folds.
        random_state: Random seed.

    Returns:
        DataFrame with columns: model, accuracy_mean, accuracy_std,
        precision_mean, recall_mean, f1_mean.
    """

    rows = []
    scoring = {
        "accuracy": make_scorer(accuracy_score),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    for name, pipeline in models.items():
        print(f" evaluating model: {name}")
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=skf,
            scoring=scoring,
            error_score="raise",
        )

        rows.append(
            {
                "model": name,
                "accuracy_mean": scores["test_accuracy"].mean(),
                "accuracy_std": scores["test_accuracy"].std(),
                "precision_mean": scores["test_precision"].mean(),
                "recall_mean": scores["test_recall"].mean(),
                "f1_mean": scores["test_f1"].mean(),
            }
        )

    results_df = pd.DataFrame(rows)
    float_cols = [
        "accuracy_mean",
        "accuracy_std",
        "precision_mean",
        "recall_mean",
        "f1_mean",
    ]
    results_df[float_cols] = results_df[float_cols].round(4)
    return results_df

    # TODO: Loop over models, run cross_validate with scoring metrics,
    #       collect results into a DataFrame
    pass


def final_evaluation(pipeline, X_train, X_test, y_train, y_test):
    """Train a pipeline on full training data and evaluate on the held-out test set.

    Use this on the best model from Task 4 as a final sanity check — the
    test-set metrics should be close to the CV estimates if the model
    generalizes. If they diverge substantially, the CV estimates were
    optimistic and you should investigate.

    Args:
        pipeline: An unfitted sklearn Pipeline (one entry from define_models).
        X_train, X_test: Feature DataFrames (train and held-out test).
        y_train, y_test: Target Series (train and held-out test).

    Returns:
        Dictionary with keys: 'accuracy', 'precision', 'recall', 'f1'.
    """
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
    }
    # TODO: Fit the pipeline on (X_train, y_train), predict on X_test,
    #       compute and return the 4 metrics as a dictionary


def recommend_model(results_df):
    """Print a recommendation based on the results.

    Args:
        results_df: DataFrame from evaluate_models.
    """
    print("\n=== Model Comparison Table (CV results) ===")
    print(results_df.to_string(index=False))
    print("\n=== Recommendation ===")
    print("Write your recommendation in the PR description.")


if __name__ == "__main__":
    data = load_and_prepare()
    if data is not None:
        X, y = data
        print(f"Data: {X.shape[0]} rows, {X.shape[1]} features")
        print(f"Churn rate: {y.mean():.2%}")

        # Create 80/20 train/test split. The test set is held out for the
        # final evaluation in Task 5 — do not use it during cross-validation.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

        models = define_models()
        if models:
            # Task 4: cross-validation on training data only
            results = evaluate_models(models, X_train, y_train)
            if results is not None:
                recommend_model(results)

                real_models = results[~results["model"].str.startswith("Dummy")]
                best_model_name = real_models.loc[
                    real_models["f1_mean"].idxmax(), "model"
                ]
                best_cv_f1 = real_models["f1_mean"].max()
                best_cv_std = real_models.loc[
                    real_models["f1_mean"].idxmax(), "accuracy_std"
                ]

                print(
                    f"\n=== Best real model: {best_model_name} (CV F1 = {best_cv_f1}) ==="
                )
                print("Running final evaluation on held-out test set...")

                # Use a fresh (unfitted) pipeline from the models dict
                test_metrics = final_evaluation(
                    models[best_model_name], X_train, X_test, y_train, y_test
                )

                print("\n=== Final Test-Set Metrics ===")
            for metric, value in test_metrics.items():
                cv_col = (
                    f"{metric}_mean" if f"{metric}_mean" in results.columns else None
                )
                cv_val = real_models.loc[
                    real_models["model"] == best_model_name, f"{metric}_mean"
                ].values
                cv_str = f"  (CV mean: {cv_val[0]})" if len(cv_val) else ""
                print(f"  {metric:<12}: {value}{cv_str}")

            # Divergence check
            cv_f1 = real_models.loc[
                real_models["model"] == best_model_name, "f1_mean"
            ].values[0]
            cv_f1_std = real_models.loc[
                real_models["model"] == best_model_name, "accuracy_std"  # proxy
            ].values[0]
            delta = abs(test_metrics["f1"] - cv_f1)
            if delta > 0.05:
                print(
                    f"\n  ⚠  Test F1 deviates from CV F1 by {delta:.4f} — investigate."
                )
            else:
                print(
                    f"\n  ✓  Test F1 ({test_metrics['f1']}) is close to CV F1 ({cv_f1}) — model generalizes well."
                )

"""
=== Model Comparison Table (CV results) ===
              model  accuracy_mean  accuracy_std  precision_mean  recall_mean  f1_mean
     LogReg_default         0.6117        0.0287          0.2318       0.6000   0.3336
          LogReg_L1         0.6058        0.0251          0.2340       0.6256   0.3401
    RidgeClassifier         0.6108        0.0329          0.2360       0.6205   0.3411
Dummy_most_frequent         0.8375        0.0000          0.0000       0.0000   0.0000
   Dummy_stratified         0.7450        0.0180          0.1829       0.1641   0.1730
"""

# Task 5: final evaluation on the held-out test set.
# TODO: Select the best model from the results DataFrame
#       (e.g., highest f1_mean among non-dummy rows), look it
#       up in the models dict, call final_evaluation with the
#       split, and print the final test-set metrics. Compare
#       them to the CV estimates.
