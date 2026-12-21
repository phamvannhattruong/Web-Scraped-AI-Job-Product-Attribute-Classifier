from __future__ import annotations

import argparse
import json
import logging
import tempfile
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from mlflow import MlflowClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.features.pipeline import build_feature_transformer
from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


def build_estimator(model_name: str, random_state: int, params: dict[str, Any] | None = None) -> Any:
    """Instantiate a classifier by family name."""
    p = dict(params or {})
    if model_name == "logistic_regression":
        return LogisticRegression(
            C=float(p.get("C", 2.0)),
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
    if model_name == "linear_svc":
        base_svc = LinearSVC(
            C=float(p.get("C", 1.0)),
            class_weight="balanced",
            random_state=random_state,
            max_iter=3000,
        )
        return CalibratedClassifierCV(estimator=base_svc, cv=3, method="sigmoid")
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=int(p.get("max_iter", 200)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            max_leaf_nodes=int(p.get("max_leaf_nodes", 31)),
            min_samples_leaf=int(p.get("min_samples_leaf", 15)),
            class_weight="balanced",
            random_state=random_state,
        )
    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=int(p.get("n_estimators", 200)),
            learning_rate=float(p.get("learning_rate", 0.08)),
            max_depth=int(p.get("max_depth", 6)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported model family: {model_name}")


def build_full_pipeline(
    model_name: str,
    random_state: int,
    params: dict[str, Any] | None = None,
) -> Pipeline:
    """Create a scikit-learn Pipeline combining feature transformer and classifier."""
    p = dict(params or {})
    default_svd = 128 if model_name in {"hist_gradient_boosting", "xgboost"} else None
    svd_components = p.get("svd_components", default_svd)
    features = build_feature_transformer(
        max_features_title=int(p.get("max_features_title", 3000)),
        max_features_desc=int(p.get("max_features_desc", 10000)),
        min_df=int(p.get("min_df", 2)),
        svd_components=int(svd_components) if svd_components is not None else None,
        random_state=random_state,
    )
    clf = build_estimator(model_name=model_name, random_state=random_state, params=p)
    return Pipeline(steps=[("features", features), ("classifier", clf)])


def _fit_pipeline(pipeline: Pipeline, model_name: str, X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    """Fit pipeline, applying balanced sample weights for XGBoost."""
    if model_name == "xgboost":
        sample_weights = compute_sample_weight(class_weight="balanced", y=y)
        pipeline.fit(X, y, classifier__sample_weight=sample_weights)
    else:
        pipeline.fit(X, y)
    return pipeline


def cross_validate_pipeline(
    model_name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    cv_folds: int,
    random_state: int,
    params: dict[str, Any] | None = None,
) -> float:
    """Run Stratified K-Fold CV and return mean macro F1 score."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scores: list[float] = []
    for train_idx, val_idx in skf.split(X, y):
        pipe = build_full_pipeline(model_name, random_state=random_state, params=params)
        _fit_pipeline(pipe, model_name, X.iloc[train_idx], y[train_idx])
        preds = pipe.predict(X.iloc[val_idx])
        scores.append(float(f1_score(y[val_idx], preds, average="macro")))
    return float(np.mean(scores))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute scalar evaluation metrics and per-class classification report."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return metrics, report


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Render and save a confusion matrix PNG."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=30, colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def tune_hyperparameters(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_folds: int,
    n_trials: int,
    random_state: int,
) -> tuple[dict[str, Any], float]:
    """Run Optuna hyperparameter optimization for the selected model family."""

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "max_features_title": trial.suggest_int("max_features_title", 1500, 5000, step=500),
            "max_features_desc": trial.suggest_int("max_features_desc", 4000, 15000, step=1000),
            "min_df": trial.suggest_int("min_df", 1, 4),
        }
        if model_name == "logistic_regression":
            params["C"] = trial.suggest_float("C", 0.1, 15.0, log=True)
        elif model_name == "linear_svc":
            params["C"] = trial.suggest_float("C", 0.05, 10.0, log=True)
        elif model_name == "hist_gradient_boosting":
            params["max_iter"] = trial.suggest_int("max_iter", 100, 350, step=50)
            params["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.15, log=True)
            params["max_leaf_nodes"] = trial.suggest_int("max_leaf_nodes", 15, 63)
            params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 5, 30)
        elif model_name == "xgboost":
            params["n_estimators"] = trial.suggest_int("n_estimators", 100, 300, step=50)
            params["learning_rate"] = trial.suggest_float("learning_rate", 0.03, 0.2, log=True)
            params["max_depth"] = trial.suggest_int("max_depth", 3, 8)
            params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
            params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.5, 1.0)

        return cross_validate_pipeline(
            model_name=model_name,
            X=X_train,
            y=y_train,
            cv_folds=cv_folds,
            random_state=random_state,
            params=params,
        )

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params), float(study.best_value)


def _evaluate_and_log_run(
    run_name: str,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: list[str],
    cv_f1_macro: float,
    random_state: int,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train on full train split, evaluate on test split, and log everything to MLflow."""
    pipe = build_full_pipeline(model_name=model_name, random_state=random_state, params=params)
    _fit_pipeline(pipe, model_name, X_train, y_train)
    y_pred = pipe.predict(X_test)
    test_metrics, report = compute_metrics(y_test, y_pred, class_names)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("model_family", model_name)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))
        for k, v in (params or {}).items():
            mlflow.log_param(k, v)

        mlflow.log_metric("cv_f1_macro", cv_f1_macro)
        for k, v in test_metrics.items():
            mlflow.log_metric(f"test_{k}", v)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            report_path = tmp_path / "classification_report.json"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(report_path), artifact_path="evaluation")

            cm_path = tmp_path / "confusion_matrix.png"
            save_confusion_matrix_plot(
                y_test,
                y_pred,
                class_names,
                cm_path,
                title=f"{run_name} (Test Macro-F1 = {test_metrics['f1_macro']:.3f})",
            )
            mlflow.log_artifact(str(cm_path), artifact_path="evaluation")

        mlflow.sklearn.log_model(pipe, artifact_path="model", input_example=X_train.head(2))

        logger.info(
            "[%s] CV Macro-F1=%.4f | Test Macro-F1=%.4f | Test Weighted-F1=%.4f | Acc=%.4f",
            run_name,
            cv_f1_macro,
            test_metrics["f1_macro"],
            test_metrics["f1_weighted"],
            test_metrics["accuracy"],
        )

        return {
            "run_id": run.info.run_id,
            "run_name": run_name,
            "model_name": model_name,
            "pipeline": pipe,
            "params": params or {},
            "cv_f1_macro": cv_f1_macro,
            "test_metrics": test_metrics,
        }


def run_training(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Execute multi-model training, Optuna tuning, MLflow logging, and Champion registration."""
    config = load_config(config_path)
    random_state = int(config["project"].get("random_state", 42))
    prep_cfg = config["preprocessing"]
    train_cfg = config["training"]

    processed_dir = Path(prep_cfg.get("processed_dir", "data/processed"))
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    target_col = prep_cfg.get("target_column", "role_category")

    feature_cols = ["title", "description_text"]
    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df[target_col])
    y_test = label_encoder.transform(test_df[target_col])
    class_names = list(label_encoder.classes_)

    mlflow.set_tracking_uri(train_cfg.get("mlflow_tracking_uri", "sqlite:///mlflow.db"))
    mlflow.set_experiment(train_cfg.get("experiment_name", "job-role-classification"))

    cv_folds = int(train_cfg.get("cv_folds", 5))
    baseline_families = ["logistic_regression", "linear_svc", "hist_gradient_boosting", "xgboost"]
    results: list[dict[str, Any]] = []

    logger.info("Starting baseline comparison across %s (%d-fold CV)...", baseline_families, cv_folds)
    for family in baseline_families:
        cv_score = cross_validate_pipeline(
            model_name=family,
            X=X_train,
            y=y_train,
            cv_folds=cv_folds,
            random_state=random_state,
        )
        res = _evaluate_and_log_run(
            run_name=f"baseline_{family}",
            model_name=family,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            class_names=class_names,
            cv_f1_macro=cv_score,
            random_state=random_state,
        )
        results.append(res)

    # Tune top baseline model family with Optuna
    best_baseline = max(results, key=lambda r: r["cv_f1_macro"])
    optuna_trials = int(train_cfg.get("optuna_trials", 15))
    logger.info(
        "Tuning top baseline '%s' (CV Macro-F1=%.4f) with Optuna (%d trials)...",
        best_baseline["model_name"],
        best_baseline["cv_f1_macro"],
        optuna_trials,
    )
    best_params, tuned_cv = tune_hyperparameters(
        model_name=best_baseline["model_name"],
        X_train=X_train,
        y_train=y_train,
        cv_folds=cv_folds,
        n_trials=optuna_trials,
        random_state=random_state,
    )
    tuned_res = _evaluate_and_log_run(
        run_name=f"tuned_{best_baseline['model_name']}",
        model_name=best_baseline["model_name"],
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
        cv_f1_macro=tuned_cv,
        random_state=random_state,
        params=best_params,
    )
    results.append(tuned_res)

    # Select overall champion by Test Macro-F1
    champion = max(results, key=lambda r: r["test_metrics"]["f1_macro"])
    min_f1 = float(train_cfg.get("min_promotion_f1_macro", 0.65))
    promoted = champion["test_metrics"]["f1_macro"] >= min_f1

    registered_name = train_cfg.get("registered_model_name", "job-role-classifier")
    if promoted:
        model_uri = f"runs:/{champion['run_id']}/model"
        mv = mlflow.register_model(model_uri=model_uri, name=registered_name)
        client = MlflowClient()
        client.set_registered_model_alias(registered_name, "champion", mv.version)
        logger.info(
            "Promoted '%s' (Test Macro-F1=%.4f >= %.2f) as '%s' v%s (@champion).",
            champion["run_name"],
            champion["test_metrics"]["f1_macro"],
            min_f1,
            registered_name,
            mv.version,
        )
    else:
        logger.warning(
            "Best model '%s' (Test Macro-F1=%.4f) did not meet promotion threshold %.2f.",
            champion["run_name"],
            champion["test_metrics"]["f1_macro"],
            min_f1,
        )

    # Export champion bundle and DVC metrics summary
    models_dir = Path(train_cfg.get("models_dir", "models"))
    models_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "pipeline": champion["pipeline"],
        "classes": class_names,
        "model_name": champion["run_name"],
        "run_id": champion["run_id"],
        "metrics": champion["test_metrics"],
        "params": champion["params"],
    }
    joblib.dump(bundle, models_dir / "champion_pipeline.joblib")

    summary = {
        "champion_run": champion["run_name"],
        "champion_model_family": champion["model_name"],
        "promoted_to_registry": promoted,
        "cv_f1_macro": round(champion["cv_f1_macro"], 4),
        "test_metrics": {k: round(v, 4) for k, v in champion["test_metrics"].items()},
        "leaderboard": [
            {
                "run_name": r["run_name"],
                "cv_f1_macro": round(r["cv_f1_macro"], 4),
                "test_f1_macro": round(r["test_metrics"]["f1_macro"], 4),
                "test_f1_weighted": round(r["test_metrics"]["f1_weighted"], 4),
                "test_accuracy": round(r["test_metrics"]["accuracy"], 4),
            }
            for r in sorted(results, key=lambda x: x["test_metrics"]["f1_macro"], reverse=True)
        ],
    }
    (models_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved champion model to %s and metrics to %s", models_dir / "champion_pipeline.joblib", models_dir / "metrics.json")
    return summary


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Train and register job role classification models.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    args = parser.parse_args()
    run_training(args.config)


if __name__ == "__main__":
    main()

