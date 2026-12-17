"""Train the fraud model and export the artifact consumed by the Rust API.

The model is a compact two-layer MLP (14 inputs, one tanh hidden layer, one
sigmoid output). It captures non-linear feature interactions such as
``new_device x is_cross_border x is_night`` and ``amount_to_avg`` spikes that a
linear model cannot express. The artifact is plain JSON: weights, biases,
scaler values, thresholds, metrics, and a parity fixture with exact Shapley
attributions used by both test suites.

Data sources: ``--dataset auto`` uses Kaggle IEEE-CIS data from ``--data-dir``
when ``train_transaction.csv`` exists, otherwise it falls back to the
synthetic generator. ``ieee-cis`` forces the real dataset and uses a
chronological 70/15/15 split; ``synthetic`` forces generated data and keeps
the stratified split.
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import generate_transactions, save_dataset
from .features import FEATURE_NAMES, featurize
from .ieee_cis import DEFAULT_DATA_DIR, TRANSACTION_FILE, load_ieee_cis
from .scoring import probability_from_features, shapley_contributions

SCHEMA_VERSION = 2
MODEL_VERSION = "2.0.0"
HIDDEN_UNITS = 16
ACTIVATION = "tanh"
DEFAULT_OUTPUT = Path("models/fraud_model.json")
DEFAULT_DATASET = Path("data/transactions.csv")
PARITY_CASE_COUNT = 16
DATASET_CHOICES = ("auto", "ieee-cis", "synthetic")
PARITY_CANDIDATE_LIMIT = 20_000


def _new_pipeline(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(HIDDEN_UNITS,),
                    activation=ACTIVATION,
                    solver="adam",
                    alpha=1e-4,
                    batch_size=512,
                    learning_rate_init=0.02,
                    max_iter=250,
                    tol=1e-6,
                    n_iter_no_change=20,
                    random_state=seed,
                ),
            ),
        ]
    )


def select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    min_precision: float,
    fallback: float,
) -> float:
    """Pick the lowest validation threshold that reaches a precision target."""

    precision, _, thresholds = precision_recall_curve(y_true, scores)
    for value, threshold in zip(precision[:-1], thresholds):
        if float(value) >= min_precision:
            return float(threshold)
    return float(fallback)


def _metrics_at(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = scores >= threshold
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(y_true, predicted, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_positive_rate = fp / (fp + tn) if fp + tn else 0.0

    return {
        "threshold": round(float(threshold), 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "false_positive_rate": round(false_positive_rate, 6),
        "flagged": int(predicted.sum()),
        "flagged_rate": round(float(predicted.mean()), 6),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _decision(probability: float, thresholds: dict[str, float]) -> str:
    if probability >= thresholds["decline"]:
        return "DECLINE"
    if probability >= thresholds["review"]:
        return "REVIEW"
    return "APPROVE"


def _parity_cases(
    artifact: dict[str, Any],
    transactions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pick a small, decision-balanced set of cases for cross-language parity."""

    thresholds = artifact["thresholds"]
    picked: list[dict[str, Any]] = []
    per_decision = {"APPROVE": 0, "REVIEW": 0, "DECLINE": 0}
    target_per_decision = 4

    def add_case(transaction: dict[str, Any]) -> None:
        features = featurize(transaction)
        probability = probability_from_features(artifact, features)
        picked.append(
            {
                "name": transaction["transaction_id"],
                "transaction": transaction,
                "probability": probability,
                "decision": _decision(probability, thresholds),
                "contributions": shapley_contributions(artifact, features),
            }
        )

    for transaction in transactions:
        features = featurize(transaction)
        probability = probability_from_features(artifact, features)
        decision = _decision(probability, thresholds)
        if per_decision[decision] >= target_per_decision:
            continue
        per_decision[decision] += 1
        add_case(transaction)
        if all(count >= target_per_decision for count in per_decision.values()):
            break

    # Real data can have very few rows in one decision band. Top up from the
    # candidates so the fixture always has at least 12 cases for the Rust test.
    if len(picked) < 7:
        used = {case["name"] for case in picked}
        for transaction in transactions:
            if len(picked) >= 7:
                break
            if transaction["transaction_id"] in used:
                continue
            used.add(transaction["transaction_id"])
            add_case(transaction)

    # Hand-built interaction cases: new_device x is_cross_border x is_night,
    # an amount_to_avg spike, and a safe baseline.
    base = {
        "amount": 25.0,
        "hour": 2,
        "channel": "online",
        "home_country": "US",
        "merchant_country": "GB",
        "account_age_days": 99,
        "tx_count_24h": 4,
        "avg_amount_30d": 50.0,
        "distance_from_home_km": 99.0,
        "new_device": True,
        "failed_attempts_24h": 2,
        "merchant_risk_score": 0.4,
        "new_merchant": True,
    }
    handcrafted = [
        ("interaction_all_three", base),
        ("interaction_no_new_device", {**base, "new_device": False}),
        ("interaction_daytime_local", {**base, "hour": 14, "merchant_country": "US"}),
        (
            "amount_spike",
            {
                **base,
                "amount": 420.0,
                "hour": 15,
                "channel": "card_present",
                "merchant_country": "US",
                "avg_amount_30d": 21.0,
                "new_device": True,
                "failed_attempts_24h": 0,
                "merchant_risk_score": 0.2,
                "new_merchant": False,
            },
        ),
        (
            "quiet_baseline",
            {
                **base,
                "amount": 14.8,
                "hour": 9,
                "channel": "card_present",
                "merchant_country": "US",
                "account_age_days": 940,
                "tx_count_24h": 1,
                "avg_amount_30d": 62.5,
                "distance_from_home_km": 2.4,
                "new_device": False,
                "failed_attempts_24h": 0,
                "merchant_risk_score": 0.08,
                "new_merchant": False,
            },
        ),
    ]
    for name, transaction in handcrafted:
        features = featurize(transaction)
        probability = probability_from_features(artifact, features)
        picked.append(
            {
                "name": name,
                "transaction": transaction,
                "probability": probability,
                "decision": _decision(probability, thresholds),
                "contributions": shapley_contributions(artifact, features),
            }
        )

    return picked


def _load_dataset(
    dataset: str,
    data_dir: str | Path,
    rows: int,
    fraud_rate: float,
    seed: int,
    max_rows: int | None,
) -> tuple[list[dict[str, Any]], str]:
    """Return ``(transactions, dataset_source)`` for the requested source."""

    if dataset not in DATASET_CHOICES:
        raise ValueError(f"dataset must be one of {', '.join(DATASET_CHOICES)}")
    directory = Path(data_dir)
    has_ieee = (directory / TRANSACTION_FILE).is_file()
    if dataset == "synthetic" or (dataset == "auto" and not has_ieee):
        return generate_transactions(rows=rows, fraud_rate=fraud_rate, seed=seed), "synthetic"
    return load_ieee_cis(directory, max_rows=max_rows), "ieee-cis"


def _chronological_split(
    features: np.ndarray,
    labels: np.ndarray,
    val_size: float,
    test_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split time-ordered rows into train / validation / test prefixes."""

    total = int(labels.size)
    train_end = int(total * (1.0 - val_size - test_size))
    val_end = int(total * (1.0 - test_size))
    if train_end < 1 or val_end <= train_end or val_end >= total:
        raise ValueError("dataset is too small for the requested chronological split")
    return (
        features[:train_end],
        features[train_end:val_end],
        features[val_end:],
        labels[:train_end],
        labels[train_end:val_end],
        labels[val_end:],
    )


def train(
    rows: int = 20_000,
    fraud_rate: float = 0.04,
    seed: int = 42,
    test_size: float = 0.15,
    val_size: float = 0.15,
    review_precision: float = 0.55,
    decline_precision: float = 0.97,
    output_path: str | Path | None = DEFAULT_OUTPUT,
    dataset_path: str | Path | None = DEFAULT_DATASET,
    dataset: str = "auto",
    data_dir: str | Path = DEFAULT_DATA_DIR,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Load data, fit the MLP, evaluate it and export the artifact."""

    if val_size <= 0.0 or test_size <= 0.0 or val_size + test_size >= 0.8:
        raise ValueError("val_size and test_size must be positive and leave at least 20% for training")
    if not 0.0 < review_precision <= decline_precision <= 1.0:
        raise ValueError("precision targets must satisfy 0 < review <= decline <= 1")

    transactions, dataset_source = _load_dataset(
        dataset, data_dir, rows, fraud_rate, seed, max_rows
    )
    if dataset_source == "synthetic" and dataset_path is not None:
        save_dataset(transactions, dataset_path)

    features = np.asarray([featurize(transaction) for transaction in transactions], dtype=np.float64)
    labels = np.asarray([int(transaction["is_fraud"]) for transaction in transactions], dtype=np.int64)

    if dataset_source == "ieee-cis":
        split_strategy = "chronological"
        x_train, x_val, x_test, y_train, y_val, y_test = _chronological_split(
            features, labels, val_size, test_size
        )
        x_train_val = np.concatenate([x_train, x_val])
        y_train_val = np.concatenate([y_train, y_val])
    else:
        split_strategy = "stratified"
        x_train_val, x_test, y_train_val, y_test = train_test_split(
            features, labels, test_size=test_size, random_state=seed, stratify=labels
        )
        validation_fraction = val_size / (1.0 - test_size)
        x_train, x_val, y_train, y_val = train_test_split(
            x_train_val,
            y_train_val,
            test_size=validation_fraction,
            random_state=seed,
            stratify=y_train_val,
        )

    # Tune thresholds on validation data only. The test set stays untouched.
    if 0 < int(y_val.sum()) < int(y_val.size):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            selection_pipeline = _new_pipeline(seed)
            selection_pipeline.fit(x_train, y_train)
        validation_scores = selection_pipeline.predict_proba(x_val)[:, 1]
        review_threshold = round(select_threshold(y_val, validation_scores, review_precision, fallback=0.5), 6)
        decline_threshold = round(select_threshold(y_val, validation_scores, decline_precision, fallback=0.9), 6)
    else:
        review_threshold, decline_threshold = 0.5, 0.9
    if decline_threshold <= review_threshold:
        review_threshold = round(max(0.0, min(review_threshold, 0.8)), 6)
        decline_threshold = round(min(1.0, review_threshold + 0.1), 6)

    # Refit with the validation rows included, then report test-set metrics.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pipeline = _new_pipeline(seed)
        pipeline.fit(x_train_val, y_train_val)
    test_scores = pipeline.predict_proba(x_test)[:, 1]

    review_metrics = _metrics_at(y_test, test_scores, review_threshold)
    decline_metrics = _metrics_at(y_test, test_scores, decline_threshold)
    test_has_both_classes = 0 < int(y_test.sum()) < int(y_test.size)
    roc_auc = round(float(roc_auc_score(y_test, test_scores)), 6) if test_has_both_classes else None
    pr_auc = round(float(average_precision_score(y_test, test_scores)), 6) if test_has_both_classes else None
    scaler: StandardScaler = pipeline.named_steps["scaler"]
    classifier: MLPClassifier = pipeline.named_steps["classifier"]

    hidden_weights = [[float(value) for value in row] for row in classifier.coefs_[0].T]
    output_weights = [float(value) for value in classifier.coefs_[1][:, 0]]

    artifact: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_version": MODEL_VERSION,
        "model_type": "mlp",
        "activation": ACTIVATION,
        "preprocessing": "standard_scaler",
        "dataset_source": dataset_source,
        "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "feature_names": list(FEATURE_NAMES),
        "means": [float(value) for value in scaler.mean_],
        "scales": [float(value) for value in scaler.scale_],
        "hidden_weights": hidden_weights,
        "hidden_bias": [float(value) for value in classifier.intercepts_[0]],
        "output_weights": output_weights,
        "output_bias": float(classifier.intercepts_[1][0]),
        "thresholds": {"review": review_threshold, "decline": decline_threshold},
        "metrics": {
            "validation": {
                "samples": int(y_val.size),
                "fraud_cases": int(y_val.sum()),
            },
            "test": {
                "samples": int(y_test.size),
                "fraud_cases": int(y_test.sum()),
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "accuracy_at_review": round(
                    float(accuracy_score(y_test, test_scores >= review_threshold)), 6
                ),
                "review": review_metrics,
                "decline": decline_metrics,
            },
        },
        "training": {
            "samples": int(labels.size),
            "fraud_cases": int(labels.sum()),
            "fraud_rate": round(float(labels.mean()), 6),
            "fit_samples": int(y_train_val.size),
            "validation_samples": int(y_val.size),
            "test_samples": int(y_test.size),
            "features": len(FEATURE_NAMES),
            "architecture": f"{len(FEATURE_NAMES)} -> {HIDDEN_UNITS} {ACTIVATION} -> 1 sigmoid",
            "hidden_units": HIDDEN_UNITS,
            "activation": ACTIVATION,
            "review_precision_target": review_precision,
            "decline_precision_target": decline_precision,
            "random_seed": seed,
            "dataset_source": dataset_source,
            "split": split_strategy,
            "synthetic": dataset_source == "synthetic",
        },
    }

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

        # Sanity-check that the exported artifact reproduces the fitted model
        # before writing the cross-language parity fixture.
        sample = featurize(transactions[0])
        exported_probability = probability_from_features(artifact, sample)
        original_probability = float(pipeline.predict_proba(features[:1])[:, 1][0])
        if abs(exported_probability - original_probability) > 1e-9:
            raise RuntimeError("exported artifact does not reproduce the fitted model")

        parity_candidates = (
            transactions
            if dataset_source == "synthetic"
            else transactions[-min(len(transactions), PARITY_CANDIDATE_LIMIT):]
        )
        parity_path = destination.with_name("parity_cases.json")
        parity = {
            "schema_version": SCHEMA_VERSION,
            "model_version": artifact["model_version"],
            "tolerance": 1e-5,
            "cases": _parity_cases(artifact, parity_candidates),
        }
        parity_path.write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")

    return artifact


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraudlab.train",
        description="Train the Aegis model on IEEE-CIS or synthetic data and export it for Rust.",
    )
    parser.add_argument("--rows", type=int, default=20_000, help="number of synthetic transactions")
    parser.add_argument("--fraud-rate", type=float, default=0.04, help="share of fraudulent synthetic transactions")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--review-precision", type=float, default=0.55, help="validation precision target for review")
    parser.add_argument("--decline-precision", type=float, default=0.97, help="validation precision target for decline")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="model artifact path")
    parser.add_argument(
        "--dataset",
        choices=DATASET_CHOICES,
        default="auto",
        help="data source: auto (IEEE-CIS when present, else synthetic), ieee-cis, or synthetic",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="directory with IEEE-CIS train_transaction.csv and train_identity.csv",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="optional row cap for IEEE-CIS data (chronological prefix)",
    )
    parser.add_argument("--dataset-out", default=str(DEFAULT_DATASET), help="CSV output path for synthetic data")
    parser.add_argument("--no-dataset", action="store_true", help="do not write the synthetic CSV dataset")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    artifact = train(
        rows=args.rows,
        fraud_rate=args.fraud_rate,
        seed=args.seed,
        review_precision=args.review_precision,
        decline_precision=args.decline_precision,
        output_path=args.output,
        dataset_path=None if args.no_dataset else args.dataset_out,
        dataset=args.dataset,
        data_dir=args.data_dir,
        max_rows=args.max_rows,
    )

    metrics = artifact["metrics"]["test"]
    thresholds = artifact["thresholds"]
    training = artifact["training"]
    source_label = "IEEE-CIS" if artifact["dataset_source"] == "ieee-cis" else "synthetic"
    print(
        f"Trained Aegis model v{artifact['model_version']} ({training['architecture']}) "
        f"on {training['samples']:,} {source_label} rows ({training['fraud_rate']:.2%} fraud, "
        f"{training['split']} split)."
    )
    roc_auc = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "n/a"
    pr_auc = f"{metrics['pr_auc']:.4f}" if metrics["pr_auc"] is not None else "n/a"
    print(f"  Test ROC AUC: {roc_auc} | PR AUC: {pr_auc}")
    for name in ("review", "decline"):
        values = metrics[name]
        print(
            f"  {name.title():7s} at p >= {values['threshold']:.3f}: "
            f"precision {values['precision']:.2%}, recall {values['recall']:.2%}, "
            f"false positive rate {values['false_positive_rate']:.2%}"
        )
    print(f"  Review threshold {thresholds['review']:.3f} | decline threshold {thresholds['decline']:.3f}")
    print(f"  Model artifact: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
