import json
import math
from pathlib import Path

import pytest

from fraudlab.data import TRANSACTION_FIELDS, generate_transactions
from fraudlab.features import FEATURE_NAMES, featurize
from fraudlab.scoring import (
    load_model,
    logit_from_features,
    predict_probability,
    probability_from_features,
    shapley_contributions,
)
from fraudlab.train import train

REPO_MODELS = Path(__file__).resolve().parents[2] / "models"


def test_transactions_are_reproducible_and_labelled():
    first = generate_transactions(rows=1_000, fraud_rate=0.04, seed=7)
    second = generate_transactions(rows=1_000, fraud_rate=0.04, seed=7)

    assert first == second
    assert len(first) == 1_000
    assert sum(row["is_fraud"] for row in first) == 40
    assert len({row["transaction_id"] for row in first}) == 1_000
    assert tuple(first[0]) == TRANSACTION_FIELDS
    assert all(row["channel"] in {"card_present", "online", "transfer", "atm"} for row in first)


def test_training_exports_non_linear_model_with_exact_explanations(tmp_path):
    artifact_path = tmp_path / "fraud_model.json"
    artifact = train(
        rows=6_000,
        seed=11,
        output_path=artifact_path,
        dataset_path=None,
        dataset="synthetic",
    )

    assert artifact["schema_version"] == 2
    assert artifact["model_type"] == "mlp"
    assert artifact["activation"] == "tanh"
    assert len(artifact["feature_names"]) == len(artifact["means"]) == len(artifact["scales"])
    assert len(artifact["hidden_weights"]) == len(artifact["hidden_bias"]) == 16
    assert all(len(row) == 14 for row in artifact["hidden_weights"])
    assert len(artifact["output_weights"]) == 16
    assert math.isfinite(artifact["output_bias"])
    assert 0.0 < artifact["thresholds"]["review"] < artifact["thresholds"]["decline"] <= 1.0
    assert artifact["metrics"]["test"]["roc_auc"] > 0.95
    assert artifact["metrics"]["test"]["samples"] == 900
    assert artifact["training"]["samples"] == 6_000
    assert "tanh" in artifact["training"]["architecture"]

    exported = load_model(artifact_path)
    assert exported == json.loads(artifact_path.read_text(encoding="utf-8"))

    # A parity fixture is written next to the artifact for the Rust test suite.
    parity = json.loads((tmp_path / "parity_cases.json").read_text(encoding="utf-8"))
    assert parity["model_version"] == artifact["model_version"]
    assert len(parity["cases"]) >= 12
    for case in parity["cases"]:
        features = featurize(case["transaction"])
        assert probability_from_features(exported, features) == pytest.approx(case["probability"], abs=1e-12)
        assert shapley_contributions(exported, features) == pytest.approx(case["contributions"], abs=1e-12)

    safe = {
        "amount": 14.8,
        "hour": 9,
        "channel": "card_present",
        "home_country": "US",
        "merchant_country": "US",
        "account_age_days": 940,
        "tx_count_24h": 1,
        "avg_amount_30d": 62.5,
        "distance_from_home_km": 2.4,
        "new_device": False,
        "failed_attempts_24h": 0,
        "merchant_risk_score": 0.08,
        "new_merchant": False,
    }
    risky = {
        **safe,
        "amount": 1_850.0,
        "hour": 3,
        "channel": "transfer",
        "tx_count_24h": 3,
        "avg_amount_30d": 74.0,
        "distance_from_home_km": 620.0,
        "new_device": True,
        "failed_attempts_24h": 4,
        "merchant_risk_score": 0.54,
    }

    safe_score = predict_probability(exported, safe)
    risky_score = predict_probability(exported, risky)
    assert 0.0 < safe_score < 0.5
    assert risky_score > 0.5
    assert risky_score > safe_score


def test_shapley_attributions_sum_to_the_logit_gap():
    model = load_model(REPO_MODELS / "fraud_model.json")
    transaction = {
        "amount": 420.0,
        "hour": 15,
        "channel": "online",
        "home_country": "US",
        "merchant_country": "US",
        "account_age_days": 25,
        "tx_count_24h": 2,
        "avg_amount_30d": 75.0,
        "distance_from_home_km": 10.0,
        "new_device": True,
        "failed_attempts_24h": 0,
        "merchant_risk_score": 0.25,
        "new_merchant": False,
    }
    features = featurize(transaction)
    contributions = shapley_contributions(model, features)

    baseline_logit = logit_from_features(model, model["means"])
    total_logit = logit_from_features(model, features)
    assert len(contributions) == len(FEATURE_NAMES)
    assert sum(contributions) == pytest.approx(total_logit - baseline_logit, abs=1e-9)


def test_non_linear_interactions_differ_from_a_linear_model():
    """Interaction cases must produce different attributions than a linear sum."""

    model = load_model(REPO_MODELS / "fraud_model.json")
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
    with_all = predict_probability(model, base)
    without_device = predict_probability(model, {**base, "new_device": False})
    daytime_local = predict_probability(model, {**base, "hour": 14, "merchant_country": "US"})

    # A linear model would give the same log-odds shift for a feature no matter
    # what the other features are. The MLP must not behave that way.
    def logit(probability):
        return math.log(probability / (1.0 - probability))

    night_cross_border_device = logit(with_all) - logit(without_device)
    daytime = {**base, "hour": 14, "merchant_country": "US"}
    daytime_local_device = logit(predict_probability(model, daytime)) - logit(
        predict_probability(model, {**daytime, "new_device": False})
    )
    assert abs(night_cross_border_device - daytime_local_device) > 1e-3
    assert with_all > without_device


def test_repository_artifact_matches_parity_fixture():
    """The Python scorer must match the Python values stored for the Rust test."""

    model = load_model(REPO_MODELS / "fraud_model.json")
    parity = json.loads((REPO_MODELS / "parity_cases.json").read_text(encoding="utf-8"))
    tolerance = parity["tolerance"]
    assert parity["model_version"] == model["model_version"]
    assert len(parity["cases"]) >= 12
    for case in parity["cases"]:
        features = featurize(case["transaction"])
        assert abs(probability_from_features(model, features) - case["probability"]) <= tolerance
        contributions = shapley_contributions(model, features)
        assert len(contributions) == 14
        for actual, expected in zip(contributions, case["contributions"]):
            assert abs(actual - expected) <= tolerance


def test_training_rejects_bad_split_sizes(tmp_path):
    with pytest.raises(ValueError):
        train(
            rows=500,
            test_size=0.5,
            val_size=0.4,
            output_path=tmp_path / "model.json",
            dataset_path=None,
            dataset="synthetic",
        )
