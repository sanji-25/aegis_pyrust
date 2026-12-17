import math

import pytest

from fraudlab.features import FEATURE_NAMES, featurize


BASE_TRANSACTION = {
    "amount": 25.0,
    "hour": 2,
    "channel": "online",
    "home_country": "us",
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


def test_feature_contract_is_stable():
    assert len(FEATURE_NAMES) == 14
    assert FEATURE_NAMES[0] == "log_amount"
    assert FEATURE_NAMES[-1] == "small_online_amount"


def test_featurize_known_transaction():
    features = featurize(BASE_TRANSACTION)
    expected = [
        math.log1p(25.0),
        0.5,
        1.0,
        0.0,
        1.0,
        1.0,
        1.0,
        2.0,
        4.0,
        math.log1p(99.0),
        math.log1p(99.0),
        0.4,
        1.0,
        0.0,
    ]
    assert features == pytest.approx(expected)


def test_featurize_clips_extreme_values():
    transaction = {
        **BASE_TRANSACTION,
        "amount": 3.5,
        "channel": "ONLINE",
        "home_country": "US",
        "merchant_country": "US",
        "avg_amount_30d": 0.25,
        "account_age_days": 500_000,
        "tx_count_24h": 999,
        "failed_attempts_24h": 999,
        "merchant_risk_score": 4.2,
        "hour": 23,
    }
    features = featurize(transaction)

    assert features[1] == pytest.approx(3.5)  # average is floored at 1.0
    assert features[4] == 0.0  # local payment
    assert features[5] == 1.0  # 23:00 is overnight
    assert features[7] == 10.0  # failed attempts are capped
    assert features[8] == 30.0  # velocity is capped
    assert features[9] == pytest.approx(math.log1p(100_000.0))
    assert features[11] == 1.0  # merchant risk is clamped
    assert features[13] == 1.0  # small online amount
