"""Synthetic fintech transactions for model development.

The data is generated from simple behavioural stories (card testing, account
takeover and card-not-present theft) plus a noisy legitimate baseline. It is
useful for demos and tests, not for making claims about real fraud.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Any

from .features import CHANNELS

TRANSACTION_FIELDS: tuple[str, ...] = (
    "transaction_id",
    "amount",
    "hour",
    "channel",
    "home_country",
    "merchant_country",
    "account_age_days",
    "tx_count_24h",
    "avg_amount_30d",
    "distance_from_home_km",
    "new_device",
    "failed_attempts_24h",
    "merchant_risk_score",
    "new_merchant",
    "is_fraud",
)

HOME_COUNTRIES: tuple[str, ...] = ("US", "GB", "DE", "CA", "FR", "IN", "BR", "AU", "NG", "ZA")
HOME_COUNTRY_WEIGHTS: tuple[float, ...] = (0.36, 0.11, 0.09, 0.08, 0.07, 0.09, 0.07, 0.05, 0.04, 0.04)
LEGIT_CHANNEL_WEIGHTS: tuple[float, ...] = (0.57, 0.30, 0.08, 0.05)

FRAUD_PATTERNS: tuple[str, ...] = ("card_not_present", "account_takeover", "card_testing", "subtle")
FRAUD_PATTERN_WEIGHTS: tuple[float, ...] = (0.34, 0.26, 0.17, 0.23)


def _weighted_country(rng: random.Random) -> str:
    return rng.choices(HOME_COUNTRIES, weights=HOME_COUNTRY_WEIGHTS, k=1)[0]


def _other_country(rng: random.Random, home_country: str) -> str:
    return rng.choice([country for country in HOME_COUNTRIES if country != home_country])


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _account_age(rng: random.Random) -> int:
    return int(_clamp(rng.lognormvariate(math.log(420), 1.05), 1, 5_000))


def _baseline_avg_amount(rng: random.Random) -> float:
    return round(_clamp(rng.lognormvariate(math.log(70), 0.65), 5, 6_000), 2)


def _baseline_tx_count(rng: random.Random) -> int:
    return rng.choices(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        weights=[0.270, 0.370, 0.180, 0.080, 0.045, 0.025, 0.015, 0.008, 0.004, 0.002, 0.001],
        k=1,
    )[0]


def _hour(rng: random.Random, night_probability: float) -> int:
    if rng.random() < night_probability:
        return rng.choice([23, 0, 1, 2, 3, 4, 5])
    if rng.random() < 0.82:
        return rng.randint(7, 22)
    return rng.randrange(24)


def _legitimate(rng: random.Random) -> dict[str, Any]:
    home_country = _weighted_country(rng)
    cross_border = rng.random() < 0.10
    channel = rng.choices(CHANNELS, weights=LEGIT_CHANNEL_WEIGHTS, k=1)[0]

    amount = _clamp(rng.lognormvariate(math.log(65), 0.9), 0.75, 5_000)
    if channel == "online" and rng.random() < 0.05:
        amount = rng.uniform(0.99, 8.99)  # ordinary small digital purchase

    return {
        "amount": round(amount, 2),
        "hour": _hour(rng, night_probability=0.12),
        "channel": channel,
        "home_country": home_country,
        "merchant_country": _other_country(rng, home_country) if cross_border else home_country,
        "account_age_days": _account_age(rng),
        "tx_count_24h": _baseline_tx_count(rng),
        "avg_amount_30d": _baseline_avg_amount(rng),
        "distance_from_home_km": round(_clamp(rng.lognormvariate(math.log(6), 1.0), 0.1, 500), 1),
        "new_device": rng.random() < 0.06,
        "failed_attempts_24h": rng.choices([0, 1, 2, 3], weights=[0.90, 0.08, 0.018, 0.002], k=1)[0],
        "merchant_risk_score": round(_clamp(rng.betavariate(2, 12), 0, 1), 3),
        "new_merchant": rng.random() < 0.10,
        "is_fraud": 0,
    }


def _card_not_present(rng: random.Random) -> dict[str, Any]:
    home_country = _weighted_country(rng)
    cross_border = rng.random() < 0.65

    return {
        "amount": round(_clamp(rng.lognormvariate(math.log(380), 0.85), 25, 9_000), 2),
        "hour": _hour(rng, night_probability=0.55),
        "channel": "online",
        "home_country": home_country,
        "merchant_country": _other_country(rng, home_country) if cross_border else home_country,
        "account_age_days": _account_age(rng),
        "tx_count_24h": rng.choices([0, 1, 2, 3, 4, 5, 6], weights=[0.08, 0.25, 0.27, 0.20, 0.12, 0.05, 0.03], k=1)[0],
        "avg_amount_30d": _baseline_avg_amount(rng),
        "distance_from_home_km": round(_clamp(rng.lognormvariate(math.log(280), 1.0), 10, 8_000), 1),
        "new_device": rng.random() < 0.85,
        "failed_attempts_24h": rng.choices([0, 1, 2, 3], weights=[0.55, 0.30, 0.12, 0.03], k=1)[0],
        "merchant_risk_score": round(_clamp(rng.betavariate(5, 4), 0, 1), 3),
        "new_merchant": rng.random() < 0.50,
        "is_fraud": 1,
    }


def _account_takeover(rng: random.Random) -> dict[str, Any]:
    home_country = _weighted_country(rng)
    cross_border = rng.random() < 0.35
    if rng.random() < 0.45:
        account_age_days = int(_clamp(rng.lognormvariate(math.log(25), 0.8), 1, 90))
    else:
        account_age_days = _account_age(rng)

    return {
        "amount": round(_clamp(rng.lognormvariate(math.log(900), 0.75), 100, 15_000), 2),
        "hour": _hour(rng, night_probability=0.50),
        "channel": rng.choices(["transfer", "online", "atm", "card_present"], weights=[0.52, 0.32, 0.10, 0.06], k=1)[0],
        "home_country": home_country,
        "merchant_country": _other_country(rng, home_country) if cross_border else home_country,
        "account_age_days": account_age_days,
        "tx_count_24h": rng.choices([0, 1, 2, 3, 4, 5, 6], weights=[0.10, 0.28, 0.28, 0.18, 0.10, 0.04, 0.02], k=1)[0],
        "avg_amount_30d": _baseline_avg_amount(rng),
        "distance_from_home_km": round(_clamp(rng.lognormvariate(math.log(180), 1.1), 5, 8_000), 1),
        "new_device": rng.random() < 0.95,
        "failed_attempts_24h": rng.choices([0, 1, 2, 3, 4, 5, 6, 7], weights=[0.03, 0.07, 0.15, 0.22, 0.22, 0.15, 0.10, 0.06], k=1)[0],
        "merchant_risk_score": round(_clamp(rng.betavariate(4, 4), 0, 1), 3),
        "new_merchant": rng.random() < 0.35,
        "is_fraud": 1,
    }


def _card_testing(rng: random.Random) -> dict[str, Any]:
    home_country = _weighted_country(rng)
    cross_border = rng.random() < 0.55
    if rng.random() < 0.55:
        account_age_days = int(_clamp(rng.lognormvariate(math.log(35), 0.8), 1, 120))
    else:
        account_age_days = _account_age(rng)

    if rng.random() < 0.85:
        amount = round(rng.uniform(0.75, 8.99), 2)
    else:
        amount = round(rng.uniform(10.5, 24.0), 2)

    return {
        "amount": amount,
        "hour": _hour(rng, night_probability=0.45),
        "channel": "online",
        "home_country": home_country,
        "merchant_country": _other_country(rng, home_country) if cross_border else home_country,
        "account_age_days": account_age_days,
        "tx_count_24h": rng.randint(5, 15),
        "avg_amount_30d": _baseline_avg_amount(rng),
        "distance_from_home_km": round(_clamp(rng.lognormvariate(math.log(140), 1.1), 2, 5_000), 1),
        "new_device": rng.random() < 0.55,
        "failed_attempts_24h": rng.choices([0, 1, 2, 3, 4, 5, 6], weights=[0.07, 0.15, 0.23, 0.22, 0.16, 0.10, 0.07], k=1)[0],
        "merchant_risk_score": round(_clamp(rng.betavariate(4, 5), 0, 1), 3),
        "new_merchant": rng.random() < 0.82,
        "is_fraud": 1,
    }


def _subtle_fraud(rng: random.Random) -> dict[str, Any]:
    """Fraud that looks close to normal behaviour and creates a review queue."""

    home_country = _weighted_country(rng)
    cross_border = rng.random() < 0.15
    account_age_days = _account_age(rng)
    if rng.random() < 0.20:
        account_age_days = int(_clamp(rng.lognormvariate(math.log(30), 0.8), 1, 120))

    return {
        "amount": round(_clamp(rng.lognormvariate(math.log(140), 0.8), 10, 2_500), 2),
        "hour": _hour(rng, night_probability=0.12),
        "channel": rng.choices(CHANNELS, weights=[0.32, 0.40, 0.22, 0.06], k=1)[0],
        "home_country": home_country,
        "merchant_country": _other_country(rng, home_country) if cross_border else home_country,
        "account_age_days": account_age_days,
        "tx_count_24h": _baseline_tx_count(rng),
        "avg_amount_30d": _baseline_avg_amount(rng),
        "distance_from_home_km": round(_clamp(rng.lognormvariate(math.log(20), 1.1), 0.5, 1_000), 1),
        "new_device": rng.random() < 0.18,
        "failed_attempts_24h": rng.choices([0, 1, 2, 3], weights=[0.75, 0.20, 0.04, 0.01], k=1)[0],
        "merchant_risk_score": round(_clamp(rng.betavariate(2.8, 6), 0, 1), 3),
        "new_merchant": rng.random() < 0.25,
        "is_fraud": 1,
    }


def generate_transactions(
    rows: int = 20_000,
    fraud_rate: float = 0.04,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Return a reproducible, shuffled list of synthetic transactions."""

    if rows < 100:
        raise ValueError("rows must be at least 100")
    if not 0.0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5")

    rng = random.Random(seed)
    fraud_count = max(1, round(rows * fraud_rate))
    legitimate_count = rows - fraud_count

    transactions = [_legitimate(rng) for _ in range(legitimate_count)]
    for _ in range(fraud_count):
        pattern = rng.choices(FRAUD_PATTERNS, weights=FRAUD_PATTERN_WEIGHTS, k=1)[0]
        if pattern == "card_not_present":
            transactions.append(_card_not_present(rng))
        elif pattern == "account_takeover":
            transactions.append(_account_takeover(rng))
        elif pattern == "card_testing":
            transactions.append(_card_testing(rng))
        else:
            transactions.append(_subtle_fraud(rng))

    rng.shuffle(transactions)
    for index, transaction in enumerate(transactions, start=1):
        transaction["transaction_id"] = f"txn_{index:07d}"

    ordered = [{field: transaction[field] for field in TRANSACTION_FIELDS} for transaction in transactions]
    return ordered


def save_dataset(transactions: list[dict[str, Any]], path: str | Path) -> Path:
    """Write transactions to CSV and return the output path."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRANSACTION_FIELDS)
        writer.writeheader()
        writer.writerows(transactions)
    return destination
