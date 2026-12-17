"""Feature contract shared by the Python trainer and the Rust scorer.

Keep the order and formulas in this file aligned with ``rust/src/features.rs``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "log_amount",
    "amount_to_avg",
    "is_online",
    "is_transfer",
    "is_cross_border",
    "is_night",
    "new_device",
    "failed_attempts_24h",
    "tx_count_24h",
    "log_account_age_days",
    "log_distance_from_home_km",
    "merchant_risk_score",
    "new_merchant",
    "small_online_amount",
)

CHANNELS: tuple[str, ...] = ("card_present", "online", "transfer", "atm")

MAX_AMOUNT_TO_AVG = 20.0
MAX_FAILED_ATTEMPTS_24H = 10.0
MAX_TX_COUNT_24H = 30.0
MAX_ACCOUNT_AGE_DAYS = 100_000.0
SMALL_ONLINE_AMOUNT = 10.0


def featurize(transaction: Mapping[str, Any]) -> list[float]:
    """Turn one raw transaction into the ordered numeric feature vector."""

    amount = max(float(transaction["amount"]), 0.0)
    avg_amount = max(float(transaction["avg_amount_30d"]), 1.0)
    channel = str(transaction["channel"]).strip().lower()
    home_country = str(transaction["home_country"]).strip().upper()
    merchant_country = str(transaction["merchant_country"]).strip().upper()
    hour = int(transaction["hour"])
    account_age_days = min(
        max(float(transaction["account_age_days"]), 0.0), MAX_ACCOUNT_AGE_DAYS
    )
    tx_count_24h = min(max(float(transaction["tx_count_24h"]), 0.0), MAX_TX_COUNT_24H)
    distance_km = max(float(transaction["distance_from_home_km"]), 0.0)
    failed_attempts = min(
        max(float(transaction["failed_attempts_24h"]), 0.0), MAX_FAILED_ATTEMPTS_24H
    )
    merchant_risk = min(max(float(transaction["merchant_risk_score"]), 0.0), 1.0)

    is_online = 1.0 if channel == "online" else 0.0
    is_transfer = 1.0 if channel == "transfer" else 0.0
    is_cross_border = 1.0 if home_country != merchant_country else 0.0
    is_night = 1.0 if hour <= 5 or hour >= 23 else 0.0

    return [
        math.log1p(amount),
        min(amount / avg_amount, MAX_AMOUNT_TO_AVG),
        is_online,
        is_transfer,
        is_cross_border,
        is_night,
        1.0 if bool(transaction["new_device"]) else 0.0,
        failed_attempts,
        tx_count_24h,
        math.log1p(account_age_days),
        math.log1p(distance_km),
        merchant_risk,
        1.0 if bool(transaction["new_merchant"]) else 0.0,
        1.0 if is_online == 1.0 and amount < SMALL_ONLINE_AMOUNT else 0.0,
    ]
