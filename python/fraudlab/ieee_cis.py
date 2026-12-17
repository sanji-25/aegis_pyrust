"""Adapter for Kaggle's IEEE-CIS Fraud Detection dataset.

``load_ieee_cis`` reads ``train_transaction.csv`` and left-joins
``train_identity.csv`` on ``TransactionID``. Rows are sorted by
``TransactionDT`` (seconds since the start of the dataset) and every stateful
field is computed causally: a row only sees rows that come before it in that
order. The output uses the exact ``TRANSACTION_FIELDS`` schema from
:mod:`fraudlab.data`, so the 14-feature contract shared with Rust does not
change.

Column mapping
--------------
``transaction_id``       ``ieee_<TransactionID>``
``amount``               ``TransactionAmt`` (clamped to ``>= 0``)
``hour``                 ``int((TransactionDT // 3600) % 24)``
``channel``              ``online`` for ProductCD ``W``, ``transfer`` for
                         ``H`` / ``R``, ``card_present`` otherwise
``home_country``         two-letter code from ``addr2`` (``87`` -> ``US``),
                         else from the ``P_emaildomain`` suffix, else ``US``
``merchant_country``     two-letter code from the ``P_emaildomain`` suffix,
                         else from ``dist2``, else from ``id_31``, else the
                         home country
``account_age_days``     ``max(0, int(D1))``, or ``365`` when ``D1`` is missing
``tx_count_24h``         prior rows for the same ``card1`` within 24 hours
``avg_amount_30d``       causal mean amount for the same ``card1`` over the
                         prior 30 days; the current amount on the first row
``distance_from_home_km`` ``dist1``, else ``dist2``, else ``0.0``
``new_device``           ``True`` when a non-null ``(card1, DeviceInfo)`` pair
                         appears for the first time; null devices are ``False``
``failed_attempts_24h``  prior rapid-retry / declined-pattern events for the
                         same ``card1`` in the last 24 hours. A row is such an
                         event when the gap to the previous row on that card
                         is under 300 seconds, or when ``C1`` or ``C2`` is
                         positive.
``merchant_risk_score``  smoothed causal fraud rate of
                         ``(ProductCD, P_emaildomain)`` from prior rows only
``new_merchant``         ``True`` when ``(card1, ProductCD, P_emaildomain)``
                         appears for the first time
``is_fraud``             ``int(isFraud)``

Numeric ``addr2`` / ``dist2`` codes other than ``87`` are mapped to stable
two-letter codes in sorted numeric order, because the raw dataset does not
publish a code table. Email and device suffixes use a fixed TLD table
(``.uk`` -> ``GB``, ``.de`` -> ``DE``, and so on). Cross-border rows are
therefore driven by real differences between the home and merchant signals.
"""

from __future__ import annotations

import csv
import math
import re
from collections import deque
from pathlib import Path
from typing import Any

from .data import TRANSACTION_FIELDS

DEFAULT_DATA_DIR = Path("data/ieee_cis")
TRANSACTION_FILE = "train_transaction.csv"
IDENTITY_FILE = "train_identity.csv"

DAY_SECONDS = 86_400.0
MONTH_SECONDS = 2_592_000.0
RAPID_RETRY_SECONDS = 300.0
DEFAULT_ACCOUNT_AGE_DAYS = 365
US_ADDR2 = 87.0

# Bayesian smoothing for the causal merchant risk rate. The prior is a fixed
# constant, so the score never depends on the current row's label.
MERCHANT_RISK_PRIOR = 0.035
MERCHANT_RISK_STRENGTH = 20.0

TLD_COUNTRY: dict[str, str] = {
    "uk": "GB",
    "gb": "GB",
    "de": "DE",
    "fr": "FR",
    "ca": "CA",
    "au": "AU",
    "br": "BR",
    "in": "IN",
    "mx": "MX",
    "us": "US",
    "es": "ES",
    "it": "IT",
    "nl": "NL",
    "ru": "RU",
    "jp": "JP",
    "cn": "CN",
    "ch": "CH",
    "se": "SE",
    "no": "NO",
    "dk": "DK",
    "pl": "PL",
    "pt": "PT",
    "ie": "IE",
    "nz": "NZ",
    "za": "ZA",
    "ng": "NG",
    "ar": "AR",
    "co": "CO",
    "cl": "CL",
    "be": "BE",
    "at": "AT",
    "gr": "GR",
    "cz": "CZ",
    "ro": "RO",
    "hu": "HU",
    "tr": "TR",
    "il": "IL",
    "ae": "AE",
    "sg": "SG",
    "hk": "HK",
    "kr": "KR",
    "tw": "TW",
    "th": "TH",
    "my": "MY",
    "id": "ID",
    "ph": "PH",
    "vn": "VN",
    "pk": "PK",
}

# Country words that can appear in the id_31 device/browser string.
DEVICE_COUNTRY_WORDS: dict[str, str] = {
    "usa": "US",
    "uk": "GB",
    "gb": "GB",
    "germany": "DE",
    "france": "FR",
    "canada": "CA",
    "australia": "AU",
    "brazil": "BR",
    "india": "IN",
    "mexico": "MX",
    "spain": "ES",
    "italy": "IT",
    "netherlands": "NL",
    "russia": "RU",
    "japan": "JP",
    "china": "CN",
}

_FALLBACK_CODES: tuple[str, ...] = (
    "GB",
    "DE",
    "CA",
    "FR",
    "AU",
    "BR",
    "IN",
    "MX",
    "ES",
    "IT",
    "NL",
    "RU",
    "JP",
    "CN",
    "CH",
    "SE",
    "NO",
    "DK",
    "PL",
    "PT",
    "IE",
    "NZ",
    "ZA",
    "NG",
    "AR",
    "CO",
    "CL",
    "BE",
    "AT",
    "GR",
    "CZ",
    "RO",
    "HU",
    "TR",
    "IL",
    "AE",
    "SG",
    "HK",
    "KR",
    "TW",
    "TH",
    "MY",
    "ID",
    "PH",
    "VN",
    "PK",
)


def _clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return ""
    return text


def _to_float(value: Any) -> float | None:
    text = _clean(value)
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return number


def _country_codes() -> list[str]:
    """Deterministic codes for numeric addr2/dist2 values.

    Two-letter codes come first. The real Kaggle file has more unique dist2
    values than two-letter codes, so three-letter codes follow.
    """

    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    codes = [code for code in _FALLBACK_CODES if code != "US"]
    used = set(codes) | {"US"}
    for length in (2, 3):
        for first in letters:
            for second in letters:
                if length == 2:
                    code = first + second
                    if code not in used:
                        codes.append(code)
                        used.add(code)
                    continue
                for third in letters:
                    code = first + second + third
                    if code not in used:
                        codes.append(code)
                        used.add(code)
    return codes


def _numeric_country_map(values: set[float]) -> dict[float, str]:
    mapping: dict[float, str] = {}
    codes = iter(_country_codes())
    for value in sorted(values):
        if value == US_ADDR2:
            mapping[value] = "US"
        else:
            mapping[value] = next(codes)
    return mapping


def _country_from_email(domain: str) -> str | None:
    text = domain.strip().lower().rstrip(".")
    if not text or "." not in text:
        return None
    tld = text.rsplit(".", 1)[-1]
    return TLD_COUNTRY.get(tld)


def _country_from_device(device: str) -> str | None:
    text = device.strip().lower()
    if not text:
        return None
    for token in re.split(r"[^a-z]+", text):
        if token in DEVICE_COUNTRY_WORDS:
            return DEVICE_COUNTRY_WORDS[token]
    return None


def _load_identity(path: Path) -> dict[str, tuple[str, str]]:
    """Keep only the identity columns used by the feature adapter."""

    if not path.is_file():
        return {}
    identity: dict[str, tuple[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "TransactionID" not in reader.fieldnames:
            raise ValueError(f"{path} is missing the TransactionID column")
        for row in reader:
            key = _clean(row.get("TransactionID"))
            if key:
                identity[key] = (
                    _clean(row.get("DeviceInfo")),
                    _clean(row.get("id_31")),
                )
    return identity


def load_ieee_cis(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Load IEEE-CIS CSVs and return Aegis transactions in time order.

    ``max_rows`` keeps the first ``max_rows`` rows after the chronological
    sort, so the result is a causal prefix of the dataset.
    """

    directory = Path(data_dir)
    transaction_path = directory / TRANSACTION_FILE
    identity_path = directory / IDENTITY_FILE
    if not transaction_path.is_file():
        raise FileNotFoundError(
            f"IEEE-CIS transaction file not found: {transaction_path}. "
            "Run `make download-data` first."
        )
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows must be positive when provided")

    identity = _load_identity(identity_path)

    # The Kaggle CSV has 394 columns per row. Keep only the columns this
    # adapter uses so the full training file fits in memory.
    raw_rows: list[tuple[Any, ...]] = []
    with transaction_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        required = {"TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD"}
        missing = required - fields
        if missing:
            raise ValueError(f"{transaction_path} is missing required columns: {', '.join(sorted(missing))}")
        has_device = "DeviceInfo" in fields
        has_id_31 = "id_31" in fields
        for order, row in enumerate(reader):
            timestamp = _to_float(row.get("TransactionDT"))
            raw_rows.append(
                (
                    timestamp if timestamp is not None else 0.0,
                    order,
                    row.get("TransactionID"),
                    row.get("isFraud"),
                    row.get("TransactionAmt"),
                    row.get("ProductCD"),
                    row.get("card1"),
                    row.get("addr2"),
                    row.get("dist1"),
                    row.get("dist2"),
                    row.get("P_emaildomain"),
                    row.get("D1"),
                    row.get("C1"),
                    row.get("C2"),
                    row.get("DeviceInfo") if has_device else "",
                    row.get("id_31") if has_id_31 else "",
                )
            )

    raw_rows.sort(key=lambda item: (item[0], item[1]))
    if max_rows is not None:
        raw_rows = raw_rows[:max_rows]

    numeric_values: set[float] = set()
    for row in raw_rows:
        for value in (_to_float(row[7]), _to_float(row[9])):
            if value is not None:
                numeric_values.add(value)
    numeric_countries = _numeric_country_map(numeric_values)

    recent_24h: dict[str, deque[float]] = {}
    recent_30d: dict[str, deque[tuple[float, float]]] = {}
    sum_30d: dict[str, float] = {}
    failed_events: dict[str, deque[float]] = {}
    last_timestamp: dict[str, float] = {}
    seen_devices: set[tuple[str, str]] = set()
    seen_merchants: set[tuple[str, str, str]] = set()
    merchant_stats: dict[tuple[str, str], tuple[int, int]] = {}

    transactions: list[dict[str, Any]] = []
    for (
        timestamp,
        _,
        raw_id_value,
        fraud_value,
        amount_value,
        product_value,
        card_value,
        addr2_value,
        dist1_value,
        dist2_value,
        email_value,
        d1_value,
        c1_value,
        c2_value,
        device_value,
        id_31_value,
    ) in raw_rows:
        raw_id = _clean(raw_id_value)
        amount = max(_to_float(amount_value) or 0.0, 0.0)
        product = _clean(product_value).upper()
        if product == "W":
            channel = "online"
        elif product in {"H", "R"}:
            channel = "transfer"
        else:
            channel = "card_present"

        card = _clean(card_value) or "unknown"
        email = _clean(email_value).lower()
        identity_device, identity_id_31 = identity.get(raw_id, ("", ""))
        device = identity_device or _clean(device_value)
        device_id = identity_id_31 or _clean(id_31_value)

        addr2 = _to_float(addr2_value)
        dist1 = _to_float(dist1_value)
        dist2 = _to_float(dist2_value)
        email_country = _country_from_email(email)
        home_country = (
            (numeric_countries.get(addr2) if addr2 is not None else None)
            or email_country
            or "US"
        )
        merchant_country = (
            email_country
            or (numeric_countries.get(dist2) if dist2 is not None else None)
            or _country_from_device(device_id)
            or home_country
        )

        d1 = _to_float(d1_value)
        account_age_days = max(0, int(d1)) if d1 is not None else DEFAULT_ACCOUNT_AGE_DAYS

        if dist1 is not None:
            distance = dist1
        elif dist2 is not None:
            distance = dist2
        else:
            distance = 0.0
        distance = max(distance, 0.0)

        if device:
            device_key = (card, device)
            new_device = device_key not in seen_devices
            seen_devices.add(device_key)
        else:
            new_device = False

        merchant_key = (card, product, email)
        new_merchant = merchant_key not in seen_merchants
        seen_merchants.add(merchant_key)

        risk_key = (product, email)
        fraud_sum, key_count = merchant_stats.get(risk_key, (0, 0))
        merchant_risk = (fraud_sum + MERCHANT_RISK_STRENGTH * MERCHANT_RISK_PRIOR) / (
            key_count + MERCHANT_RISK_STRENGTH
        )
        merchant_risk = min(max(merchant_risk, 0.0), 1.0)

        # Velocity: only rows strictly before the current row are in the deques.
        day_window = recent_24h.setdefault(card, deque())
        while day_window and day_window[0] <= timestamp - DAY_SECONDS:
            day_window.popleft()
        tx_count_24h = len(day_window)

        month_window = recent_30d.setdefault(card, deque())
        while month_window and month_window[0][0] <= timestamp - MONTH_SECONDS:
            _, old_amount = month_window.popleft()
            sum_30d[card] -= old_amount
        if month_window:
            avg_amount_30d = sum_30d[card] / len(month_window)
        else:
            avg_amount_30d = amount

        failed_window = failed_events.setdefault(card, deque())
        while failed_window and failed_window[0] <= timestamp - DAY_SECONDS:
            failed_window.popleft()
        failed_attempts_24h = len(failed_window)

        c1 = _to_float(c1_value) or 0.0
        c2 = _to_float(c2_value) or 0.0
        previous_timestamp = last_timestamp.get(card)
        rapid_retry = (
            previous_timestamp is not None
            and (timestamp - previous_timestamp) < RAPID_RETRY_SECONDS
        )
        if rapid_retry or c1 > 0.0 or c2 > 0.0:
            failed_window.append(timestamp)
        last_timestamp[card] = timestamp

        is_fraud = 1 if (_to_float(fraud_value) or 0.0) >= 1.0 else 0

        record: dict[str, Any] = {
            "transaction_id": f"ieee_{raw_id}",
            "amount": amount,
            "hour": int(timestamp // 3600) % 24,
            "channel": channel,
            "home_country": home_country,
            "merchant_country": merchant_country,
            "account_age_days": account_age_days,
            "tx_count_24h": tx_count_24h,
            "avg_amount_30d": round(avg_amount_30d, 6),
            "distance_from_home_km": distance,
            "new_device": new_device,
            "failed_attempts_24h": failed_attempts_24h,
            "merchant_risk_score": round(merchant_risk, 6),
            "new_merchant": new_merchant,
            "is_fraud": is_fraud,
        }
        transactions.append({field: record[field] for field in TRANSACTION_FIELDS})

        # Update causal state after the row has been described.
        day_window.append(timestamp)
        month_window.append((timestamp, amount))
        sum_30d[card] = sum_30d.get(card, 0.0) + amount
        merchant_stats[risk_key] = (fraud_sum + is_fraud, key_count + 1)

    return transactions
