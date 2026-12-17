import csv
from pathlib import Path

import pytest

from fraudlab.data import TRANSACTION_FIELDS
from fraudlab.features import FEATURE_NAMES, featurize
from fraudlab.ieee_cis import (
    DEFAULT_ACCOUNT_AGE_DAYS,
    MERCHANT_RISK_PRIOR,
    MERCHANT_RISK_STRENGTH,
    load_ieee_cis,
)
from fraudlab.scoring import load_model, probability_from_features, shapley_contributions
from fraudlab.train import train

TX_COLUMNS = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "C1",
    "C2",
    "D1",
]
ID_COLUMNS = ["TransactionID", "DeviceInfo", "id_31"]


def _tx(
    tx_id,
    dt,
    amount,
    product,
    card,
    *,
    fraud=0,
    addr2="87",
    dist1="",
    dist2="",
    email="gmail.com",
    c1="0",
    c2="0",
    d1="100",
):
    return {
        "TransactionID": tx_id,
        "isFraud": fraud,
        "TransactionDT": dt,
        "TransactionAmt": amount,
        "ProductCD": product,
        "card1": card,
        "addr1": "100",
        "addr2": addr2,
        "dist1": dist1,
        "dist2": dist2,
        "P_emaildomain": email,
        "C1": c1,
        "C2": c2,
        "D1": d1,
    }


def _identity(tx_id, device, id_31="chrome 65"):
    return {"TransactionID": tx_id, "DeviceInfo": device, "id_31": id_31}


def _write_fixture(directory, transactions, identities):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "train_transaction.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TX_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(transactions)
    with (directory / "train_identity.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ID_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(identities)
    return directory


def _small_fixture():
    """Seven rows, written out of chronological order on purpose."""

    transactions = [
        _tx("1001", 0, 50.0, "W", 100, fraud=1, dist1="5", d1="100"),
        _tx("1002", 3600, 100.0, "H", 100, dist2="20", email="yahoo.co.uk", c1="1", d1=""),
        _tx("1003", 3720, 20.0, "C", 100, addr2="96", dist1="0", email="web.de", c1="1", d1="-5"),
        _tx("1004", 93720, 30.0, "R", 100, d1="10"),
        _tx("1005", 93730, 40.0, "W", 100, fraud=1, d1="10"),
        _tx("1006", 500, 10.0, "W", 200, d1="50"),
        _tx("1007", 200000, 15.0, "W", 300, d1="50"),
    ]
    identities = [
        _identity("1001", "Windows 10"),
        _identity("1002", "Windows 10"),
        _identity("1004", "iOS Device", "safari 11"),
        _identity("1005", "iOS Device", "safari 11"),
        _identity("1006", "Android"),
    ]
    return transactions, identities


def _by_id(rows):
    return {row["transaction_id"]: row for row in rows}


def test_maps_ieee_columns_to_the_transaction_schema(tmp_path):
    transactions, identities = _small_fixture()
    directory = _write_fixture(tmp_path / "ieee", transactions, identities)

    rows = load_ieee_cis(directory)

    # Sorted by TransactionDT, not by CSV order or TransactionID.
    assert [row["transaction_id"] for row in rows] == [
        "ieee_1001",
        "ieee_1006",
        "ieee_1002",
        "ieee_1003",
        "ieee_1004",
        "ieee_1005",
        "ieee_1007",
    ]
    assert all(tuple(row) == TRANSACTION_FIELDS for row in rows)
    assert all(row["channel"] in {"card_present", "online", "transfer", "atm"} for row in rows)
    assert all(len(row["home_country"]) == 2 and len(row["merchant_country"]) == 2 for row in rows)

    mapped = _by_id(rows)

    first = mapped["ieee_1001"]
    assert first["amount"] == pytest.approx(50.0)
    assert first["hour"] == 0
    assert first["channel"] == "online"
    assert first["home_country"] == "US"
    assert first["merchant_country"] == "US"
    assert first["account_age_days"] == 100
    assert first["distance_from_home_km"] == pytest.approx(5.0)  # dist1 wins over dist2
    assert first["new_device"] is True
    assert first["new_merchant"] is True
    assert first["is_fraud"] == 1

    transfer = mapped["ieee_1002"]
    assert transfer["channel"] == "transfer"  # ProductCD H
    assert transfer["hour"] == 1
    assert transfer["home_country"] == "US"
    assert transfer["merchant_country"] == "GB"  # .uk email suffix
    assert transfer["account_age_days"] == DEFAULT_ACCOUNT_AGE_DAYS  # missing D1
    assert transfer["distance_from_home_km"] == pytest.approx(20.0)  # dist1 missing -> dist2
    assert transfer["new_device"] is False  # same card and device as row 1001
    assert transfer["new_merchant"] is True  # new ProductCD and email pair

    card_present = mapped["ieee_1003"]
    assert card_present["channel"] == "card_present"  # ProductCD C
    assert card_present["home_country"] != "US"  # addr2 96 maps to another code
    assert card_present["merchant_country"] == "DE"  # .de email suffix
    assert card_present["account_age_days"] == 0  # negative D1 is clamped
    assert card_present["distance_from_home_km"] == pytest.approx(0.0)
    assert card_present["new_device"] is False  # no identity row -> null device
    assert card_present["new_merchant"] is True

    later_transfer = mapped["ieee_1004"]
    assert later_transfer["channel"] == "transfer"  # ProductCD R
    assert later_transfer["hour"] == 2
    assert later_transfer["home_country"] == "US"
    assert later_transfer["merchant_country"] == "US"  # generic .com email, no dist2
    assert later_transfer["distance_from_home_km"] == pytest.approx(0.0)
    assert later_transfer["new_device"] is True  # first iOS device on card 100
    assert later_transfer["new_merchant"] is True

    repeat = mapped["ieee_1005"]
    assert repeat["new_device"] is False  # iOS device seen on row 1004
    assert repeat["new_merchant"] is False  # (card 100, W, gmail.com) seen on row 1001

    # max_rows keeps the chronological prefix.
    prefix = load_ieee_cis(directory, max_rows=3)
    assert [row["transaction_id"] for row in prefix] == ["ieee_1001", "ieee_1006", "ieee_1002"]


def test_causal_rolling_velocity_uses_only_prior_rows(tmp_path):
    transactions, identities = _small_fixture()
    directory = _write_fixture(tmp_path / "ieee", transactions, identities)

    mapped = _by_id(load_ieee_cis(directory))

    first = mapped["ieee_1001"]
    assert first["tx_count_24h"] == 0
    assert first["avg_amount_30d"] == pytest.approx(50.0)  # first row uses its own amount
    assert first["failed_attempts_24h"] == 0

    other_card = mapped["ieee_1006"]
    assert other_card["tx_count_24h"] == 0
    assert other_card["avg_amount_30d"] == pytest.approx(10.0)

    second = mapped["ieee_1002"]
    assert second["tx_count_24h"] == 1  # row 1001 at t=0
    assert second["avg_amount_30d"] == pytest.approx(50.0)
    assert second["failed_attempts_24h"] == 0  # no prior flagged event on card 100

    third = mapped["ieee_1003"]
    assert third["tx_count_24h"] == 2  # rows 1001 and 1002
    assert third["avg_amount_30d"] == pytest.approx((50.0 + 100.0) / 2.0)
    assert third["failed_attempts_24h"] == 1  # row 1002 had C1 > 0

    # 90,000 seconds later: the 24-hour window is empty, the 30-day window is not.
    # Card 100 history is rows 1001, 1002, 1003; row 1006 belongs to card 200.
    fourth = mapped["ieee_1004"]
    assert fourth["tx_count_24h"] == 0
    assert fourth["avg_amount_30d"] == pytest.approx((50.0 + 100.0 + 20.0) / 3.0)
    assert fourth["failed_attempts_24h"] == 0

    fifth = mapped["ieee_1005"]
    assert fifth["tx_count_24h"] == 1  # row 1004, 10 seconds earlier
    assert fifth["avg_amount_30d"] == pytest.approx((50.0 + 100.0 + 20.0 + 30.0) / 4.0)
    assert fifth["failed_attempts_24h"] == 0  # row 1004 was not a rapid retry or decline

    # A row 10 seconds after row 1005 counts row 1005 as a rapid retry.
    transactions.append(_tx("1008", 93740, 25.0, "W", 100, d1="10"))
    directory = _write_fixture(tmp_path / "ieee_rapid", transactions, identities)
    rapid = _by_id(load_ieee_cis(directory))
    assert rapid["ieee_1008"]["tx_count_24h"] == 2  # rows 1004 and 1005
    assert rapid["ieee_1008"]["failed_attempts_24h"] == 1  # row 1005, gap 10s < 300s
    assert rapid["ieee_1008"]["avg_amount_30d"] == pytest.approx(
        (50.0 + 100.0 + 20.0 + 30.0 + 40.0) / 5.0
    )


def test_merchant_risk_score_has_no_target_leakage(tmp_path):
    transactions, identities = _small_fixture()
    directory = _write_fixture(tmp_path / "base", transactions, identities)
    base = _by_id(load_ieee_cis(directory))

    def expected_rate(fraud_sum, count):
        return (fraud_sum + MERCHANT_RISK_STRENGTH * MERCHANT_RISK_PRIOR) / (
            count + MERCHANT_RISK_STRENGTH
        )

    def same(actual, expected):
        return actual == pytest.approx(expected, abs=1e-6)

    # (W, gmail.com) history: row 1001 fraud=1, row 1006 fraud=0, row 1005 fraud=1.
    assert same(base["ieee_1001"]["merchant_risk_score"], expected_rate(0, 0))
    assert same(base["ieee_1006"]["merchant_risk_score"], expected_rate(1, 1))
    assert same(base["ieee_1005"]["merchant_risk_score"], expected_rate(1, 2))
    assert same(base["ieee_1007"]["merchant_risk_score"], expected_rate(2, 3))
    assert same(base["ieee_1002"]["merchant_risk_score"], expected_rate(0, 0))
    assert same(base["ieee_1003"]["merchant_risk_score"], expected_rate(0, 0))

    # Flip the label of the last (W, gmail.com) row. Its own score and every
    # earlier row must stay the same; only the later row 1007 may change.
    changed = [dict(row) for row in transactions]
    for row in changed:
        if row["TransactionID"] == "1005":
            row["isFraud"] = 0
    directory = _write_fixture(tmp_path / "flipped_last", changed, identities)
    flipped_last = _by_id(load_ieee_cis(directory))
    for tx_id in ("ieee_1001", "ieee_1006", "ieee_1002", "ieee_1003", "ieee_1004", "ieee_1005"):
        assert same(flipped_last[tx_id]["merchant_risk_score"], base[tx_id]["merchant_risk_score"])
    assert same(flipped_last["ieee_1007"]["merchant_risk_score"], expected_rate(1, 3))
    assert not same(flipped_last["ieee_1007"]["merchant_risk_score"], base["ieee_1007"]["merchant_risk_score"])

    # Flip the label of the first row. Row 1001 itself must not change, but
    # later rows with the same (ProductCD, P_emaildomain) key must change.
    changed = [dict(row) for row in transactions]
    for row in changed:
        if row["TransactionID"] == "1001":
            row["isFraud"] = 0
    directory = _write_fixture(tmp_path / "flipped_first", changed, identities)
    flipped_first = _by_id(load_ieee_cis(directory))
    assert same(flipped_first["ieee_1001"]["merchant_risk_score"], base["ieee_1001"]["merchant_risk_score"])
    assert same(flipped_first["ieee_1006"]["merchant_risk_score"], expected_rate(0, 1))
    assert same(flipped_first["ieee_1005"]["merchant_risk_score"], expected_rate(0, 2))
    assert same(flipped_first["ieee_1007"]["merchant_risk_score"], expected_rate(1, 3))
    # Rows with other keys are untouched.
    assert same(flipped_first["ieee_1002"]["merchant_risk_score"], base["ieee_1002"]["merchant_risk_score"])


def _training_fixture(count=240):
    transactions = []
    identities = []
    for index in range(count):
        tx_id = str(5000 + index)
        fraud = 1 if index % 9 == 4 else 0
        transactions.append(
            _tx(
                tx_id,
                index * 1800,
                5.0 + (index % 7) * 40.0 + (300.0 if fraud else 0.0),
                ["W", "H", "C", "R"][index % 4],
                1000 + (index % 12),
                fraud=fraud,
                addr2="87" if index % 5 else "96",
                dist1=str(index % 30),
                dist2=str((index * 3) % 50),
                email=["gmail.com", "yahoo.co.uk", "web.de", "mail.fr"][index % 4],
                c1="1" if index % 11 == 0 else "0",
                d1=str(30 + index),
            )
        )
        identities.append(_identity(tx_id, f"Device {index % 5}"))
    return transactions, identities


def test_training_on_ieee_cis_exports_a_rust_compatible_artifact(tmp_path):
    transactions, identities = _training_fixture()
    data_dir = _write_fixture(tmp_path / "ieee", transactions, identities)
    artifact_path = tmp_path / "fraud_model.json"

    artifact = train(
        dataset="ieee-cis",
        data_dir=data_dir,
        seed=7,
        review_precision=0.5,
        decline_precision=0.9,
        output_path=artifact_path,
        dataset_path=None,
    )

    assert artifact["dataset_source"] == "ieee-cis"
    assert artifact["training"]["dataset_source"] == "ieee-cis"
    assert artifact["training"]["split"] == "chronological"
    assert artifact["training"]["synthetic"] is False
    assert artifact["training"]["samples"] == 240
    assert artifact["training"]["fit_samples"] == 204  # 70% train + 15% validation
    assert artifact["training"]["validation_samples"] == 36
    assert artifact["training"]["test_samples"] == 36
    assert artifact["metrics"]["test"]["samples"] == 36
    assert artifact["metrics"]["test"]["fraud_cases"] > 0
    assert artifact["metrics"]["test"]["roc_auc"] is not None

    # Contract expected by rust/src/model.rs.
    assert artifact["schema_version"] == 2
    assert artifact["model_type"] == "mlp"
    assert artifact["activation"] == "tanh"
    assert artifact["feature_names"] == list(FEATURE_NAMES)
    assert len(artifact["means"]) == len(artifact["scales"]) == 14
    assert len(artifact["hidden_weights"]) == len(artifact["hidden_bias"]) == 16
    assert all(len(row) == 14 for row in artifact["hidden_weights"])
    assert len(artifact["output_weights"]) == 16
    assert 0.0 < artifact["thresholds"]["review"] < artifact["thresholds"]["decline"] <= 1.0

    exported = load_model(artifact_path)
    assert exported == artifact

    parity = __import__("json").loads((tmp_path / "parity_cases.json").read_text(encoding="utf-8"))
    assert parity["model_version"] == artifact["model_version"]
    assert len(parity["cases"]) >= 12
    for case in parity["cases"]:
        if case["name"].startswith("ieee_"):
            assert tuple(case["transaction"]) == TRANSACTION_FIELDS
        else:
            assert set(case["transaction"]) == set(TRANSACTION_FIELDS) - {"transaction_id", "is_fraud"}
        features = featurize(case["transaction"])
        assert probability_from_features(exported, features) == pytest.approx(
            case["probability"], abs=1e-12
        )
        assert shapley_contributions(exported, features) == pytest.approx(
            case["contributions"], abs=1e-12
        )


def test_auto_dataset_prefers_ieee_cis_and_falls_back_to_synthetic(tmp_path):
    empty_dir = tmp_path / "missing"
    synthetic = train(
        dataset="auto",
        data_dir=empty_dir,
        rows=600,
        seed=3,
        output_path=tmp_path / "synthetic.json",
        dataset_path=None,
    )
    assert synthetic["dataset_source"] == "synthetic"
    assert synthetic["training"]["split"] == "stratified"
    assert synthetic["training"]["synthetic"] is True

    transactions, identities = _training_fixture()
    data_dir = _write_fixture(tmp_path / "ieee", transactions, identities)
    real = train(
        dataset="auto",
        data_dir=data_dir,
        seed=3,
        output_path=tmp_path / "real.json",
        dataset_path=None,
    )
    assert real["dataset_source"] == "ieee-cis"
    assert real["training"]["split"] == "chronological"

    with pytest.raises(FileNotFoundError):
        train(
            dataset="ieee-cis",
            data_dir=empty_dir,
            output_path=tmp_path / "none.json",
            dataset_path=None,
        )
