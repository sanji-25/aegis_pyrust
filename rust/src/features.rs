//! Feature contract, input validation and stateful window enrichment.
//!
//! Keep the order and formulas in this file aligned with
//! `python/fraudlab/features.py`. The model loader checks the feature order.

use serde::{Deserialize, Serialize};

use crate::window::WindowSnapshot;

pub const FEATURE_NAMES: [&str; 14] = [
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
];

pub const FEATURE_LABELS: [&str; 14] = [
    "Log amount",
    "Amount vs. 30-day average",
    "Online channel",
    "Transfer channel",
    "Cross-border payment",
    "Overnight transaction",
    "New device",
    "Failed attempts (24h)",
    "Transaction velocity (24h)",
    "Account age",
    "Distance from home",
    "Merchant risk score",
    "New merchant",
    "Small online amount",
];

pub const CHANNELS: [&str; 4] = ["card_present", "online", "transfer", "atm"];
pub const DEFAULT_ACCOUNT_ID: &str = "acct_guest";

const MAX_AMOUNT_TO_AVG: f64 = 20.0;
const MAX_FAILED_ATTEMPTS_24H: f64 = 10.0;
const MAX_TX_COUNT_24H: f64 = 30.0;
const MAX_ACCOUNT_AGE_DAYS: f64 = 100_000.0;
const SMALL_ONLINE_AMOUNT: f64 = 10.0;
const MAX_TRANSACTION_ID_CHARS: usize = 80;
const MAX_ACCOUNT_ID_CHARS: usize = 64;
const MAX_METADATA_CHARS: usize = 80;

/// Raw transaction payload accepted by `POST /api/score`.
///
/// Velocity fields (`tx_count_24h`, `failed_attempts_24h`, `avg_amount_30d`)
/// are optional. When a caller omits them or sets `live_window` to `true`,
/// the Rust service fills them from the account's in-memory sliding window.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TransactionInput {
    #[serde(default)]
    pub transaction_id: Option<String>,
    #[serde(default)]
    pub account_id: Option<String>,
    pub amount: f64,
    pub hour: i64,
    pub channel: String,
    pub home_country: String,
    pub merchant_country: String,
    pub account_age_days: i64,
    #[serde(default)]
    pub tx_count_24h: Option<i64>,
    #[serde(default)]
    pub avg_amount_30d: Option<f64>,
    pub distance_from_home_km: f64,
    pub new_device: bool,
    #[serde(default)]
    pub failed_attempts_24h: Option<i64>,
    pub merchant_risk_score: f64,
    pub new_merchant: bool,
    /// Request live window values instead of manual velocity fields.
    #[serde(default)]
    pub live_window: Option<bool>,
    /// Mark this transaction as a failed attempt for later window lookups.
    #[serde(default)]
    pub failed_attempt: Option<bool>,
    /// Optional display metadata persisted with the transaction.
    #[serde(default)]
    pub customer: Option<String>,
    #[serde(default)]
    pub merchant: Option<String>,
}

/// Validated transaction with normalised values and resolved velocity fields.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Transaction {
    pub transaction_id: Option<String>,
    pub account_id: String,
    pub customer: Option<String>,
    pub merchant: Option<String>,
    pub amount: f64,
    pub hour: i64,
    pub channel: String,
    pub home_country: String,
    pub merchant_country: String,
    pub account_age_days: i64,
    pub tx_count_24h: i64,
    pub avg_amount_30d: f64,
    pub distance_from_home_km: f64,
    pub new_device: bool,
    pub failed_attempts_24h: i64,
    pub merchant_risk_score: f64,
    pub new_merchant: bool,
    pub failed_attempt: bool,
}

impl TransactionInput {
    /// Normalise an account identifier; blank or missing values use `acct_guest`.
    pub fn normalise_account_id(value: Option<&str>) -> String {
        let trimmed = value.map(str::trim).unwrap_or("");
        if trimmed.is_empty() {
            DEFAULT_ACCOUNT_ID.to_string()
        } else {
            trimmed.chars().take(MAX_ACCOUNT_ID_CHARS).collect()
        }
    }

    /// Validate with manual velocity fields only.
    #[cfg(test)]
    pub fn validate(self) -> Result<Transaction, String> {
        self.resolve(None)
    }

    /// Validate and resolve velocity fields.
    ///
    /// - `live_window = true` always uses the window snapshot.
    /// - Omitted velocity fields fall back to the window snapshot.
    /// - Explicit manual fields stay untouched unless `live_window` is true.
    /// - With no history, a missing `avg_amount_30d` falls back to the current
    ///   amount (or `1.0` for a zero amount), so `amount_to_avg` is `1`.
    pub fn resolve(self, snapshot: Option<WindowSnapshot>) -> Result<Transaction, String> {
        let channel = self.channel.trim().to_ascii_lowercase();
        if !CHANNELS.contains(&channel.as_str()) {
            return Err(format!("channel must be one of: {}", CHANNELS.join(", ")));
        }

        let home_country = normalise_country(&self.home_country, "home_country")?;
        let merchant_country = normalise_country(&self.merchant_country, "merchant_country")?;

        if !self.amount.is_finite() || self.amount < 0.0 {
            return Err("amount must be a finite number of 0 or more".to_string());
        }
        if !(0..=23).contains(&self.hour) {
            return Err("hour must be an integer from 0 to 23".to_string());
        }
        if self.account_age_days < 0 {
            return Err("account_age_days must be 0 or more".to_string());
        }
        if !self.distance_from_home_km.is_finite() || self.distance_from_home_km < 0.0 {
            return Err("distance_from_home_km must be a finite number of 0 or more".to_string());
        }
        if !self.merchant_risk_score.is_finite() || !(0.0..=1.0).contains(&self.merchant_risk_score) {
            return Err("merchant_risk_score must be between 0 and 1".to_string());
        }

        let use_live = self.live_window.unwrap_or(false);
        let snapshot = snapshot.unwrap_or_else(WindowSnapshot::empty);
        let fallback_avg = if self.amount > 0.0 { self.amount } else { 1.0 };

        let tx_count_24h = if use_live {
            snapshot.tx_count_24h
        } else {
            self.tx_count_24h.unwrap_or(snapshot.tx_count_24h)
        };
        let failed_attempts_24h = if use_live {
            snapshot.failed_attempts_24h
        } else {
            self.failed_attempts_24h
                .unwrap_or(snapshot.failed_attempts_24h)
        };
        let avg_amount_30d = if use_live {
            snapshot.avg_amount_30d.unwrap_or(fallback_avg)
        } else {
            self.avg_amount_30d
                .or(snapshot.avg_amount_30d)
                .unwrap_or(fallback_avg)
        };

        if tx_count_24h < 0 {
            return Err("tx_count_24h must be 0 or more".to_string());
        }
        if !avg_amount_30d.is_finite() || avg_amount_30d <= 0.0 {
            return Err("avg_amount_30d must be a finite number greater than 0".to_string());
        }
        if failed_attempts_24h < 0 {
            return Err("failed_attempts_24h must be 0 or more".to_string());
        }

        let transaction_id = self
            .transaction_id
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        if let Some(id) = &transaction_id {
            if id.chars().count() > MAX_TRANSACTION_ID_CHARS {
                return Err(format!(
                    "transaction_id must contain at most {MAX_TRANSACTION_ID_CHARS} characters"
                ));
            }
        }

        let account_id = Self::normalise_account_id(self.account_id.as_deref());

        Ok(Transaction {
            transaction_id,
            account_id,
            customer: clean_metadata(self.customer),
            merchant: clean_metadata(self.merchant),
            amount: self.amount,
            hour: self.hour,
            channel,
            home_country,
            merchant_country,
            account_age_days: self.account_age_days,
            tx_count_24h,
            avg_amount_30d,
            distance_from_home_km: self.distance_from_home_km,
            new_device: self.new_device,
            failed_attempts_24h,
            merchant_risk_score: self.merchant_risk_score,
            new_merchant: self.new_merchant,
            failed_attempt: self.failed_attempt.unwrap_or(false),
        })
    }
}

fn clean_metadata(value: Option<String>) -> Option<String> {
    value
        .map(|text| text.trim().chars().take(MAX_METADATA_CHARS).collect::<String>())
        .filter(|text| !text.is_empty())
}

fn normalise_country(value: &str, field: &str) -> Result<String, String> {
    let code = value.trim().to_ascii_uppercase();
    if code.len() == 2 && code.bytes().all(|byte| byte.is_ascii_alphabetic()) {
        Ok(code)
    } else {
        Err(format!("{field} must be a two-letter country code"))
    }
}

/// Turn a validated transaction into the ordered numeric feature vector.
pub fn featurize(transaction: &Transaction) -> Vec<f64> {
    let amount = transaction.amount.max(0.0);
    let avg_amount = transaction.avg_amount_30d.max(1.0);
    let account_age_days = (transaction.account_age_days.max(0) as f64).min(MAX_ACCOUNT_AGE_DAYS);
    let tx_count_24h = (transaction.tx_count_24h.max(0) as f64).min(MAX_TX_COUNT_24H);
    let distance_km = transaction.distance_from_home_km.max(0.0);
    let failed_attempts = (transaction.failed_attempts_24h.max(0) as f64).min(MAX_FAILED_ATTEMPTS_24H);
    let merchant_risk = transaction.merchant_risk_score.clamp(0.0, 1.0);

    let is_online = if transaction.channel == "online" { 1.0 } else { 0.0 };
    let is_transfer = if transaction.channel == "transfer" { 1.0 } else { 0.0 };
    let is_cross_border = if transaction.home_country != transaction.merchant_country { 1.0 } else { 0.0 };
    let is_night = if transaction.hour <= 5 || transaction.hour >= 23 { 1.0 } else { 0.0 };

    vec![
        amount.ln_1p(),
        (amount / avg_amount).min(MAX_AMOUNT_TO_AVG),
        is_online,
        is_transfer,
        is_cross_border,
        is_night,
        if transaction.new_device { 1.0 } else { 0.0 },
        failed_attempts,
        tx_count_24h,
        account_age_days.ln_1p(),
        distance_km.ln_1p(),
        merchant_risk,
        if transaction.new_merchant { 1.0 } else { 0.0 },
        if is_online == 1.0 && amount < SMALL_ONLINE_AMOUNT { 1.0 } else { 0.0 },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_input() -> TransactionInput {
        TransactionInput {
            transaction_id: Some("txn-test".to_string()),
            account_id: None,
            amount: 25.0,
            hour: 2,
            channel: "online".to_string(),
            home_country: "us".to_string(),
            merchant_country: "gb".to_string(),
            account_age_days: 99,
            tx_count_24h: Some(4),
            avg_amount_30d: Some(50.0),
            distance_from_home_km: 99.0,
            new_device: true,
            failed_attempts_24h: Some(2),
            merchant_risk_score: 0.4,
            new_merchant: true,
            live_window: None,
            failed_attempt: None,
            customer: None,
            merchant: None,
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "expected {expected}, got {actual}");
    }

    #[test]
    fn featurizes_a_known_transaction() {
        let transaction = base_input().validate().expect("valid transaction");
        assert_eq!(transaction.home_country, "US");
        assert_eq!(transaction.merchant_country, "GB");
        assert_eq!(transaction.account_id, "acct_guest");

        let features = featurize(&transaction);
        assert_eq!(features.len(), FEATURE_NAMES.len());
        let expected = [
            25.0_f64.ln_1p(),
            0.5,
            1.0,
            0.0,
            1.0,
            1.0,
            1.0,
            2.0,
            4.0,
            99.0_f64.ln_1p(),
            99.0_f64.ln_1p(),
            0.4,
            1.0,
            0.0,
        ];
        for (actual, expected_value) in features.iter().zip(expected) {
            assert_close(*actual, expected_value);
        }
    }

    #[test]
    fn clips_extreme_values_like_python() {
        let mut input = base_input();
        input.amount = 3.5;
        input.channel = "ONLINE".to_string();
        input.home_country = "us".to_string();
        input.merchant_country = "US".to_string();
        input.avg_amount_30d = Some(0.25);
        input.account_age_days = 500_000;
        input.tx_count_24h = Some(999);
        input.failed_attempts_24h = Some(999);
        input.merchant_risk_score = 4.2;
        input.hour = 23;
        // Input validation rejects out-of-range merchant risk, so build the
        // normalised transaction directly to test the defensive clipping.
        assert!(input.validate().is_err());

        let transaction = Transaction {
            transaction_id: None,
            account_id: "acct_guest".to_string(),
            customer: None,
            merchant: None,
            amount: 3.5,
            hour: 23,
            channel: "online".to_string(),
            home_country: "US".to_string(),
            merchant_country: "US".to_string(),
            account_age_days: 500_000,
            tx_count_24h: 999,
            avg_amount_30d: 0.25,
            distance_from_home_km: 10.0,
            new_device: false,
            failed_attempts_24h: 999,
            merchant_risk_score: 4.2,
            new_merchant: false,
            failed_attempt: false,
        };
        let features = featurize(&transaction);
        assert_close(features[1], 3.5);
        assert_close(features[4], 0.0);
        assert_close(features[5], 1.0);
        assert_close(features[7], 10.0);
        assert_close(features[8], 30.0);
        assert_close(features[9], 100_000.0_f64.ln_1p());
        assert_close(features[11], 1.0);
        assert_close(features[13], 1.0);
    }

    #[test]
    fn rejects_invalid_input() {
        let mut input = base_input();
        input.channel = "crypto".to_string();
        assert!(input.validate().is_err());

        let mut input = base_input();
        input.avg_amount_30d = Some(0.0);
        assert!(input.validate().is_err());

        let mut input = base_input();
        input.hour = 24;
        assert!(input.validate().is_err());

        let mut input = base_input();
        input.home_country = "USA".to_string();
        assert!(input.validate().is_err());

        let mut input = base_input();
        input.amount = f64::NAN;
        assert!(input.validate().is_err());

        let mut input = base_input();
        input.merchant_risk_score = 1.2;
        assert!(input.validate().is_err());

        let mut input = base_input();
        input.transaction_id = Some("x".repeat(81));
        assert!(input.validate().is_err());

        let mut input = base_input();
        input.tx_count_24h = Some(-1);
        assert!(input.validate().is_err());

        let mut input = base_input();
        input.failed_attempts_24h = Some(-3);
        assert!(input.validate().is_err());
    }

    #[test]
    fn blank_transaction_id_becomes_none() {
        let mut input = base_input();
        input.transaction_id = Some("   ".to_string());
        assert!(input.validate().expect("valid").transaction_id.is_none());
    }

    #[test]
    fn account_ids_default_and_trim() {
        let mut input = base_input();
        input.account_id = Some("   ".to_string());
        assert_eq!(input.validate().expect("valid").account_id, "acct_guest");

        let mut input = base_input();
        input.account_id = Some("  acct_demo  ".to_string());
        assert_eq!(input.validate().expect("valid").account_id, "acct_demo");

        let long = format!("acct_{}", "x".repeat(100));
        assert_eq!(
            TransactionInput::normalise_account_id(Some(&long)).chars().count(),
            64
        );
    }

    #[test]
    fn manual_velocity_fields_win_when_live_window_is_off() {
        let snapshot = WindowSnapshot {
            tx_count_24h: 9,
            failed_attempts_24h: 7,
            avg_amount_30d: Some(10.0),
        };
        let mut input = base_input();
        input.live_window = Some(false);
        let transaction = input.resolve(Some(snapshot)).expect("valid");
        assert_eq!(transaction.tx_count_24h, 4);
        assert_eq!(transaction.failed_attempts_24h, 2);
        assert_eq!(transaction.avg_amount_30d, 50.0);
    }

    #[test]
    fn live_window_overrides_manual_fields() {
        let snapshot = WindowSnapshot {
            tx_count_24h: 9,
            failed_attempts_24h: 7,
            avg_amount_30d: Some(10.0),
        };
        let mut input = base_input();
        input.live_window = Some(true);
        let transaction = input.resolve(Some(snapshot)).expect("valid");
        assert_eq!(transaction.tx_count_24h, 9);
        assert_eq!(transaction.failed_attempts_24h, 7);
        assert_eq!(transaction.avg_amount_30d, 10.0);
    }

    #[test]
    fn omitted_velocity_fields_use_the_window_and_fall_back_to_amount() {
        let snapshot = WindowSnapshot {
            tx_count_24h: 3,
            failed_attempts_24h: 1,
            avg_amount_30d: Some(40.0),
        };
        let mut input = base_input();
        input.tx_count_24h = None;
        input.failed_attempts_24h = None;
        input.avg_amount_30d = None;
        let transaction = input.clone().resolve(Some(snapshot)).expect("valid");
        assert_eq!(transaction.tx_count_24h, 3);
        assert_eq!(transaction.failed_attempts_24h, 1);
        assert_eq!(transaction.avg_amount_30d, 40.0);

        // No history at all: counts are zero and the average falls back to the amount.
        let empty = input.resolve(None).expect("valid");
        assert_eq!(empty.tx_count_24h, 0);
        assert_eq!(empty.failed_attempts_24h, 0);
        assert_eq!(empty.avg_amount_30d, 25.0);
    }

    #[test]
    fn failed_attempt_flag_defaults_to_false() {
        assert!(!base_input().validate().expect("valid").failed_attempt);
        let mut input = base_input();
        input.failed_attempt = Some(true);
        assert!(input.validate().expect("valid").failed_attempt);
    }
}
