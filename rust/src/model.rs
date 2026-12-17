//! Loads the exported Python non-linear model and turns feature vectors into
//! decisions with exact per-feature log-odds (Shapley) attributions.
//!
//! The model is a compact two-layer MLP with one tanh hidden layer:
//!
//! ```text
//! z_i   = (x_i - mean_i) / scale_i
//! h_j   = tanh(bias_j + sum_i W[j][i] * z_i)
//! logit = output_bias + sum_j output_weight_j * h_j
//! p     = sigmoid(logit)
//! ```
//!
//! Attributions are exact Shapley values of the logit with the training mean
//! (`z = 0`) as the baseline. There are 14 features, so all 2^14 feature
//! coalitions are enumerated. `python/fraudlab/scoring.py` uses the same
//! formula; the parity test checks both languages agree within `1e-5`.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::features::{FEATURE_LABELS, FEATURE_NAMES};

pub const SUPPORTED_SCHEMA_VERSION: u32 = 2;
const TOP_FACTOR_COUNT: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Thresholds {
    pub review: f64,
    pub decline: f64,
}

/// The JSON contract written by `python -m fraudlab.train`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Model {
    pub schema_version: u32,
    pub model_version: String,
    pub model_type: String,
    #[serde(default)]
    pub activation: String,
    #[serde(default)]
    pub trained_at: String,
    pub feature_names: Vec<String>,
    pub means: Vec<f64>,
    pub scales: Vec<f64>,
    /// First-layer weights, one row per hidden unit, one column per feature.
    pub hidden_weights: Vec<Vec<f64>>,
    pub hidden_bias: Vec<f64>,
    /// Second-layer weights, one value per hidden unit.
    pub output_weights: Vec<f64>,
    pub output_bias: f64,
    pub thresholds: Thresholds,
    #[serde(default)]
    pub metrics: Value,
    #[serde(default)]
    pub training: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Decision {
    Approve,
    Review,
    Decline,
}

impl Decision {
    pub fn as_str(&self) -> &'static str {
        match self {
            Decision::Approve => "APPROVE",
            Decision::Review => "REVIEW",
            Decision::Decline => "DECLINE",
        }
    }
}

/// One feature's exact contribution to the log-odds of fraud.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Factor {
    pub feature: String,
    pub label: String,
    pub impact: f64,
    pub direction: String,
}

#[derive(Debug, Clone)]
pub struct ModelScore {
    pub probability: f64,
    pub decision: Decision,
    pub factors: Vec<Factor>,
}

impl Model {
    /// Check that the artifact matches this binary's feature contract.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SUPPORTED_SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {SUPPORTED_SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        if self.model_version.trim().is_empty() {
            return Err("model_version must not be empty".to_string());
        }
        if self.model_type != "mlp" {
            return Err(format!(
                "unsupported model_type '{}' (expected 'mlp')",
                self.model_type
            ));
        }
        if self.activation != "tanh" {
            return Err(format!(
                "unsupported activation '{}' (expected 'tanh')",
                self.activation
            ));
        }

        let expected_count = FEATURE_NAMES.len();
        if self.feature_names.len() != expected_count {
            return Err(format!(
                "model has {} features, but this binary expects {expected_count}",
                self.feature_names.len()
            ));
        }
        for (index, (actual, expected)) in self.feature_names.iter().zip(FEATURE_NAMES).enumerate() {
            if actual != expected {
                return Err(format!(
                    "feature {index} is '{actual}', but this binary expects '{expected}'; retrain the model and rebuild the service"
                ));
            }
        }

        for (name, values) in [("means", &self.means), ("scales", &self.scales)] {
            if values.len() != expected_count {
                return Err(format!(
                    "{name} has {} values, expected {expected_count}",
                    values.len()
                ));
            }
            if values.iter().any(|value| !value.is_finite()) {
                return Err(format!("{name} must contain only finite numbers"));
            }
        }
        if self.scales.iter().any(|scale| *scale <= 0.0) {
            return Err("every scale must be greater than 0".to_string());
        }

        let hidden_units = self.hidden_weights.len();
        if hidden_units == 0 {
            return Err("hidden_weights must contain at least one hidden unit".to_string());
        }
        if self.hidden_bias.len() != hidden_units {
            return Err(format!(
                "hidden_bias has {} values, expected {hidden_units}",
                self.hidden_bias.len()
            ));
        }
        if self.output_weights.len() != hidden_units {
            return Err(format!(
                "output_weights has {} values, expected {hidden_units}",
                self.output_weights.len()
            ));
        }
        for (unit, row) in self.hidden_weights.iter().enumerate() {
            if row.len() != expected_count {
                return Err(format!(
                    "hidden_weights[{unit}] has {} values, expected {expected_count}",
                    row.len()
                ));
            }
            if row.iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "hidden_weights[{unit}] must contain only finite numbers"
                ));
            }
        }
        if self
            .hidden_bias
            .iter()
            .chain(self.output_weights.iter())
            .any(|value| !value.is_finite())
        {
            return Err("hidden_bias and output_weights must be finite".to_string());
        }
        if !self.output_bias.is_finite() {
            return Err("output_bias must be finite".to_string());
        }

        let review = self.thresholds.review;
        let decline = self.thresholds.decline;
        if !review.is_finite() || !decline.is_finite() {
            return Err("thresholds must be finite".to_string());
        }
        if !(0.0..=1.0).contains(&review) || !(0.0..=1.0).contains(&decline) {
            return Err("thresholds must be between 0 and 1".to_string());
        }
        if review >= decline {
            return Err("thresholds.review must be lower than thresholds.decline".to_string());
        }

        Ok(())
    }

    fn standardize(&self, features: &[f64]) -> Vec<f64> {
        assert_eq!(
            features.len(),
            FEATURE_NAMES.len(),
            "feature vector length does not match the model contract"
        );
        features
            .iter()
            .enumerate()
            .map(|(index, value)| (value - self.means[index]) / self.scales[index])
            .collect()
    }

    fn forward_hidden(&self, standardized: &[f64]) -> Vec<f64> {
        self.hidden_weights
            .iter()
            .enumerate()
            .map(|(unit, weights)| {
                let mut total = self.hidden_bias[unit];
                for (weight, value) in weights.iter().zip(standardized) {
                    total += weight * value;
                }
                total.tanh()
            })
            .collect()
    }

    /// Raw model logit before the sigmoid.
    #[cfg(test)]
    pub fn logit(&self, features: &[f64]) -> f64 {
        let standardized = self.standardize(features);
        let hidden = self.forward_hidden(&standardized);
        let mut logit = self.output_bias;
        for (weight, value) in self.output_weights.iter().zip(&hidden) {
            logit += weight * value;
        }
        logit
    }

    /// Exact Shapley values of the logit, one per feature, with the training
    /// mean (standardized zero vector) as the baseline.
    #[cfg(test)]
    pub fn shapley_contributions(&self, features: &[f64]) -> Vec<f64> {
        let standardized = self.standardize(features);
        self.shapley_from_standardized(&standardized)
    }

    fn shapley_from_standardized(&self, standardized: &[f64]) -> Vec<f64> {
        let feature_count = standardized.len();
        let unit_count = self.hidden_bias.len();
        let subset_count = 1usize << feature_count;
        let weights_lookup = |feature: usize, unit: usize| self.hidden_weights[unit][feature];

        // Pre-activation of every hidden unit for every feature subset.
        let mut preactivation = vec![0.0f64; subset_count * unit_count];
        for mask in 1..subset_count {
            let low = mask & mask.wrapping_neg();
            let feature = low.trailing_zeros() as usize;
            let previous = mask ^ low;
            let base = mask * unit_count;
            let prev_base = previous * unit_count;
            let value = standardized[feature];
            for unit in 0..unit_count {
                preactivation[base + unit] =
                    preactivation[prev_base + unit] + weights_lookup(feature, unit) * value;
            }
        }

        // Model logit for every subset: baseline features stay at the mean.
        let mut values = vec![0.0f64; subset_count];
        for mask in 0..subset_count {
            let base = mask * unit_count;
            let mut value = self.output_bias;
            for unit in 0..unit_count {
                let hidden = (preactivation[base + unit] + self.hidden_bias[unit]).tanh();
                value += self.output_weights[unit] * hidden;
            }
            values[mask] = value;
        }

        // Shapley weight for a coalition of size k: k! (n - k - 1)! / n!.
        let mut factorials = vec![1.0f64; feature_count + 1];
        for k in 2..=feature_count {
            factorials[k] = factorials[k - 1] * (k as f64);
        }
        let mut coalition_weights = vec![0.0f64; feature_count];
        for (k, weight) in coalition_weights.iter_mut().enumerate() {
            *weight = factorials[k] * factorials[feature_count - k - 1] / factorials[feature_count];
        }

        let mut contributions = vec![0.0f64; feature_count];
        for (feature, contribution) in contributions.iter_mut().enumerate() {
            let bit = 1usize << feature;
            let mut total = 0.0f64;
            for mask in 0..subset_count {
                if mask & bit == 0 {
                    let size = mask.count_ones() as usize;
                    total += coalition_weights[size] * (values[mask | bit] - values[mask]);
                }
            }
            *contribution = total;
        }
        contributions
    }

    /// Probability and exact Shapley contributions in one forward pass.
    pub fn evaluate(&self, features: &[f64]) -> (f64, Vec<f64>) {
        let standardized = self.standardize(features);
        let hidden = self.forward_hidden(&standardized);
        let mut logit = self.output_bias;
        for (weight, value) in self.output_weights.iter().zip(&hidden) {
            logit += weight * value;
        }
        let contributions = self.shapley_from_standardized(&standardized);
        (sigmoid(logit), contributions)
    }

    /// Score a validated feature vector and explain the strongest contributors.
    pub fn score(&self, features: &[f64]) -> ModelScore {
        let (probability, contributions) = self.evaluate(features);
        let decision = if probability >= self.thresholds.decline {
            Decision::Decline
        } else if probability >= self.thresholds.review {
            Decision::Review
        } else {
            Decision::Approve
        };

        let mut factors: Vec<Factor> = contributions
            .into_iter()
            .enumerate()
            .map(|(index, impact)| Factor {
                feature: FEATURE_NAMES[index].to_string(),
                label: FEATURE_LABELS[index].to_string(),
                impact,
                direction: if impact >= 0.0 { "increases" } else { "decreases" }.to_string(),
            })
            .collect();

        factors.sort_by(|left, right| {
            right
                .impact
                .abs()
                .partial_cmp(&left.impact.abs())
                .unwrap_or(Ordering::Equal)
        });
        factors.truncate(TOP_FACTOR_COUNT);

        ModelScore {
            probability,
            decision,
            factors,
        }
    }
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp_value = value.exp();
        exp_value / (1.0 + exp_value)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::features::{featurize, TransactionInput};

    fn test_model() -> Model {
        let mut hidden_weights = vec![vec![0.0; FEATURE_NAMES.len()]; 2];
        hidden_weights[0][0] = 1.0;
        hidden_weights[1][1] = 1.0;
        Model {
            schema_version: SUPPORTED_SCHEMA_VERSION,
            model_version: "test".to_string(),
            model_type: "mlp".to_string(),
            activation: "tanh".to_string(),
            trained_at: String::new(),
            feature_names: FEATURE_NAMES.iter().map(|name| name.to_string()).collect(),
            means: vec![0.0; FEATURE_NAMES.len()],
            scales: vec![1.0; FEATURE_NAMES.len()],
            hidden_weights,
            hidden_bias: vec![0.0, 0.0],
            output_weights: vec![2.0, 1.0],
            output_bias: -1.0,
            thresholds: Thresholds {
                review: 0.3,
                decline: 0.7,
            },
            metrics: Value::Null,
            training: Value::Null,
        }
    }

    fn features_with(first: f64, second: f64) -> Vec<f64> {
        let mut features = vec![0.0; FEATURE_NAMES.len()];
        features[0] = first;
        features[1] = second;
        features
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn validates_the_feature_contract() {
        let model = test_model();
        assert!(model.validate().is_ok());

        let mut wrong_order = test_model();
        wrong_order.feature_names.swap(0, 1);
        assert!(wrong_order.validate().is_err());

        let mut bad_thresholds = test_model();
        bad_thresholds.thresholds.review = 0.8;
        assert!(bad_thresholds.validate().is_err());

        let mut bad_scale = test_model();
        bad_scale.scales[3] = 0.0;
        assert!(bad_scale.validate().is_err());

        let mut bad_schema = test_model();
        bad_schema.schema_version = 1;
        assert!(bad_schema.validate().is_err());

        let mut bad_type = test_model();
        bad_type.model_type = "logistic_regression".to_string();
        assert!(bad_type.validate().is_err());

        let mut bad_activation = test_model();
        bad_activation.activation = "relu".to_string();
        assert!(bad_activation.validate().is_err());

        let mut bad_row = test_model();
        bad_row.hidden_weights[0].pop();
        assert!(bad_row.validate().is_err());

        let mut bad_bias = test_model();
        bad_bias.hidden_bias[0] = f64::NAN;
        assert!(bad_bias.validate().is_err());

        let mut bad_output = test_model();
        bad_output.output_weights.pop();
        assert!(bad_output.validate().is_err());

        let mut no_units = test_model();
        no_units.hidden_weights.clear();
        no_units.hidden_bias.clear();
        no_units.output_weights.clear();
        assert!(no_units.validate().is_err());
    }

    #[test]
    fn scores_a_two_layer_tanh_network_and_applies_thresholds() {
        let model = test_model();

        let low = model.score(&features_with(0.0, 0.0));
        assert_close(low.probability, sigmoid(-1.0));
        assert_eq!(low.decision, Decision::Approve);

        let medium = model.score(&features_with(0.5, 0.0));
        assert_close(medium.probability, sigmoid(-1.0 + 2.0 * 0.5_f64.tanh()));
        assert_eq!(medium.decision, Decision::Review);

        let high = model.score(&features_with(2.0, 0.0));
        assert_close(high.probability, sigmoid(-1.0 + 2.0 * 2.0_f64.tanh()));
        assert_eq!(high.decision, Decision::Decline);

        // The second hidden unit matters too.
        let both = model.score(&features_with(0.5, 2.0));
        assert_close(
            both.probability,
            sigmoid(-1.0 + 2.0 * 0.5_f64.tanh() + 2.0_f64.tanh()),
        );
    }

    #[test]
    fn shapley_values_sum_to_the_logit_gap_and_match_a_closed_form() {
        let model = test_model();
        let features = features_with(0.7, 1.3);
        let contributions = model.shapley_contributions(&features);

        let gap = model.logit(&features) - model.logit(&model.means);
        let total: f64 = contributions.iter().sum();
        assert_close(total, gap);

        // Independent features with an additive output have Shapley values
        // equal to their solo contributions: phi_0 = 2 * tanh(0.7),
        // phi_1 = tanh(1.3), and the other twelve are exactly zero.
        assert_close(contributions[0], 2.0 * 0.7_f64.tanh());
        assert_close(contributions[1], 1.3_f64.tanh());
        for value in &contributions[2..] {
            assert_close(*value, 0.0);
        }
    }

    #[test]
    fn ranks_factors_by_absolute_impact() {
        let model = test_model();
        let score = model.score(&features_with(0.7, 1.3));
        assert_eq!(score.factors.len(), TOP_FACTOR_COUNT);
        assert_eq!(score.factors[0].feature, "log_amount");
        assert_eq!(score.factors[0].direction, "increases");
        assert_close(score.factors[0].impact, 2.0 * 0.7_f64.tanh());
        assert_eq!(score.factors[1].feature, "amount_to_avg");
        assert_close(score.factors[1].impact, 1.3_f64.tanh());
    }

    fn models_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("models")
    }

    #[derive(Debug, Deserialize)]
    struct ParityFile {
        model_version: String,
        tolerance: f64,
        cases: Vec<ParityCase>,
    }

    #[derive(Debug, Deserialize)]
    struct ParityCase {
        name: String,
        transaction: TransactionInput,
        probability: f64,
        decision: String,
        contributions: Vec<f64>,
    }

    #[test]
    fn matches_python_scores_and_shapley_values_within_tolerance() {
        let raw = std::fs::read_to_string(models_dir().join("fraud_model.json"))
            .expect("models/fraud_model.json exists (run make train)");
        let model: Model = serde_json::from_str(&raw).expect("valid model JSON");
        model.validate().expect("valid model artifact");

        let raw_parity = std::fs::read_to_string(models_dir().join("parity_cases.json"))
            .expect("models/parity_cases.json exists (run make train)");
        let parity: ParityFile = serde_json::from_str(&raw_parity).expect("valid parity JSON");
        assert_eq!(parity.model_version, model.model_version);
        assert!(parity.cases.len() >= 12);
        assert!(parity.tolerance <= 1e-5);

        for case in &parity.cases {
            let transaction = case
                .transaction
                .clone()
                .validate()
                .unwrap_or_else(|error| panic!("{} is invalid: {error}", case.name));
            let features = featurize(&transaction);
            let (probability, contributions) = model.evaluate(&features);
            assert!(
                (probability - case.probability).abs() <= parity.tolerance,
                "{}: probability {} vs Python {}",
                case.name,
                probability,
                case.probability
            );
            let decision = if probability >= model.thresholds.decline {
                Decision::Decline
            } else if probability >= model.thresholds.review {
                Decision::Review
            } else {
                Decision::Approve
            };
            assert_eq!(
                decision.as_str(),
                case.decision,
                "{}: decision mismatch",
                case.name
            );

            assert_eq!(contributions.len(), case.contributions.len());
            for (index, (actual, expected)) in
                contributions.iter().zip(&case.contributions).enumerate()
            {
                assert!(
                    (actual - expected).abs() <= parity.tolerance,
                    "{}: contribution {index} is {actual} vs Python {expected}",
                    case.name
                );
            }

            let total: f64 = contributions.iter().sum();
            let gap = model.logit(&features) - model.logit(&model.means);
            assert!(
                (total - gap).abs() < 1e-6,
                "{}: Shapley values must sum to the logit gap",
                case.name
            );
        }
    }

    #[test]
    fn is_truly_non_linear_across_interaction_contexts() {
        // Same feature change must have a different effect in another context.
        let raw = std::fs::read_to_string(models_dir().join("fraud_model.json"))
            .expect("models/fraud_model.json exists (run make train)");
        let model: Model = serde_json::from_str(&raw).expect("valid model JSON");
        model.validate().expect("valid model artifact");

        let case = |new_device: bool, hour: i64, merchant_country: &str| TransactionInput {
            transaction_id: None,
            account_id: None,
            amount: 25.0,
            hour,
            channel: "online".to_string(),
            home_country: "US".to_string(),
            merchant_country: merchant_country.to_string(),
            account_age_days: 99,
            tx_count_24h: Some(4),
            avg_amount_30d: Some(50.0),
            distance_from_home_km: 99.0,
            new_device,
            failed_attempts_24h: Some(2),
            merchant_risk_score: 0.4,
            new_merchant: true,
            live_window: None,
            failed_attempt: None,
            customer: None,
            merchant: None,
        };
        let logit_of = |new_device: bool, hour: i64, country: &str| {
            let transaction = case(new_device, hour, country)
                .validate()
                .expect("valid case");
            model.logit(&featurize(&transaction))
        };

        let risky_context =
            logit_of(true, 2, "GB") - logit_of(false, 2, "GB");
        let calm_context =
            logit_of(true, 14, "US") - logit_of(false, 14, "US");
        assert!(
            (risky_context - calm_context).abs() > 1e-3,
            "new_device must interact with night and cross-border context"
        );
    }
}
