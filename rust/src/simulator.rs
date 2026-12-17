//! Deterministic traffic simulator: legitimate payments and attack sequences.
//!
//! Every sequence of 20 beats has:
//! - beats 0..=14: returning customers making normal local payments,
//! - beat 5: a single account-takeover style transfer,
//! - beats 15..=19: a five-step card-testing burst from the same account.
//!
//! Simulated transactions set `live_window = true`, so the Rust velocity engine
//! fills `tx_count_24h`, `failed_attempts_24h` and `avg_amount_30d` from the
//! account's sliding window. Repeated card-testing attempts accumulate in that
//! window and raise the risk score naturally.

use crate::features::TransactionInput;

pub const CYCLE: u64 = 20;
const LEGIT_BEATS: u64 = 15;
const TAKEOVER_BEAT: u64 = 5;
const LEGIT_ACCOUNTS: [(&str, &str, &str); 4] = [
    ("acct_sim_ava", "Ava Patel", "Northstar Coffee"),
    ("acct_sim_liam", "Liam Novak", "Bramble Market"),
    ("acct_sim_maya", "Maya Chen", "Aurora Goods"),
    ("acct_sim_noah", "Noah Williams", "Peak Outfitters"),
];

/// Small deterministic linear congruential generator (no external crates).
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: (seed ^ 0x9E37_79B9_7F4A_7C15) | 1,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.state
    }

    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    fn below(&mut self, upper: usize) -> usize {
        (self.next_u64() % upper as u64) as usize
    }
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn base_input(account_id: &str, customer: &str, merchant: &str) -> TransactionInput {
    TransactionInput {
        transaction_id: None,
        account_id: Some(account_id.to_string()),
        amount: 0.0,
        hour: 12,
        channel: "card_present".to_string(),
        home_country: "US".to_string(),
        merchant_country: "US".to_string(),
        account_age_days: 365,
        tx_count_24h: None,
        avg_amount_30d: None,
        distance_from_home_km: 2.0,
        new_device: false,
        failed_attempts_24h: None,
        merchant_risk_score: 0.1,
        new_merchant: false,
        live_window: Some(true),
        failed_attempt: Some(false),
        customer: Some(customer.to_string()),
        merchant: Some(merchant.to_string()),
    }
}

/// First sequence number for a burst. Starting at beat 12 places the five
/// card-testing beats inside an eight-transaction burst.
pub fn burst_start(burst_index: u64) -> u64 {
    burst_index * CYCLE + 12
}

/// Build the simulated transaction for one sequence number.
pub fn transaction_at(sequence: u64, seed: u64) -> TransactionInput {
    let beat = sequence % CYCLE;
    let mut rng = Rng::new(
        seed.wrapping_add(sequence.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    );

    if beat >= LEGIT_BEATS {
        // Card-testing burst: tiny cross-border online charges, same account.
        // The first attempts look borderline on their own; the sliding window
        // adds velocity and failed attempts, pushing later attempts over the
        // decline line.
        let step = beat - LEGIT_BEATS;
        let mut tx = base_input("acct_sim_tester", "Unverified cardholder", "Nova Digital");
        tx.amount = round2(rng.between(0.79, 4.99));
        tx.hour = 1;
        tx.channel = "online".to_string();
        tx.home_country = "GB".to_string();
        tx.merchant_country = "US".to_string();
        tx.account_age_days = 300;
        tx.distance_from_home_km = 38.0 + rng.between(0.0, 8.0);
        tx.new_device = step >= 2;
        tx.merchant_risk_score = 0.22;
        tx.new_merchant = true;
        tx.failed_attempt = Some(step < 3);
        return tx;
    }

    if beat == TAKEOVER_BEAT {
        let mut tx = base_input("acct_sim_takeover", "Priya Nair", "Meridian Transfer");
        tx.amount = round2(rng.between(1_700.0, 2_400.0));
        tx.hour = 3;
        tx.channel = "transfer".to_string();
        tx.account_age_days = 420;
        tx.distance_from_home_km = 620.0;
        tx.new_device = true;
        tx.merchant_risk_score = 0.54;
        tx.new_merchant = false;
        tx.failed_attempt = Some(true);
        return tx;
    }

    // Returning customer, normal behaviour.
    let (account_id, customer, merchant) = LEGIT_ACCOUNTS[rng.below(LEGIT_ACCOUNTS.len())];
    let mut tx = base_input(account_id, customer, merchant);
    tx.amount = round2(rng.between(9.0, 240.0));
    tx.hour = 8 + rng.below(13) as i64;
    tx.channel = match rng.below(10) {
        0..=5 => "card_present",
        6..=8 => "online",
        _ => "transfer",
    }
    .to_string();
    let (home, merchant_country) = if rng.below(20) == 0 {
        ("GB", "DE")
    } else {
        ("US", "US")
    };
    tx.home_country = home.to_string();
    tx.merchant_country = merchant_country.to_string();
    tx.account_age_days = 180 + rng.below(1_400) as i64;
    tx.distance_from_home_km = ((rng.between(0.4, 28.0)) * 10.0).round() / 10.0;
    tx.new_device = rng.below(20) == 0;
    tx.merchant_risk_score = (rng.between(0.04, 0.26) * 1_000.0).round() / 1_000.0;
    tx.new_merchant = rng.below(10) == 0;
    tx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cycle_contains_legit_payments_and_attack_sequences() {
        let legit = transaction_at(3, 42);
        assert!(legit.account_id.as_deref().unwrap().starts_with("acct_sim_"));
        assert_eq!(legit.live_window, Some(true));
        assert_eq!(legit.failed_attempt, Some(false));
        assert!(legit.tx_count_24h.is_none());

        let takeover = transaction_at(TAKEOVER_BEAT, 42);
        assert_eq!(takeover.account_id.as_deref(), Some("acct_sim_takeover"));
        assert_eq!(takeover.channel, "transfer");
        assert!(takeover.new_device);

        for beat in LEGIT_BEATS..CYCLE {
            let attack = transaction_at(beat, 7);
            assert_eq!(attack.account_id.as_deref(), Some("acct_sim_tester"));
            assert_eq!(attack.channel, "online");
            assert_eq!(attack.new_device, beat >= LEGIT_BEATS + 2);
            assert!(attack.new_merchant);
            assert!(attack.amount < 5.0);
            assert_eq!(attack.failed_attempt, Some(beat < LEGIT_BEATS + 3));
        }
    }

    #[test]
    fn transactions_are_deterministic_and_valid() {
        let first = transaction_at(17, 99);
        let second = transaction_at(17, 99);
        assert_eq!(first, second);

        for sequence in 0..CYCLE * 2 {
            let tx = transaction_at(sequence, 5);
            tx.clone()
                .resolve(None)
                .unwrap_or_else(|error| panic!("sequence {sequence} is invalid: {error}"));
        }
    }

    #[test]
    fn burst_starts_before_the_card_testing_run() {
        let start = burst_start(0);
        assert_eq!(start % CYCLE, 12);
        let accounts: Vec<String> = (start..start + 8)
            .map(|seq| transaction_at(seq, 1).account_id.unwrap())
            .collect();
        assert_eq!(accounts.iter().filter(|id| *id == "acct_sim_tester").count(), 5);
    }
}
