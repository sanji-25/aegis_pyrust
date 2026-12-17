//! Sample cases served to the dashboard. They also make quick API demos easy.

use serde::Serialize;

use crate::features::TransactionInput;

#[derive(Debug, Clone, Serialize)]
pub struct DemoCase {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub customer: &'static str,
    pub merchant: &'static str,
    pub transaction: TransactionInput,
}

fn demo_input(
    transaction_id: &str,
    account_id: &str,
    customer: &str,
    merchant: &str,
    amount: f64,
    hour: i64,
    channel: &str,
    home_country: &str,
    merchant_country: &str,
    account_age_days: i64,
    tx_count_24h: i64,
    avg_amount_30d: f64,
    distance_from_home_km: f64,
    new_device: bool,
    failed_attempts_24h: i64,
    merchant_risk_score: f64,
    new_merchant: bool,
) -> TransactionInput {
    TransactionInput {
        transaction_id: Some(transaction_id.to_string()),
        account_id: Some(account_id.to_string()),
        amount,
        hour,
        channel: channel.to_string(),
        home_country: home_country.to_string(),
        merchant_country: merchant_country.to_string(),
        account_age_days,
        tx_count_24h: Some(tx_count_24h),
        avg_amount_30d: Some(avg_amount_30d),
        distance_from_home_km,
        new_device,
        failed_attempts_24h: Some(failed_attempts_24h),
        merchant_risk_score,
        new_merchant,
        live_window: None,
        failed_attempt: None,
        customer: Some(customer.to_string()),
        merchant: Some(merchant.to_string()),
    }
}

/// Four cases that exercise the approve, review and decline paths.
pub fn demo_cases() -> Vec<DemoCase> {
    vec![
        DemoCase {
            id: "online-shop",
            name: "Online shop",
            description: "A familiar online purchase from an established account. Known device, local merchant, normal hour.",
            customer: "Maya Chen",
            merchant: "Aurora Goods",
            transaction: demo_input(
                "demo-online-shop",
                "acct_demo_maya",
                "Maya Chen",
                "Aurora Goods",
                82.40,
                19,
                "online",
                "US",
                "US",
                620,
                1,
                70.0,
                3.1,
                false,
                0,
                0.16,
                true,
            ),
        },
        DemoCase {
            id: "new-phone",
            name: "New phone",
            description: "A $420 online purchase from a new device on a 25-day-old account. Risky enough for a human review, not for an automatic block.",
            customer: "Daniel Okafor",
            merchant: "Lumen Audio",
            transaction: demo_input(
                "demo-new-phone",
                "acct_demo_daniel",
                "Daniel Okafor",
                "Lumen Audio",
                420.0,
                15,
                "online",
                "US",
                "US",
                25,
                2,
                75.0,
                10.0,
                true,
                0,
                0.25,
                false,
            ),
        },
        DemoCase {
            id: "card-testing",
            name: "Card testing",
            description: "A tiny cross-border online charge after 14 transactions in 24 hours, from a new device with failed attempts.",
            customer: "Unverified cardholder",
            merchant: "Nova Digital",
            transaction: demo_input(
                "demo-card-testing",
                "acct_demo_tester",
                "Unverified cardholder",
                "Nova Digital",
                2.99,
                1,
                "online",
                "GB",
                "US",
                21,
                14,
                46.0,
                180.0,
                true,
                3,
                0.61,
                true,
            ),
        },
        DemoCase {
            id: "account-takeover",
            name: "Account takeover",
            description: "A large overnight transfer from a new device after four failed attempts, far from home.",
            customer: "Priya Nair",
            merchant: "Meridian Transfer",
            transaction: demo_input(
                "demo-account-takeover",
                "acct_demo_priya",
                "Priya Nair",
                "Meridian Transfer",
                1850.0,
                3,
                "transfer",
                "US",
                "US",
                420,
                3,
                74.0,
                620.0,
                true,
                4,
                0.54,
                false,
            ),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_cases_are_valid() {
        let cases = demo_cases();
        assert_eq!(cases.len(), 4);
        for case in cases {
            case.transaction
                .clone()
                .validate()
                .unwrap_or_else(|error| panic!("{} is invalid: {error}", case.id));
            assert!(!case.customer.trim().is_empty());
            assert!(!case.merchant.trim().is_empty());
            let transaction = case.transaction.clone().validate().expect("valid");
            assert!(!transaction.account_id.trim().is_empty());
            assert_eq!(transaction.customer.as_deref(), Some(case.customer));
            assert_eq!(transaction.merchant.as_deref(), Some(case.merchant));
        }
    }
}
