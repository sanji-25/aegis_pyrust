//! SQLite persistence for scored transactions and analyst dispositions.

use std::path::Path;
use std::sync::Mutex;

use rusqlite::types::Value as SqlValue;
use rusqlite::{params, params_from_iter, Connection, OptionalExtension};
use serde::Serialize;

use crate::api::ScoreResponse;
use crate::features::Transaction;

pub const STATUS_PENDING: &str = "PENDING";
pub const STATUS_APPROVED_BY_ANALYST: &str = "APPROVED_BY_ANALYST";
pub const STATUS_CONFIRMED_FRAUD: &str = "CONFIRMED_FRAUD";
pub const ALL_STATUSES: [&str; 3] = [
    STATUS_PENDING,
    STATUS_APPROVED_BY_ANALYST,
    STATUS_CONFIRMED_FRAUD,
];
pub const RESOLUTION_STATUSES: [&str; 2] = [STATUS_APPROVED_BY_ANALYST, STATUS_CONFIRMED_FRAUD];
pub const ALL_DECISIONS: [&str; 3] = ["APPROVE", "REVIEW", "DECLINE"];

/// One persisted transaction with its stored score response.
#[derive(Debug, Clone, Serialize)]
pub struct StoredTransaction {
    pub transaction: Transaction,
    pub result: ScoreResponse,
}

#[derive(Debug, Clone, Default)]
pub struct TransactionFilter {
    pub decision: Option<String>,
    pub status: Option<String>,
    pub limit: i64,
    pub offset: i64,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct FeedbackStats {
    pub pending: u64,
    pub resolved: u64,
    pub approved_by_analyst: u64,
    pub confirmed_fraud: u64,
    pub review_precision: Option<f64>,
    pub override_rate: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoreStats {
    pub total: u64,
    pub approved: u64,
    pub review: u64,
    pub declined: u64,
    pub recent: Vec<ScoreResponse>,
    pub feedback: FeedbackStats,
}

#[derive(Debug)]
pub struct Persistence {
    connection: Mutex<Connection>,
}

impl Persistence {
    /// Open (and create if needed) a SQLite database file.
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|error| {
                    format!(
                        "could not create database directory {}: {error}",
                        parent.display()
                    )
                })?;
            }
        }
        let connection = Connection::open(path).map_err(|error| {
            format!("could not open database at {}: {error}", path.display())
        })?;
        Self::from_connection(connection)
    }

    /// In-memory database for tests.
    #[cfg(test)]
    pub fn in_memory() -> Result<Self, String> {
        let connection = Connection::open_in_memory()
            .map_err(|error| format!("could not open in-memory database: {error}"))?;
        Self::from_connection(connection)
    }

    fn from_connection(connection: Connection) -> Result<Self, String> {
        connection
            .execute_batch(
                "PRAGMA journal_mode = WAL;
                 PRAGMA busy_timeout = 5000;
                 CREATE TABLE IF NOT EXISTS transactions (
                     transaction_id TEXT PRIMARY KEY,
                     account_id TEXT NOT NULL,
                     customer TEXT NOT NULL,
                     merchant TEXT NOT NULL,
                     amount REAL NOT NULL,
                     decision TEXT NOT NULL,
                     status TEXT NOT NULL DEFAULT 'PENDING',
                     risk_score REAL NOT NULL,
                     scored_at_unix_ms INTEGER NOT NULL,
                     resolved_at_unix_ms INTEGER,
                     transaction_json TEXT NOT NULL,
                     response_json TEXT NOT NULL
                 );
                 CREATE INDEX IF NOT EXISTS idx_transactions_scored_at
                     ON transactions (scored_at_unix_ms DESC);
                 CREATE INDEX IF NOT EXISTS idx_transactions_decision
                     ON transactions (decision);
                 CREATE INDEX IF NOT EXISTS idx_transactions_status
                     ON transactions (status);",
            )
            .map_err(|error| format!("could not initialise database schema: {error}"))?;
        Ok(Self {
            connection: Mutex::new(connection),
        })
    }

    /// Insert a new score, or replace an earlier score for the same transaction.
    /// A new score resets the analyst disposition to `PENDING`.
    pub fn save_score(&self, transaction: &Transaction, response: &ScoreResponse) -> Result<(), String> {
        let transaction_json = serde_json::to_string(transaction)
            .map_err(|error| format!("could not serialise transaction: {error}"))?;
        let response_json = serde_json::to_string(response)
            .map_err(|error| format!("could not serialise score response: {error}"))?;
        let guard = self
            .connection
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .execute(
                "INSERT INTO transactions (
                     transaction_id, account_id, customer, merchant, amount, decision,
                     status, risk_score, scored_at_unix_ms, resolved_at_unix_ms,
                     transaction_json, response_json
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
                 ON CONFLICT(transaction_id) DO UPDATE SET
                     account_id = excluded.account_id,
                     customer = excluded.customer,
                     merchant = excluded.merchant,
                     amount = excluded.amount,
                     decision = excluded.decision,
                     status = excluded.status,
                     risk_score = excluded.risk_score,
                     scored_at_unix_ms = excluded.scored_at_unix_ms,
                     resolved_at_unix_ms = excluded.resolved_at_unix_ms,
                     transaction_json = excluded.transaction_json,
                     response_json = excluded.response_json",
                params![
                    response.transaction_id,
                    response.account_id,
                    response.customer,
                    response.merchant,
                    transaction.amount,
                    response.decision.as_str(),
                    STATUS_PENDING,
                    response.risk_score,
                    response.scored_at_unix_ms as i64,
                    Option::<i64>::None,
                    transaction_json,
                    response_json,
                ],
            )
            .map_err(|error| format!("could not store transaction: {error}"))?;
        Ok(())
    }

    /// Store an analyst disposition. Returns `None` when the transaction is unknown.
    pub fn resolve(
        &self,
        transaction_id: &str,
        status: &str,
        resolved_at_unix_ms: u64,
    ) -> Result<Option<ScoreResponse>, String> {
        let guard = self
            .connection
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let existing: Option<String> = guard
            .query_row(
                "SELECT response_json FROM transactions WHERE transaction_id = ?1",
                params![transaction_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|error| format!("could not read transaction: {error}"))?;
        let Some(raw) = existing else {
            return Ok(None);
        };
        let mut response: ScoreResponse = serde_json::from_str(&raw)
            .map_err(|error| format!("stored score response is invalid: {error}"))?;
        response.status = status.to_string();
        response.resolved_at_unix_ms = Some(resolved_at_unix_ms);
        let response_json = serde_json::to_string(&response)
            .map_err(|error| format!("could not serialise score response: {error}"))?;
        guard
            .execute(
                "UPDATE transactions
                 SET status = ?1, resolved_at_unix_ms = ?2, response_json = ?3
                 WHERE transaction_id = ?4",
                params![
                    status,
                    resolved_at_unix_ms as i64,
                    response_json,
                    transaction_id
                ],
            )
            .map_err(|error| format!("could not resolve transaction: {error}"))?;
        Ok(Some(response))
    }

    /// Filterable, newest-first history with total count for pagination.
    pub fn list(&self, filter: &TransactionFilter) -> Result<(Vec<StoredTransaction>, u64), String> {
        let mut conditions: Vec<String> = Vec::new();
        let mut values: Vec<SqlValue> = Vec::new();
        if let Some(decision) = &filter.decision {
            conditions.push(format!("decision = ?{}", values.len() + 1));
            values.push(SqlValue::Text(decision.clone()));
        }
        if let Some(status) = &filter.status {
            conditions.push(format!("status = ?{}", values.len() + 1));
            values.push(SqlValue::Text(status.clone()));
        }
        let where_clause = if conditions.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", conditions.join(" AND "))
        };

        let guard = self
            .connection
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let total: i64 = guard
            .query_row(
                &format!("SELECT COUNT(*) FROM transactions{where_clause}"),
                params_from_iter(values.iter()),
                |row| row.get(0),
            )
            .map_err(|error| format!("could not count transactions: {error}"))?;

        let limit_index = values.len() + 1;
        let offset_index = values.len() + 2;
        let mut page_values = values;
        page_values.push(SqlValue::Integer(filter.limit));
        page_values.push(SqlValue::Integer(filter.offset));

        let mut statement = guard
            .prepare(&format!(
                "SELECT transaction_json, response_json FROM transactions{where_clause}
                 ORDER BY scored_at_unix_ms DESC, transaction_id ASC
                 LIMIT ?{limit_index} OFFSET ?{offset_index}"
            ))
            .map_err(|error| format!("could not prepare history query: {error}"))?;
        let rows = statement
            .query_map(params_from_iter(page_values.iter()), |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|error| format!("could not query history: {error}"))?;

        let mut items = Vec::new();
        for row in rows {
            let (transaction_json, response_json) =
                row.map_err(|error| format!("could not read history row: {error}"))?;
            let transaction: Transaction = serde_json::from_str(&transaction_json)
                .map_err(|error| format!("stored transaction is invalid: {error}"))?;
            let result: ScoreResponse = serde_json::from_str(&response_json)
                .map_err(|error| format!("stored score response is invalid: {error}"))?;
            items.push(StoredTransaction { transaction, result });
        }
        Ok((items, total.max(0) as u64))
    }

    /// Aggregate counters, live feedback KPIs and the newest score responses.
    pub fn stats(&self, recent_limit: usize) -> Result<StoreStats, String> {
        let guard = self
            .connection
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let mut totals = StoreStats {
            total: 0,
            approved: 0,
            review: 0,
            declined: 0,
            recent: Vec::new(),
            feedback: FeedbackStats::default(),
        };

        {
            let mut statement = guard
                .prepare("SELECT decision, status, COUNT(*) FROM transactions GROUP BY decision, status")
                .map_err(|error| format!("could not prepare stats query: {error}"))?;
            let rows = statement
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, i64>(2)?,
                    ))
                })
                .map_err(|error| format!("could not query stats: {error}"))?;
            for row in rows {
                let (decision, status, count) =
                    row.map_err(|error| format!("could not read stats row: {error}"))?;
                let count = count.max(0) as u64;
                totals.total += count;
                match decision.as_str() {
                    "APPROVE" => totals.approved += count,
                    "REVIEW" => totals.review += count,
                    "DECLINE" => totals.declined += count,
                    _ => {}
                }
                match status.as_str() {
                    STATUS_PENDING => totals.feedback.pending += count,
                    STATUS_APPROVED_BY_ANALYST => {
                        totals.feedback.approved_by_analyst += count
                    }
                    STATUS_CONFIRMED_FRAUD => totals.feedback.confirmed_fraud += count,
                    _ => {}
                }
            }
        }

        let resolved = totals.feedback.approved_by_analyst + totals.feedback.confirmed_fraud;
        totals.feedback.resolved = resolved;
        if resolved > 0 {
            totals.feedback.review_precision =
                Some(totals.feedback.confirmed_fraud as f64 / resolved as f64);
            totals.feedback.override_rate =
                Some(totals.feedback.approved_by_analyst as f64 / resolved as f64);
        }

        if recent_limit > 0 {
            let mut statement = guard
                .prepare(
                    "SELECT response_json FROM transactions
                     ORDER BY scored_at_unix_ms DESC, transaction_id ASC LIMIT ?1",
                )
                .map_err(|error| format!("could not prepare recent query: {error}"))?;
            let rows = statement
                .query_map(params![recent_limit as i64], |row| row.get::<_, String>(0))
                .map_err(|error| format!("could not query recent transactions: {error}"))?;
            for row in rows {
                let raw = row.map_err(|error| format!("could not read recent row: {error}"))?;
                let response: ScoreResponse = serde_json::from_str(&raw)
                    .map_err(|error| format!("stored score response is invalid: {error}"))?;
                totals.recent.push(response);
            }
        }

        Ok(totals)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use serde_json::Value;

    use super::*;
    use crate::features::TransactionInput;
    use crate::model::{Decision, Factor, Thresholds};

    fn sample_transaction(id: &str) -> Transaction {
        TransactionInput {
            transaction_id: Some(id.to_string()),
            account_id: Some("acct_store".to_string()),
            amount: 120.0,
            hour: 12,
            channel: "online".to_string(),
            home_country: "US".to_string(),
            merchant_country: "US".to_string(),
            account_age_days: 300,
            tx_count_24h: Some(1),
            avg_amount_30d: Some(80.0),
            distance_from_home_km: 4.0,
            new_device: false,
            failed_attempts_24h: Some(0),
            merchant_risk_score: 0.2,
            new_merchant: false,
            live_window: None,
            failed_attempt: None,
            customer: Some("Test Customer".to_string()),
            merchant: Some("Test Merchant".to_string()),
        }
        .validate()
        .expect("valid sample")
    }

    fn sample_response(id: &str, decision: Decision, risk: f64, scored_at: u64) -> ScoreResponse {
        ScoreResponse {
            transaction_id: id.to_string(),
            account_id: "acct_store".to_string(),
            customer: "Test Customer".to_string(),
            merchant: "Test Merchant".to_string(),
            risk_score: risk,
            decision,
            model_version: "test".to_string(),
            thresholds: Thresholds {
                review: 0.022,
                decline: 0.996,
            },
            top_factors: vec![Factor {
                feature: "log_amount".to_string(),
                label: "Log amount".to_string(),
                impact: 0.5,
                direction: "increases".to_string(),
            }],
            latency_us: 12,
            scored_at_unix_ms: scored_at,
            status: STATUS_PENDING.to_string(),
            resolved_at_unix_ms: None,
        }
    }

    fn save(store: &Persistence, id: &str, decision: Decision, risk: f64, scored_at: u64) {
        let transaction = sample_transaction(id);
        let response = sample_response(id, decision.clone(), risk, scored_at);
        store.save_score(&transaction, &response).expect("save");
    }

    #[test]
    fn saves_lists_filters_and_paginates() {
        let store = Persistence::in_memory().expect("store");
        save(&store, "tx-1", Decision::Approve, 0.001, 1_000);
        save(&store, "tx-2", Decision::Review, 0.4, 2_000);
        save(&store, "tx-3", Decision::Decline, 0.999, 3_000);
        save(&store, "tx-4", Decision::Review, 0.5, 4_000);

        let (all, total) = store
            .list(&TransactionFilter {
                limit: 20,
                ..Default::default()
            })
            .expect("list");
        assert_eq!(total, 4);
        assert_eq!(all.len(), 4);
        assert_eq!(all[0].result.transaction_id, "tx-4");
        assert_eq!(all[3].result.transaction_id, "tx-1");
        assert_eq!(all[0].transaction.customer.as_deref(), Some("Test Customer"));
        assert_eq!(all[0].result.status, STATUS_PENDING);

        let (reviews, review_total) = store
            .list(&TransactionFilter {
                decision: Some("REVIEW".to_string()),
                limit: 20,
                ..Default::default()
            })
            .expect("filter decision");
        assert_eq!(review_total, 2);
        assert_eq!(reviews.len(), 2);
        assert!(reviews
            .iter()
            .all(|item| item.result.decision == Decision::Review));

        let (page, page_total) = store
            .list(&TransactionFilter {
                limit: 2,
                offset: 1,
                ..Default::default()
            })
            .expect("page");
        assert_eq!(page_total, 4);
        assert_eq!(page.len(), 2);
        assert_eq!(page[0].result.transaction_id, "tx-3");
        assert_eq!(page[1].result.transaction_id, "tx-2");
    }

    #[test]
    fn resolution_updates_status_feedback_and_filters() {
        let store = Persistence::in_memory().expect("store");
        save(&store, "tx-approve", Decision::Approve, 0.01, 1_000);
        save(&store, "tx-review-a", Decision::Review, 0.4, 2_000);
        save(&store, "tx-review-b", Decision::Review, 0.6, 3_000);

        let resolved = store
            .resolve("tx-review-a", STATUS_APPROVED_BY_ANALYST, 5_000)
            .expect("resolve")
            .expect("exists");
        assert_eq!(resolved.status, STATUS_APPROVED_BY_ANALYST);
        assert_eq!(resolved.resolved_at_unix_ms, Some(5_000));
        assert_eq!(resolved.decision, Decision::Review);

        let resolved = store
            .resolve("tx-review-b", STATUS_CONFIRMED_FRAUD, 6_000)
            .expect("resolve")
            .expect("exists");
        assert_eq!(resolved.status, STATUS_CONFIRMED_FRAUD);

        assert!(store
            .resolve("tx-missing", STATUS_CONFIRMED_FRAUD, 7_000)
            .expect("resolve")
            .is_none());

        let stats = store.stats(8).expect("stats");
        assert_eq!(stats.total, 3);
        assert_eq!(stats.approved, 1);
        assert_eq!(stats.review, 2);
        assert_eq!(stats.declined, 0);
        assert_eq!(stats.feedback.pending, 1);
        assert_eq!(stats.feedback.resolved, 2);
        assert_eq!(stats.feedback.approved_by_analyst, 1);
        assert_eq!(stats.feedback.confirmed_fraud, 1);
        assert_eq!(stats.feedback.review_precision, Some(0.5));
        assert_eq!(stats.feedback.override_rate, Some(0.5));
        assert_eq!(stats.recent.len(), 3);
        assert_eq!(stats.recent[0].transaction_id, "tx-review-b");
        assert_eq!(stats.recent[0].status, STATUS_CONFIRMED_FRAUD);

        let (fraud, total) = store
            .list(&TransactionFilter {
                status: Some(STATUS_CONFIRMED_FRAUD.to_string()),
                limit: 20,
                ..Default::default()
            })
            .expect("filter status");
        assert_eq!(total, 1);
        assert_eq!(fraud.len(), 1);
        assert_eq!(fraud[0].result.transaction_id, "tx-review-b");

        let (resolved_only, _) = store
            .list(&TransactionFilter {
                decision: Some("REVIEW".to_string()),
                status: Some(STATUS_APPROVED_BY_ANALYST.to_string()),
                limit: 20,
                ..Default::default()
            })
            .expect("combined filter");
        assert_eq!(resolved_only.len(), 1);
        assert_eq!(resolved_only[0].result.transaction_id, "tx-review-a");
    }

    #[test]
    fn rescoring_a_transaction_replaces_the_row_and_resets_status() {
        let store = Persistence::in_memory().expect("store");
        save(&store, "tx-1", Decision::Review, 0.4, 1_000);
        store
            .resolve("tx-1", STATUS_CONFIRMED_FRAUD, 2_000)
            .expect("resolve")
            .expect("exists");

        save(&store, "tx-1", Decision::Decline, 0.99, 3_000);
        let stats = store.stats(8).expect("stats");
        assert_eq!(stats.total, 1);
        assert_eq!(stats.declined, 1);
        assert_eq!(stats.review, 0);
        assert_eq!(stats.feedback.pending, 1);
        assert_eq!(stats.feedback.resolved, 0);
        assert_eq!(stats.feedback.review_precision, None);
        assert_eq!(stats.recent[0].status, STATUS_PENDING);
        assert_eq!(stats.recent[0].resolved_at_unix_ms, None);
    }

    #[test]
    fn data_survives_closing_and_reopening_the_database_file() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let directory: PathBuf = std::env::temp_dir().join(format!(
            "aegis-store-test-{}-{unique}",
            std::process::id()
        ));
        let path = directory.join("aegis.db");

        {
            let store = Persistence::open(&path).expect("open file store");
            save(&store, "tx-persist", Decision::Review, 0.45, 1_000);
            store
                .resolve("tx-persist", STATUS_APPROVED_BY_ANALYST, 2_000)
                .expect("resolve")
                .expect("exists");
        }

        let reopened = Persistence::open(&path).expect("reopen file store");
        let (items, total) = reopened
            .list(&TransactionFilter {
                limit: 10,
                ..Default::default()
            })
            .expect("list after reopen");
        assert_eq!(total, 1);
        assert_eq!(items[0].result.transaction_id, "tx-persist");
        assert_eq!(items[0].result.status, STATUS_APPROVED_BY_ANALYST);
        assert_eq!(items[0].result.resolved_at_unix_ms, Some(2_000));
        let stats = reopened.stats(8).expect("stats after reopen");
        assert_eq!(stats.feedback.approved_by_analyst, 1);

        let _ = std::fs::remove_dir_all(&directory);
        // Keep the unused import check honest in case assertions change later.
        let _ = Value::Null;
    }
}
