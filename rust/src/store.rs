//! Postgres persistence for scored transactions and analyst dispositions.

use std::time::Duration;

use serde::Serialize;
use sqlx::postgres::{PgPool, PgPoolOptions};
use sqlx::{AssertSqlSafe, Row};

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
    pool: PgPool,
    #[cfg(test)]
    _test_lock: Option<tokio::sync::MutexGuard<'static, ()>>,
}

const CREATE_TRANSACTIONS: &str = "CREATE TABLE IF NOT EXISTS transactions (
    transaction_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    customer TEXT NOT NULL,
    merchant TEXT NOT NULL,
    amount DOUBLE PRECISION NOT NULL,
    decision TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    risk_score DOUBLE PRECISION NOT NULL,
    scored_at_unix_ms BIGINT NOT NULL,
    resolved_at_unix_ms BIGINT,
    transaction_json TEXT NOT NULL,
    response_json TEXT NOT NULL
)";

impl Persistence {
    /// Connect to Postgres using `DATABASE_URL` and create the schema if needed.
    pub async fn open(database_url: &str) -> Result<Self, String> {
        let pool = PgPoolOptions::new()
            .max_connections(5)
            .acquire_timeout(Duration::from_secs(15))
            .connect(database_url)
            .await
            .map_err(|error| format!("could not connect to Postgres: {error}"))?;
        Self::from_pool(pool).await
    }

    async fn from_pool(pool: PgPool) -> Result<Self, String> {
        for statement in [
            CREATE_TRANSACTIONS,
            "CREATE INDEX IF NOT EXISTS idx_transactions_scored_at
                 ON transactions (scored_at_unix_ms DESC)",
            "CREATE INDEX IF NOT EXISTS idx_transactions_decision
                 ON transactions (decision)",
            "CREATE INDEX IF NOT EXISTS idx_transactions_status
                 ON transactions (status)",
        ] {
            sqlx::query(statement)
                .execute(&pool)
                .await
                .map_err(|error| format!("could not initialise database schema: {error}"))?;
        }
        Ok(Self {
            pool,
            #[cfg(test)]
            _test_lock: None,
        })
    }

    /// Isolated Postgres schema for tests. Requires `TEST_DATABASE_URL` (a
    /// separate test database or Neon branch); tests run one at a time and
    /// refuse to use the production database.
    #[cfg(test)]
    pub async fn in_memory() -> Result<Self, String> {
        use std::sync::LazyLock;

        static TEST_LOCK: LazyLock<tokio::sync::Mutex<()>> =
            LazyLock::new(|| tokio::sync::Mutex::new(()));
        let guard = TEST_LOCK.lock().await;
        let database_url = test_database_url()?;

        let admin = PgPoolOptions::new()
            .max_connections(1)
            .acquire_timeout(Duration::from_secs(15))
            .connect(&database_url)
            .await
            .map_err(|error| format!("could not connect to Postgres for tests: {error}"))?;
        sqlx::query(AssertSqlSafe(format!(
            "CREATE SCHEMA IF NOT EXISTS {}",
            TEST_SCHEMA
        )))
        .execute(&admin)
        .await
        .map_err(|error| format!("could not create test schema: {error}"))?;
        admin.close().await;

        let pool = test_pool(&database_url).await?;
        let store = Self::from_pool(pool).await?;
        sqlx::query("TRUNCATE TABLE transactions")
            .execute(&store.pool)
            .await
            .map_err(|error| format!("could not reset test table: {error}"))?;
        Ok(Self {
            pool: store.pool,
            _test_lock: Some(guard),
        })
    }

    #[cfg(test)]
    async fn reconnect(&mut self) -> Result<(), String> {
        let database_url = test_database_url()?;
        self.pool.close().await;
        self.pool = test_pool(&database_url).await?;
        Ok(())
    }

    /// Insert a new score, or replace an earlier score for the same transaction.
    /// A new score resets the analyst disposition to `PENDING`.
    pub async fn save_score(
        &self,
        transaction: &Transaction,
        response: &ScoreResponse,
    ) -> Result<(), String> {
        let transaction_json = serde_json::to_string(transaction)
            .map_err(|error| format!("could not serialise transaction: {error}"))?;
        let response_json = serde_json::to_string(response)
            .map_err(|error| format!("could not serialise score response: {error}"))?;
        sqlx::query(
            "INSERT INTO transactions (
                 transaction_id, account_id, customer, merchant, amount, decision,
                 status, risk_score, scored_at_unix_ms, resolved_at_unix_ms,
                 transaction_json, response_json
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
             ON CONFLICT (transaction_id) DO UPDATE SET
                 account_id = EXCLUDED.account_id,
                 customer = EXCLUDED.customer,
                 merchant = EXCLUDED.merchant,
                 amount = EXCLUDED.amount,
                 decision = EXCLUDED.decision,
                 status = EXCLUDED.status,
                 risk_score = EXCLUDED.risk_score,
                 scored_at_unix_ms = EXCLUDED.scored_at_unix_ms,
                 resolved_at_unix_ms = EXCLUDED.resolved_at_unix_ms,
                 transaction_json = EXCLUDED.transaction_json,
                 response_json = EXCLUDED.response_json",
        )
        .bind(&response.transaction_id)
        .bind(&response.account_id)
        .bind(&response.customer)
        .bind(&response.merchant)
        .bind(transaction.amount)
        .bind(response.decision.as_str())
        .bind(STATUS_PENDING)
        .bind(response.risk_score)
        .bind(response.scored_at_unix_ms as i64)
        .bind(None::<i64>)
        .bind(transaction_json)
        .bind(response_json)
        .execute(&self.pool)
        .await
        .map_err(|error| format!("could not store transaction: {error}"))?;
        Ok(())
    }

    /// Store an analyst disposition. Returns `None` when the transaction is unknown.
    pub async fn resolve(
        &self,
        transaction_id: &str,
        status: &str,
        resolved_at_unix_ms: u64,
    ) -> Result<Option<ScoreResponse>, String> {
        let existing: Option<String> = sqlx::query_scalar(
            "SELECT response_json FROM transactions WHERE transaction_id = $1",
        )
        .bind(transaction_id)
        .fetch_optional(&self.pool)
        .await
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
        sqlx::query(
            "UPDATE transactions
             SET status = $1, resolved_at_unix_ms = $2, response_json = $3
             WHERE transaction_id = $4",
        )
        .bind(status)
        .bind(resolved_at_unix_ms as i64)
        .bind(response_json)
        .bind(transaction_id)
        .execute(&self.pool)
        .await
        .map_err(|error| format!("could not resolve transaction: {error}"))?;
        Ok(Some(response))
    }

    /// Filterable, newest-first history with total count for pagination.
    pub async fn list(
        &self,
        filter: &TransactionFilter,
    ) -> Result<(Vec<StoredTransaction>, u64), String> {
        let mut conditions: Vec<String> = Vec::new();
        let mut values: Vec<String> = Vec::new();
        if let Some(decision) = &filter.decision {
            conditions.push(format!("decision = ${}", values.len() + 1));
            values.push(decision.clone());
        }
        if let Some(status) = &filter.status {
            conditions.push(format!("status = ${}", values.len() + 1));
            values.push(status.clone());
        }
        let where_clause = if conditions.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", conditions.join(" AND "))
        };

        let mut count_query = sqlx::query_scalar::<_, i64>(AssertSqlSafe(format!(
            "SELECT COUNT(*) FROM transactions{where_clause}"
        )));
        for value in &values {
            count_query = count_query.bind(value);
        }
        let total: i64 = count_query
            .fetch_one(&self.pool)
            .await
            .map_err(|error| format!("could not count transactions: {error}"))?;

        let limit_index = values.len() + 1;
        let offset_index = values.len() + 2;
        let sql = format!(
            "SELECT transaction_json, response_json FROM transactions{where_clause}
             ORDER BY scored_at_unix_ms DESC, transaction_id ASC
             LIMIT ${limit_index} OFFSET ${offset_index}"
        );
        let mut query = sqlx::query(AssertSqlSafe(sql));
        for value in &values {
            query = query.bind(value);
        }
        let rows = query
            .bind(filter.limit)
            .bind(filter.offset)
            .fetch_all(&self.pool)
            .await
            .map_err(|error| format!("could not query history: {error}"))?;

        let mut items = Vec::new();
        for row in &rows {
            let transaction_json: String = row
                .try_get(0)
                .map_err(|error| format!("could not read history row: {error}"))?;
            let response_json: String = row
                .try_get(1)
                .map_err(|error| format!("could not read history row: {error}"))?;
            let transaction: Transaction = serde_json::from_str(&transaction_json)
                .map_err(|error| format!("stored transaction is invalid: {error}"))?;
            let result: ScoreResponse = serde_json::from_str(&response_json)
                .map_err(|error| format!("stored score response is invalid: {error}"))?;
            items.push(StoredTransaction { transaction, result });
        }
        Ok((items, total.max(0) as u64))
    }

    /// Aggregate counters, live feedback KPIs and the newest score responses.
    pub async fn stats(&self, recent_limit: usize) -> Result<StoreStats, String> {
        let mut totals = StoreStats {
            total: 0,
            approved: 0,
            review: 0,
            declined: 0,
            recent: Vec::new(),
            feedback: FeedbackStats::default(),
        };

        let rows = sqlx::query(
            "SELECT decision, status, COUNT(*) FROM transactions GROUP BY decision, status",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(|error| format!("could not query stats: {error}"))?;
        for row in &rows {
            let decision: String = row
                .try_get(0)
                .map_err(|error| format!("could not read stats row: {error}"))?;
            let status: String = row
                .try_get(1)
                .map_err(|error| format!("could not read stats row: {error}"))?;
            let count: i64 = row
                .try_get(2)
                .map_err(|error| format!("could not read stats row: {error}"))?;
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
                STATUS_APPROVED_BY_ANALYST => totals.feedback.approved_by_analyst += count,
                STATUS_CONFIRMED_FRAUD => totals.feedback.confirmed_fraud += count,
                _ => {}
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
            let recent = sqlx::query_scalar::<_, String>(
                "SELECT response_json FROM transactions
                 ORDER BY scored_at_unix_ms DESC, transaction_id ASC LIMIT $1",
            )
            .bind(recent_limit as i64)
            .fetch_all(&self.pool)
            .await
            .map_err(|error| format!("could not query recent transactions: {error}"))?;
            for raw in recent {
                let response: ScoreResponse = serde_json::from_str(&raw)
                    .map_err(|error| format!("stored score response is invalid: {error}"))?;
                totals.recent.push(response);
            }
        }

        Ok(totals)
    }
}

#[cfg(test)]
const TEST_SCHEMA: &str = "aegis_test";

#[cfg(test)]
fn connection_target(database_url: &str) -> Option<(String, u16, String)> {
    let rest = database_url
        .trim()
        .strip_prefix("postgres://")
        .or_else(|| database_url.trim().strip_prefix("postgresql://"))?;
    let (authority, rest) = rest.split_once('/')?;
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let (host, port) = match host_port.rsplit_once(':') {
        Some((host, port)) => (host.to_string(), port.parse::<u16>().ok()),
        None => (host_port.to_string(), None),
    };
    let database = rest.split(['?', '/']).next().unwrap_or("").to_string();
    Some((host.to_ascii_lowercase(), port.unwrap_or(5432), database))
}

#[cfg(test)]
fn test_database_url() -> Result<String, String> {
    let test_url = std::env::var("TEST_DATABASE_URL")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| {
            "TEST_DATABASE_URL must be set to a separate test database or Neon branch (do not use DATABASE_URL)"
                .to_string()
        })?;
    let test_target = connection_target(&test_url);
    for name in ["DATABASE_URL", "DATABASE_URL_UNPOOLED"] {
        if let Ok(production_url) = std::env::var(name) {
            let same_target = test_target.is_some()
                && connection_target(&production_url) == test_target;
            if production_url.trim() == test_url.trim() || same_target {
                return Err(format!(
                    "TEST_DATABASE_URL points at the production database in {name}. Use a separate test database or Neon branch."
                ));
            }
        }
    }
    Ok(test_url)
}

#[cfg(test)]
async fn test_pool(database_url: &str) -> Result<PgPool, String> {
    use sqlx::postgres::PgConnectOptions;

    let options = database_url
        .parse::<PgConnectOptions>()
        .map_err(|error| format!("invalid TEST_DATABASE_URL: {error}"))?
        .options([("search_path", TEST_SCHEMA)]);
    PgPoolOptions::new()
        .max_connections(2)
        .acquire_timeout(Duration::from_secs(15))
        .connect_with(options)
        .await
        .map_err(|error| format!("could not connect to the test schema: {error}"))
}

#[cfg(test)]
mod tests {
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

    async fn save(store: &Persistence, id: &str, decision: Decision, risk: f64, scored_at: u64) {
        let transaction = sample_transaction(id);
        let response = sample_response(id, decision, risk, scored_at);
        store.save_score(&transaction, &response).await.expect("save");
    }

    #[tokio::test]
    async fn saves_lists_filters_and_paginates() {
        let store = Persistence::in_memory().await.expect("store");
        save(&store, "tx-1", Decision::Approve, 0.001, 1_000).await;
        save(&store, "tx-2", Decision::Review, 0.4, 2_000).await;
        save(&store, "tx-3", Decision::Decline, 0.999, 3_000).await;
        save(&store, "tx-4", Decision::Review, 0.5, 4_000).await;

        let (all, total) = store
            .list(&TransactionFilter {
                limit: 20,
                ..Default::default()
            })
            .await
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
            .await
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
            .await
            .expect("page");
        assert_eq!(page_total, 4);
        assert_eq!(page.len(), 2);
        assert_eq!(page[0].result.transaction_id, "tx-3");
        assert_eq!(page[1].result.transaction_id, "tx-2");
    }

    #[tokio::test]
    async fn resolution_updates_status_feedback_and_filters() {
        let store = Persistence::in_memory().await.expect("store");
        save(&store, "tx-approve", Decision::Approve, 0.01, 1_000).await;
        save(&store, "tx-review-a", Decision::Review, 0.4, 2_000).await;
        save(&store, "tx-review-b", Decision::Review, 0.6, 3_000).await;

        let resolved = store
            .resolve("tx-review-a", STATUS_APPROVED_BY_ANALYST, 5_000)
            .await
            .expect("resolve")
            .expect("exists");
        assert_eq!(resolved.status, STATUS_APPROVED_BY_ANALYST);
        assert_eq!(resolved.resolved_at_unix_ms, Some(5_000));
        assert_eq!(resolved.decision, Decision::Review);

        let resolved = store
            .resolve("tx-review-b", STATUS_CONFIRMED_FRAUD, 6_000)
            .await
            .expect("resolve")
            .expect("exists");
        assert_eq!(resolved.status, STATUS_CONFIRMED_FRAUD);

        assert!(store
            .resolve("tx-missing", STATUS_CONFIRMED_FRAUD, 7_000)
            .await
            .expect("resolve")
            .is_none());

        let stats = store.stats(8).await.expect("stats");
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
            .await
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
            .await
            .expect("combined filter");
        assert_eq!(resolved_only.len(), 1);
        assert_eq!(resolved_only[0].result.transaction_id, "tx-review-a");
    }

    #[tokio::test]
    async fn rescoring_a_transaction_replaces_the_row_and_resets_status() {
        let store = Persistence::in_memory().await.expect("store");
        save(&store, "tx-1", Decision::Review, 0.4, 1_000).await;
        store
            .resolve("tx-1", STATUS_CONFIRMED_FRAUD, 2_000)
            .await
            .expect("resolve")
            .expect("exists");

        save(&store, "tx-1", Decision::Decline, 0.99, 3_000).await;
        let stats = store.stats(8).await.expect("stats");
        assert_eq!(stats.total, 1);
        assert_eq!(stats.declined, 1);
        assert_eq!(stats.review, 0);
        assert_eq!(stats.feedback.pending, 1);
        assert_eq!(stats.feedback.resolved, 0);
        assert_eq!(stats.feedback.review_precision, None);
        assert_eq!(stats.recent[0].status, STATUS_PENDING);
        assert_eq!(stats.recent[0].resolved_at_unix_ms, None);
    }

    #[tokio::test]
    async fn data_survives_closing_and_reopening_the_database() {
        let mut store = Persistence::in_memory().await.expect("store");
        save(&store, "tx-persist", Decision::Review, 0.45, 1_000).await;
        store
            .resolve("tx-persist", STATUS_APPROVED_BY_ANALYST, 2_000)
            .await
            .expect("resolve")
            .expect("exists");

        store.reconnect().await.expect("reconnect");

        let (items, total) = store
            .list(&TransactionFilter {
                limit: 10,
                ..Default::default()
            })
            .await
            .expect("list after reconnect");
        assert_eq!(total, 1);
        assert_eq!(items[0].result.transaction_id, "tx-persist");
        assert_eq!(items[0].result.status, STATUS_APPROVED_BY_ANALYST);
        assert_eq!(items[0].result.resolved_at_unix_ms, Some(2_000));
        let stats = store.stats(8).await.expect("stats after reconnect");
        assert_eq!(stats.feedback.approved_by_analyst, 1);
    }
}
