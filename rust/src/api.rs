//! HTTP routes, request handlers, streaming, simulator control and state.

use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::broadcast;
use tower::ServiceExt;
use tower_http::services::{ServeDir, ServeFile};
use tower_http::trace::TraceLayer;

use crate::demo::DemoCase;
use crate::features::{featurize, TransactionInput, FEATURE_LABELS, FEATURE_NAMES};
use crate::model::{Decision, Factor, Model, Thresholds};
use crate::simulator;
use crate::store::{
    FeedbackStats, Persistence, StoredTransaction, TransactionFilter, ALL_DECISIONS, ALL_STATUSES,
    RESOLUTION_STATUSES, STATUS_PENDING,
};
use crate::window::VelocityEngine;

const RECENT_LIMIT: usize = 8;
const DEFAULT_TRANSACTION_LIMIT: i64 = 20;
const MAX_TRANSACTION_LIMIT: i64 = 100;
const STREAM_BUFFER: usize = 256;
const DEFAULT_SIM_INTERVAL_MS: u64 = 900;
const MIN_SIM_INTERVAL_MS: u64 = 50;
const MAX_SIM_INTERVAL_MS: u64 = 10_000;
const DEFAULT_BURST_COUNT: u64 = 8;
const MAX_BURST_COUNT: u64 = 50;

#[derive(Debug, Default)]
pub struct SimulatorControl {
    running: AtomicBool,
    generation: AtomicU64,
    burst_counter: AtomicU64,
}

impl SimulatorControl {
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }
}

#[derive(Clone)]
pub struct AppState {
    model: Arc<Model>,
    demo_cases: Arc<Vec<DemoCase>>,
    store: Arc<Persistence>,
    windows: Arc<VelocityEngine>,
    events: broadcast::Sender<ScoreResponse>,
    simulator: Arc<SimulatorControl>,
    next_id: Arc<AtomicU64>,
    static_dir: Arc<PathBuf>,
}

impl AppState {
    pub fn new(
        model: Arc<Model>,
        demo_cases: Vec<DemoCase>,
        store: Arc<Persistence>,
        static_dir: PathBuf,
    ) -> Self {
        let (events, _) = broadcast::channel(STREAM_BUFFER);
        Self {
            model,
            demo_cases: Arc::new(demo_cases),
            store,
            windows: Arc::new(VelocityEngine::new()),
            events,
            simulator: Arc::new(SimulatorControl::default()),
            next_id: Arc::new(AtomicU64::new(0)),
            static_dir: Arc::new(static_dir),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreResponse {
    pub transaction_id: String,
    pub account_id: String,
    pub customer: String,
    pub merchant: String,
    pub risk_score: f64,
    pub decision: Decision,
    pub model_version: String,
    pub thresholds: Thresholds,
    pub top_factors: Vec<Factor>,
    pub latency_us: u64,
    pub scored_at_unix_ms: u64,
    pub status: String,
    pub resolved_at_unix_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
struct StatsSnapshot {
    total: u64,
    approved: u64,
    review: u64,
    declined: u64,
    recent: Vec<ScoreResponse>,
    feedback: FeedbackStats,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    service: &'static str,
    model_version: String,
    feature_count: usize,
    simulator_running: bool,
}

#[derive(Debug, Serialize)]
struct FeatureInfo {
    name: &'static str,
    label: &'static str,
}

#[derive(Debug, Serialize)]
struct ModelInfo {
    model_version: String,
    model_type: String,
    activation: String,
    trained_at: String,
    schema_version: u32,
    feature_count: usize,
    features: Vec<FeatureInfo>,
    thresholds: Thresholds,
    metrics: Value,
    training: Value,
}

#[derive(Debug, Serialize)]
struct TransactionListResponse {
    items: Vec<StoredTransaction>,
    total: u64,
    limit: i64,
    offset: i64,
}

#[derive(Debug, Deserialize)]
struct TransactionQuery {
    decision: Option<String>,
    status: Option<String>,
    limit: Option<i64>,
    offset: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct SimulateRequest {
    action: String,
    #[serde(default)]
    interval_ms: Option<u64>,
    #[serde(default)]
    count: Option<u64>,
}

#[derive(Debug, Serialize)]
struct SimulateResponse {
    action: String,
    running: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    scored: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    approved: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    review: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    declined: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    interval_ms: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ResolveRequest {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    resolution: Option<String>,
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, message)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "error": self.message }))).into_response()
    }
}

/// Build the API and static dashboard router.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/api/health", get(health))
        .route("/api/model", get(model_info))
        .route("/api/demo-cases", get(demo_cases))
        .route("/api/stats", get(stats))
        .route("/api/score", post(score_transaction))
        .route("/api/transactions", get(list_transactions))
        .route("/api/transactions/{id}/resolve", post(resolve_transaction))
        .route("/api/stream", get(stream_transactions))
        .route("/api/simulate", post(simulate))
        .route("/api/simulator", get(simulator_status))
        .route("/api", any(api_not_found))
        .route("/api/{*rest}", any(api_not_found))
        .fallback(static_handler)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        service: "aegis",
        model_version: state.model.model_version.clone(),
        feature_count: FEATURE_NAMES.len(),
        simulator_running: state.simulator.is_running(),
    })
}

async fn model_info(State(state): State<AppState>) -> Json<ModelInfo> {
    let model = &state.model;
    let features = FEATURE_NAMES
        .iter()
        .zip(FEATURE_LABELS)
        .map(|(name, label)| FeatureInfo { name, label })
        .collect();

    Json(ModelInfo {
        model_version: model.model_version.clone(),
        model_type: model.model_type.clone(),
        activation: model.activation.clone(),
        trained_at: model.trained_at.clone(),
        schema_version: model.schema_version,
        feature_count: FEATURE_NAMES.len(),
        features,
        thresholds: model.thresholds.clone(),
        metrics: model.metrics.clone(),
        training: model.training.clone(),
    })
}

async fn demo_cases(State(state): State<AppState>) -> Json<Vec<DemoCase>> {
    Json(state.demo_cases.as_ref().clone())
}

async fn stats(State(state): State<AppState>) -> Result<Json<StatsSnapshot>, ApiError> {
    let stored = state
        .store
        .stats(RECENT_LIMIT)
        .await
        .map_err(|error| ApiError::internal(format!("could not read stats: {error}")))?;
    Ok(Json(StatsSnapshot {
        total: stored.total,
        approved: stored.approved,
        review: stored.review,
        declined: stored.declined,
        recent: stored.recent,
        feedback: stored.feedback,
    }))
}

async fn score_transaction(
    State(state): State<AppState>,
    payload: Result<Json<TransactionInput>, JsonRejection>,
) -> Result<Json<ScoreResponse>, ApiError> {
    let Json(input) = payload.map_err(|rejection| {
        ApiError::bad_request(format!("invalid transaction payload: {}", rejection.body_text()))
    })?;
    Ok(Json(score_and_store(&state, input).await?))
}

/// Validate, enrich from the velocity window, score, persist and broadcast.
async fn score_and_store(state: &AppState, input: TransactionInput) -> Result<ScoreResponse, ApiError> {
    let account_id = TransactionInput::normalise_account_id(input.account_id.as_deref());
    let now_ms = now_unix_ms();
    let snapshot = state.windows.snapshot(&account_id, now_ms);
    let mut transaction = input.resolve(Some(snapshot)).map_err(ApiError::bad_request)?;

    let transaction_id = match transaction.transaction_id.take() {
        Some(id) => id,
        None => {
            let sequence = state.next_id.fetch_add(1, Ordering::Relaxed);
            format!("txn_{}_{}", now_ms, sequence)
        }
    };
    transaction.transaction_id = Some(transaction_id.clone());

    let features = featurize(&transaction);
    let started = Instant::now();
    let score = state.model.score(&features);
    let latency_us = started.elapsed().as_micros() as u64;

    let response = ScoreResponse {
        transaction_id,
        account_id: transaction.account_id.clone(),
        customer: transaction
            .customer
            .clone()
            .unwrap_or_else(|| "Guest cardholder".to_string()),
        merchant: transaction
            .merchant
            .clone()
            .unwrap_or_else(|| "Unknown merchant".to_string()),
        risk_score: score.probability,
        decision: score.decision,
        model_version: state.model.model_version.clone(),
        thresholds: state.model.thresholds.clone(),
        top_factors: score.factors,
        latency_us,
        scored_at_unix_ms: now_ms,
        status: STATUS_PENDING.to_string(),
        resolved_at_unix_ms: None,
    };

    state.windows.record(
        &transaction.account_id,
        transaction.amount,
        transaction.failed_attempt,
        now_ms,
    );
    state
        .store
        .save_score(&transaction, &response)
        .await
        .map_err(|error| ApiError::internal(format!("could not persist score: {error}")))?;
    let _ = state.events.send(response.clone());
    Ok(response)
}

async fn list_transactions(
    State(state): State<AppState>,
    Query(query): Query<TransactionQuery>,
) -> Result<Json<TransactionListResponse>, ApiError> {
    let decision = match query
        .decision
        .as_deref()
        .map(|value| value.trim().to_ascii_uppercase())
        .filter(|value| !value.is_empty())
    {
        None => None,
        Some(value) if ALL_DECISIONS.contains(&value.as_str()) => Some(value),
        Some(value) => {
            return Err(ApiError::bad_request(format!(
                "decision must be one of: {} (got '{value}')",
                ALL_DECISIONS.join(", ")
            )))
        }
    };
    let status = match query
        .status
        .as_deref()
        .map(|value| value.trim().to_ascii_uppercase())
        .filter(|value| !value.is_empty())
    {
        None => None,
        Some(value) if ALL_STATUSES.contains(&value.as_str()) => Some(value),
        Some(value) => {
            return Err(ApiError::bad_request(format!(
                "status must be one of: {} (got '{value}')",
                ALL_STATUSES.join(", ")
            )))
        }
    };
    let limit = query.limit.unwrap_or(DEFAULT_TRANSACTION_LIMIT);
    if !(1..=MAX_TRANSACTION_LIMIT).contains(&limit) {
        return Err(ApiError::bad_request(format!(
            "limit must be between 1 and {MAX_TRANSACTION_LIMIT}"
        )));
    }
    let offset = query.offset.unwrap_or(0);
    if offset < 0 {
        return Err(ApiError::bad_request("offset must be 0 or more"));
    }

    let (items, total) = state
        .store
        .list(&TransactionFilter {
            decision,
            status,
            limit,
            offset,
        })
        .await
        .map_err(|error| ApiError::internal(format!("could not read transactions: {error}")))?;

    Ok(Json(TransactionListResponse {
        items,
        total,
        limit,
        offset,
    }))
}

async fn resolve_transaction(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    payload: Result<Json<ResolveRequest>, JsonRejection>,
) -> Result<Json<ScoreResponse>, ApiError> {
    let Json(request) = payload.map_err(|rejection| {
        ApiError::bad_request(format!("invalid resolution payload: {}", rejection.body_text()))
    })?;
    let raw = request.status.or(request.resolution).unwrap_or_default();
    let status = raw.trim().to_ascii_uppercase();
    if !RESOLUTION_STATUSES.contains(&status.as_str()) {
        return Err(ApiError::bad_request(format!(
            "status must be one of: {}",
            RESOLUTION_STATUSES.join(", ")
        )));
    }
    let id = id.trim();
    if id.is_empty() {
        return Err(ApiError::bad_request("transaction id is required"));
    }

    let resolved_at = now_unix_ms();
    match state
        .store
        .resolve(id, &status, resolved_at)
        .await
        .map_err(|error| ApiError::internal(format!("could not resolve transaction: {error}")))
        ?
    {
        Some(response) => Ok(Json(response)),
        None => Err(ApiError::not_found(format!(
            "transaction '{id}' was not found"
        ))),
    }
}

async fn stream_transactions(
    State(state): State<AppState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let receiver = state.events.subscribe();
    let stream = stream::unfold(receiver, |mut receiver| async move {
        loop {
            match receiver.recv().await {
                Ok(response) => {
                    let event = Event::default()
                        .event("transaction")
                        .json_data(&response)
                        .unwrap_or_else(|_| Event::default().comment("serialisation error"));
                    return Some((Ok(event), receiver));
                }
                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                    tracing::debug!("SSE client lagged, skipped {skipped} events");
                    continue;
                }
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn simulator_status(State(state): State<AppState>) -> Json<Value> {
    Json(json!({ "running": state.simulator.is_running() }))
}

async fn simulate(
    State(state): State<AppState>,
    payload: Result<Json<SimulateRequest>, JsonRejection>,
) -> Result<Json<SimulateResponse>, ApiError> {
    let Json(request) = payload.map_err(|rejection| {
        ApiError::bad_request(format!("invalid simulator payload: {}", rejection.body_text()))
    })?;
    let action = request.action.trim().to_ascii_lowercase();

    match action.as_str() {
        "start" => {
            let interval_ms = request
                .interval_ms
                .unwrap_or(DEFAULT_SIM_INTERVAL_MS)
                .clamp(MIN_SIM_INTERVAL_MS, MAX_SIM_INTERVAL_MS);
            if state.simulator.running.swap(true, Ordering::SeqCst) {
                return Ok(Json(SimulateResponse {
                    action,
                    running: true,
                    scored: None,
                    approved: None,
                    review: None,
                    declined: None,
                    interval_ms: Some(interval_ms),
                }));
            }
            let generation = state.simulator.generation.fetch_add(1, Ordering::SeqCst) + 1;
            let seed = now_unix_ms() ^ generation;
            let task_state = state.clone();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_millis(interval_ms));
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                let mut sequence = 0u64;
                loop {
                    ticker.tick().await;
                    if !task_state.simulator.running.load(Ordering::SeqCst)
                        || task_state.simulator.generation.load(Ordering::SeqCst) != generation
                    {
                        break;
                    }
                    let input = simulator::transaction_at(sequence, seed);
                    sequence += 1;
                    if let Err(error) = score_and_store(&task_state, input).await {
                        tracing::warn!("simulator scoring error: {}", error.message);
                    }
                }
            });
            Ok(Json(SimulateResponse {
                action,
                running: true,
                scored: None,
                approved: None,
                review: None,
                declined: None,
                interval_ms: Some(interval_ms),
            }))
        }
        "stop" => {
            state.simulator.running.store(false, Ordering::SeqCst);
            state.simulator.generation.fetch_add(1, Ordering::SeqCst);
            Ok(Json(SimulateResponse {
                action,
                running: false,
                scored: None,
                approved: None,
                review: None,
                declined: None,
                interval_ms: None,
            }))
        }
        "burst" => {
            let count = request
                .count
                .unwrap_or(DEFAULT_BURST_COUNT)
                .clamp(1, MAX_BURST_COUNT);
            let burst_index = state.simulator.burst_counter.fetch_add(1, Ordering::SeqCst);
            let start = simulator::burst_start(burst_index);
            let seed = now_unix_ms() ^ burst_index;
            let (mut approved, mut review, mut declined) = (0u64, 0u64, 0u64);
            for offset in 0..count {
                let input = simulator::transaction_at(start + offset, seed);
                let response = score_and_store(&state, input).await?;
                match response.decision {
                    Decision::Approve => approved += 1,
                    Decision::Review => review += 1,
                    Decision::Decline => declined += 1,
                }
            }
            Ok(Json(SimulateResponse {
                action,
                running: state.simulator.is_running(),
                scored: Some(count),
                approved: Some(approved),
                review: Some(review),
                declined: Some(declined),
                interval_ms: None,
            }))
        }
        other => Err(ApiError::bad_request(format!(
            "action must be one of: start, stop, burst (got '{other}')"
        ))),
    }
}

async fn api_not_found() -> ApiError {
    ApiError::not_found("API route not found")
}

fn is_asset_path(path: &str) -> bool {
    path.starts_with("/styles/")
        || path.starts_with("/fonts/")
        || path.ends_with(".js")
        || path.ends_with(".css")
        || path.ends_with(".woff2")
}

/// Serve static files and the dashboard shell. Missing asset paths return a
/// real `404`; extension-less client routes receive `index.html`.
async fn static_handler(State(state): State<AppState>, request: Request) -> Response {
    let path = request.uri().path().to_string();
    if path.starts_with("/api") {
        return api_not_found().await.into_response();
    }

    if is_asset_path(&path) {
        return static_asset_response(state.static_dir.as_ref(), request).await;
    }

    let last_segment = path.rsplit('/').next().unwrap_or("");
    if !last_segment.contains('.') {
        let index_file = state.static_dir.join("index.html");
        return match ServeFile::new(index_file).oneshot(request).await {
            Ok(response) => response.map(Body::new),
            Err(error) => ApiError::internal(format!("could not read dashboard: {error}")).into_response(),
        };
    }

    static_asset_response(state.static_dir.as_ref(), request).await
}

async fn static_asset_response(static_dir: &Path, request: Request) -> Response {
    match ServeDir::new(static_dir).oneshot(request).await {
        Ok(response) if response.status() == StatusCode::NOT_FOUND => {
            ApiError::not_found("static asset not found").into_response()
        }
        Ok(response) => response.map(Body::new),
        Err(error) => ApiError::internal(format!("static asset error: {error}")).into_response(),
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use axum::body::Body as TestBody;
    use axum::http::{HeaderMap, Method, Request as HttpRequest};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use crate::features::Transaction;
    use crate::model::Factor;

    fn models_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("models")
    }

    fn static_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("static")
    }

    async fn test_state() -> AppState {
        let raw = std::fs::read_to_string(models_dir().join("fraud_model.json"))
            .expect("models/fraud_model.json exists (run make train)");
        let model: Model = serde_json::from_str(&raw).expect("valid model JSON");
        model.validate().expect("valid model artifact");
        let store = Persistence::in_memory().await.expect("test store");
        AppState::new(
            Arc::new(model),
            crate::demo::demo_cases(),
            Arc::new(store),
            static_dir(),
        )
    }

    async fn test_app() -> (AppState, Router) {
        let state = test_state().await;
        let app = router(state.clone());
        (state, app)
    }

    async fn send(
        app: &Router,
        method: Method,
        uri: &str,
        body: Option<Value>,
    ) -> (StatusCode, HeaderMap, Vec<u8>) {
        let mut builder = HttpRequest::builder().method(method).uri(uri);
        if body.is_some() {
            builder = builder.header("content-type", "application/json");
        }
        let request = builder
            .body(body.map(|value| TestBody::from(value.to_string())).unwrap_or_else(TestBody::empty))
            .expect("request");
        let response = app.clone().oneshot(request).await.expect("router response");
        let status = response.status();
        let headers = response.headers().clone();
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes()
            .to_vec();
        (status, headers, bytes)
    }

    fn json_body(bytes: &[u8]) -> Value {
        serde_json::from_slice(bytes).expect("JSON response")
    }

    fn card_testing_payload(transaction_id: Option<&str>, account_id: &str) -> Value {
        let mut payload = json!({
            "account_id": account_id,
            "amount": 2.99,
            "hour": 1,
            "channel": "online",
            "home_country": "GB",
            "merchant_country": "US",
            "account_age_days": 21,
            "distance_from_home_km": 180.0,
            "new_device": true,
            "merchant_risk_score": 0.61,
            "new_merchant": true,
            "live_window": true,
            "failed_attempt": true,
            "customer": "Unverified cardholder",
            "merchant": "Nova Digital"
        });
        if let Some(id) = transaction_id {
            payload["transaction_id"] = json!(id);
        }
        payload
    }

    fn manual_payload(transaction_id: &str, amount: f64, hour: i64, channel: &str) -> Value {
        json!({
            "transaction_id": transaction_id,
            "amount": amount,
            "hour": hour,
            "channel": channel,
            "home_country": "US",
            "merchant_country": "US",
            "account_age_days": 420,
            "tx_count_24h": 3,
            "avg_amount_30d": 74.0,
            "distance_from_home_km": 12.0,
            "new_device": false,
            "failed_attempts_24h": 0,
            "merchant_risk_score": 0.2,
            "new_merchant": false
        })
    }

    async fn seed_record(
        state: &AppState,
        id: &str,
        decision: Decision,
        risk: f64,
        scored_at: u64,
    ) {
        let transaction: Transaction = TransactionInput {
            transaction_id: Some(id.to_string()),
            account_id: Some("acct_seed".to_string()),
            amount: 100.0,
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
            customer: Some("Seed Customer".to_string()),
            merchant: Some("Seed Merchant".to_string()),
        }
        .validate()
        .expect("valid seed");
        let response = ScoreResponse {
            transaction_id: id.to_string(),
            account_id: "acct_seed".to_string(),
            customer: "Seed Customer".to_string(),
            merchant: "Seed Merchant".to_string(),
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
                impact: 0.2,
                direction: "increases".to_string(),
            }],
            latency_us: 5,
            scored_at_unix_ms: scored_at,
            status: STATUS_PENDING.to_string(),
            resolved_at_unix_ms: None,
        };
        state
            .store
            .save_score(&transaction, &response)
            .await
            .expect("seed save");
    }

    #[tokio::test]
    async fn health_model_and_demo_cases_work() {
        let (_state, app) = test_app().await;

        let (status, _, body) = send(&app, Method::GET, "/api/health", None).await;
        assert_eq!(status, StatusCode::OK);
        let health = json_body(&body);
        assert_eq!(health["status"], "ok");
        assert_eq!(health["service"], "aegis");
        assert_eq!(health["feature_count"], 14);
        assert_eq!(health["simulator_running"], false);

        let (status, _, body) = send(&app, Method::GET, "/api/model", None).await;
        assert_eq!(status, StatusCode::OK);
        let model = json_body(&body);
        assert_eq!(model["model_type"], "mlp");
        assert_eq!(model["activation"], "tanh");
        assert_eq!(model["schema_version"], 2);
        assert_eq!(model["feature_count"], 14);
        let roc_auc = model["metrics"]["test"]["roc_auc"].as_f64().unwrap();
        assert!(
            roc_auc > 0.5 && roc_auc <= 1.0,
            "model test ROC AUC must be better than chance, got {roc_auc}"
        );

        let (status, _, body) = send(&app, Method::GET, "/api/demo-cases", None).await;
        assert_eq!(status, StatusCode::OK);
        let cases = json_body(&body);
        assert_eq!(cases.as_array().unwrap().len(), 4);
        assert_eq!(cases[0]["customer"], "Maya Chen");
        assert_eq!(cases[0]["transaction"]["account_id"], "acct_demo_maya");
    }

    #[tokio::test]
    async fn score_persists_records_broadcasts_and_updates_stats() {
        let (state, app) = test_app().await;
        let mut receiver = state.events.subscribe();

        let takeover = json!({
            "transaction_id": "api-score-1",
            "amount": 1850.0,
            "hour": 3,
            "channel": "transfer",
            "home_country": "US",
            "merchant_country": "US",
            "account_age_days": 420,
            "tx_count_24h": 3,
            "avg_amount_30d": 74.0,
            "distance_from_home_km": 620.0,
            "new_device": true,
            "failed_attempts_24h": 4,
            "merchant_risk_score": 0.54,
            "new_merchant": false
        });
        let (status, _, body) = send(&app, Method::POST, "/api/score", Some(takeover)).await;
        assert_eq!(status, StatusCode::OK);
        let response = json_body(&body);
        assert_eq!(response["transaction_id"], "api-score-1");
        assert_eq!(response["status"], "PENDING");
        assert_eq!(response["resolved_at_unix_ms"], Value::Null);
        assert_eq!(response["account_id"], "acct_guest");
        let risk = response["risk_score"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&risk), "risk score out of range: {risk}");
        let decision = response["decision"].as_str().expect("decision string");
        let review = response["thresholds"]["review"].as_f64().unwrap();
        let decline = response["thresholds"]["decline"].as_f64().unwrap();
        let expected = if risk >= decline {
            "DECLINE"
        } else if risk >= review {
            "REVIEW"
        } else {
            "APPROVE"
        };
        assert_eq!(decision, expected, "decision must match the model thresholds");
        let factors = response["top_factors"].as_array().expect("factors");
        assert_eq!(factors.len(), 4);
        assert!(factors[0]["feature"].is_string());
        assert!(factors[0]["label"].is_string());
        assert!(factors[0]["impact"].is_number());
        assert!(factors[0]["direction"].is_string());

        let event = receiver.try_recv().expect("score event was broadcast");
        assert_eq!(event.transaction_id, "api-score-1");
        assert_eq!(serde_json::to_value(event.decision).unwrap(), response["decision"]);

        let (status, _, body) = send(&app, Method::GET, "/api/transactions?limit=10", None).await;
        assert_eq!(status, StatusCode::OK);
        let history = json_body(&body);
        assert_eq!(history["total"], 1);
        assert_eq!(history["items"][0]["result"]["transaction_id"], "api-score-1");
        assert_eq!(history["items"][0]["transaction"]["tx_count_24h"], 3);
        assert_eq!(history["items"][0]["transaction"]["transaction_id"], "api-score-1");

        let (status, _, body) = send(&app, Method::GET, "/api/stats", None).await;
        assert_eq!(status, StatusCode::OK);
        let stats = json_body(&body);
        assert_eq!(stats["total"], 1);
        assert_eq!(stats["approved"].as_u64().unwrap() + stats["review"].as_u64().unwrap() + stats["declined"].as_u64().unwrap(), 1);
        let declined = if decision == "DECLINE" { 1 } else { 0 };
        assert_eq!(stats["declined"], declined);
        assert_eq!(stats["recent"][0]["transaction_id"], "api-score-1");
        assert_eq!(stats["feedback"]["pending"], 1);
        assert_eq!(stats["feedback"]["resolved"], 0);
        assert_eq!(stats["feedback"]["review_precision"], Value::Null);
    }

    #[tokio::test]
    async fn score_rejects_invalid_payloads() {
        let (_state, app) = test_app().await;

        let mut payload = manual_payload("bad-hour", 50.0, 24, "online");
        payload["hour"] = json!(24);
        let (status, _, body) = send(&app, Method::POST, "/api/score", Some(payload)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json_body(&body)["error"], "hour must be an integer from 0 to 23");

        let (status, _, body) = send(
            &app,
            Method::POST,
            "/api/score",
            Some(json!({ "amount": "not a number" })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(json_body(&body)["error"].is_string());
    }

    #[tokio::test]
    async fn stateful_velocity_accumulates_and_enriches_scores() {
        let (state, app) = test_app().await;
        let mut scores = Vec::new();
        for index in 0..5 {
            let (status, _, body) = send(
                &app,
                Method::POST,
                "/api/score",
                Some(card_testing_payload(None, "acct_velocity")),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "request {index}");
            scores.push(json_body(&body));
        }

        // The last attempt sees the earlier card-testing attempts in its window.
        assert!(
            scores[4]["risk_score"].as_f64().unwrap() >= scores[0]["risk_score"].as_f64().unwrap(),
            "stateful velocity must not lower the card-testing risk"
        );

        let snapshot = state.windows.snapshot("acct_velocity", now_unix_ms());
        assert_eq!(snapshot.tx_count_24h, 5);
        assert_eq!(snapshot.failed_attempts_24h, 5);
        assert!((snapshot.avg_amount_30d.unwrap() - 2.99).abs() < 1e-9);
        assert_eq!(state.windows.entry_count("acct_guest"), 0);

        let (status, _, body) = send(&app, Method::GET, "/api/transactions?limit=20", None).await;
        assert_eq!(status, StatusCode::OK);
        let history = json_body(&body);
        let items = history["items"].as_array().expect("items");
        assert_eq!(items.len(), 5);
        // Newest first: the fifth call saw four earlier transactions.
        assert_eq!(items[0]["transaction"]["tx_count_24h"], 4);
        assert_eq!(items[0]["transaction"]["failed_attempts_24h"], 4);
        assert_eq!(items[4]["transaction"]["tx_count_24h"], 0);
        assert!(items
            .iter()
            .all(|item| item["result"]["account_id"] == "acct_velocity"));
    }

    #[tokio::test]
    async fn manual_velocity_fields_override_the_window() {
        let (state, app) = test_app().await;
        // Put history in the window for this account first.
        let (status, _, _) = send(
            &app,
            Method::POST,
            "/api/score",
            Some(card_testing_payload(Some("manual-1"), "acct_manual")),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let mut payload = manual_payload("manual-2", 50.0, 12, "online");
        payload["account_id"] = json!("acct_manual");
        payload["live_window"] = json!(false);
        payload["tx_count_24h"] = json!(99);
        payload["failed_attempts_24h"] = json!(7);
        payload["avg_amount_30d"] = json!(0.5);
        let (status, _, _) = send(&app, Method::POST, "/api/score", Some(payload)).await;
        assert_eq!(status, StatusCode::OK);

        let (_, _, body) = send(&app, Method::GET, "/api/transactions?limit=10", None).await;
        let history = json_body(&body);
        let newest = &history["items"][0]["transaction"];
        assert_eq!(newest["transaction_id"], "manual-2");
        assert_eq!(newest["tx_count_24h"], 99);
        assert_eq!(newest["failed_attempts_24h"], 7);
        assert_eq!(newest["avg_amount_30d"], 0.5);

        // The window still recorded both transactions.
        let snapshot = state.windows.snapshot("acct_manual", now_unix_ms());
        assert_eq!(snapshot.tx_count_24h, 2);
    }

    #[tokio::test]
    async fn transaction_history_filters_paginates_and_validates() {
        let (state, app) = test_app().await;
        seed_record(&state, "seed-1", Decision::Approve, 0.001, 1_000).await;
        seed_record(&state, "seed-2", Decision::Review, 0.4, 2_000).await;
        seed_record(&state, "seed-3", Decision::Review, 0.5, 3_000).await;
        seed_record(&state, "seed-4", Decision::Decline, 0.999, 4_000).await;

        let (status, _, body) = send(
            &app,
            Method::GET,
            "/api/transactions?decision=REVIEW&limit=1&offset=1",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let page = json_body(&body);
        assert_eq!(page["total"], 2);
        assert_eq!(page["limit"], 1);
        assert_eq!(page["offset"], 1);
        assert_eq!(page["items"].as_array().unwrap().len(), 1);
        assert_eq!(page["items"][0]["result"]["transaction_id"], "seed-2");

        let (status, _, body) = send(
            &app,
            Method::GET,
            "/api/transactions?status=PENDING&decision=DECLINE",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let declining = json_body(&body);
        assert_eq!(declining["total"], 1);
        assert_eq!(declining["items"][0]["result"]["transaction_id"], "seed-4");

        for uri in [
            "/api/transactions?decision=MAYBE",
            "/api/transactions?status=BOGUS",
            "/api/transactions?limit=0",
            "/api/transactions?limit=101",
            "/api/transactions?offset=-1",
        ] {
            let (status, _, body) = send(&app, Method::GET, uri, None).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
            assert!(json_body(&body)["error"].is_string());
        }
    }

    #[tokio::test]
    async fn analyst_resolution_updates_status_and_feedback_kpis() {
        let (state, app) = test_app().await;
        seed_record(&state, "tx-approve", Decision::Approve, 0.01, 1_000).await;
        seed_record(&state, "tx-review-a", Decision::Review, 0.4, 2_000).await;
        seed_record(&state, "tx-review-b", Decision::Review, 0.6, 3_000).await;

        let (status, _, body) = send(
            &app,
            Method::POST,
            "/api/transactions/tx-review-a/resolve",
            Some(json!({ "status": "APPROVED_BY_ANALYST" })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let resolved = json_body(&body);
        assert_eq!(resolved["status"], "APPROVED_BY_ANALYST");
        assert!(resolved["resolved_at_unix_ms"].is_number());
        assert_eq!(resolved["decision"], "REVIEW");

        let (status, _, body) = send(
            &app,
            Method::POST,
            "/api/transactions/tx-review-b/resolve",
            Some(json!({ "resolution": "CONFIRMED_FRAUD" })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json_body(&body)["status"], "CONFIRMED_FRAUD");

        let (status, _, body) = send(&app, Method::GET, "/api/stats", None).await;
        assert_eq!(status, StatusCode::OK);
        let stats = json_body(&body);
        assert_eq!(stats["feedback"]["pending"], 1);
        assert_eq!(stats["feedback"]["resolved"], 2);
        assert_eq!(stats["feedback"]["approved_by_analyst"], 1);
        assert_eq!(stats["feedback"]["confirmed_fraud"], 1);
        assert_eq!(stats["feedback"]["review_precision"], 0.5);
        assert_eq!(stats["feedback"]["override_rate"], 0.5);

        let (status, _, body) = send(
            &app,
            Method::GET,
            "/api/transactions?status=CONFIRMED_FRAUD",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let confirmed = json_body(&body);
        assert_eq!(confirmed["total"], 1);
        assert_eq!(confirmed["items"][0]["result"]["transaction_id"], "tx-review-b");

        let (status, _, body) = send(
            &app,
            Method::POST,
            "/api/transactions/tx-missing/resolve",
            Some(json!({ "status": "CONFIRMED_FRAUD" })),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(json_body(&body)["error"].is_string());

        let (status, _, body) = send(
            &app,
            Method::POST,
            "/api/transactions/tx-approve/resolve",
            Some(json!({ "status": "PENDING" })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(json_body(&body)["error"].is_string());
    }

    #[tokio::test]
    async fn simulate_burst_scores_stateful_sequences_and_persists() {
        let (state, app) = test_app().await;

        let (status, _, body) = send(
            &app,
            Method::POST,
            "/api/simulate",
            Some(json!({ "action": "burst", "count": 8 })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let summary = json_body(&body);
        assert_eq!(summary["action"], "burst");
        assert_eq!(summary["scored"], 8);
        assert_eq!(summary["running"], false);
        let total_decisions = summary["approved"].as_u64().unwrap()
            + summary["review"].as_u64().unwrap()
            + summary["declined"].as_u64().unwrap();
        assert_eq!(total_decisions, 8);

        let (_, _, body) = send(&app, Method::GET, "/api/transactions?limit=50", None).await;
        let history = json_body(&body);
        assert_eq!(history["total"], 8);
        let tester_entries: Vec<&Value> = history["items"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["result"]["account_id"] == "acct_sim_tester")
            .collect();
        assert_eq!(tester_entries.len(), 5);
        let max_tx_count = tester_entries
            .iter()
            .map(|item| item["transaction"]["tx_count_24h"].as_i64().unwrap())
            .max()
            .unwrap();
        assert!(
            max_tx_count >= 4,
            "card-testing attempts must accumulate in the window, max was {max_tx_count}"
        );
        let snapshot = state.windows.snapshot("acct_sim_tester", now_unix_ms());
        assert_eq!(snapshot.tx_count_24h, 5);
        assert_eq!(snapshot.failed_attempts_24h, 3);

        let (status, _, body) = send(
            &app,
            Method::POST,
            "/api/simulate",
            Some(json!({ "action": "explode" })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(json_body(&body)["error"].is_string());
    }

    #[tokio::test]
    async fn simulator_start_and_stop_control_the_background_task() {
        let (_state, app) = test_app().await;

        let (status, _, body) = send(
            &app,
            Method::POST,
            "/api/simulate",
            Some(json!({ "action": "start", "interval_ms": 50 })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json_body(&body)["running"], true);

        let (status, _, body) = send(&app, Method::GET, "/api/simulator", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json_body(&body)["running"], true);

        tokio::time::sleep(Duration::from_millis(240)).await;

        let (status, _, body) = send(
            &app,
            Method::POST,
            "/api/simulate",
            Some(json!({ "action": "stop" })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json_body(&body)["running"], false);

        let (status, _, body) = send(&app, Method::GET, "/api/simulator", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json_body(&body)["running"], false);

        let (_, _, body) = send(&app, Method::GET, "/api/stats", None).await;
        let stats = json_body(&body);
        assert!(
            stats["total"].as_u64().unwrap() >= 1,
            "the running simulator must score at least one transaction"
        );
    }

    #[tokio::test]
    async fn stream_endpoint_serves_server_sent_events() {
        let (_state, app) = test_app().await;
        let response = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .method(Method::GET)
                    .uri("/api/stream")
                    .body(TestBody::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or("");
        assert!(
            content_type.starts_with("text/event-stream"),
            "unexpected content-type: {content_type}"
        );
        // Do not await the body: the stream stays open until the client leaves.
        drop(response);
    }

    #[tokio::test]
    async fn missing_static_assets_return_404_while_routes_serve_the_shell() {
        let (_state, app) = test_app().await;

        for uri in [
            "/styles/missing.css",
            "/styles/anything-without-extension",
            "/fonts/missing.woff2",
            "/missing.js",
            "/missing.css",
            "/missing.woff2",
            "/missing.png",
        ] {
            let (status, _, _) = send(&app, Method::GET, uri, None).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{uri} must be a real 404");
        }

        let (status, headers, body) = send(&app, Method::GET, "/", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(headers
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .starts_with("text/html"));
        assert!(String::from_utf8_lossy(&body).contains("Aegis"));

        let (status, _, body) = send(&app, Method::GET, "/some/client/route", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(String::from_utf8_lossy(&body).contains("Aegis"));

        for uri in ["/app.js", "/styles/base.css", "/styles/drawer.css"] {
            let (status, _, _) = send(&app, Method::GET, uri, None).await;
            assert_eq!(status, StatusCode::OK, "{uri} must exist");
        }

        let (status, _, body) = send(&app, Method::GET, "/api/unknown", None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(json_body(&body)["error"].is_string());
    }
}
