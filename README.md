# Aegis — stateful fintech fraud detection with Python and Rust

Aegis scores a payment, explains the decision, and remembers what happened next. Python trains a small non-linear neural network on synthetic data or on Kaggle's **IEEE-CIS Fraud Detection** dataset, and exports it as JSON with a parity fixture. Rust loads that JSON, validates each transaction, keeps a sliding velocity window per account, persists every score in PostgreSQL (Neon on Vercel) through `DATABASE_URL`, streams new decisions to the browser, and serves the Aegis Risk OS dashboard.

> **Demo only.** The default artifacts are trained on synthetic data. The IEEE-CIS adapter lets you train on real, anonymised transactions, but this is still not a production fraud system.

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [API](#api)
- [Stateful velocity window](#stateful-velocity-window)
- [Persistence and analyst feedback](#persistence-and-analyst-feedback)
- [Traffic simulator and live stream](#traffic-simulator-and-live-stream)
- [Model, data and results](#model-data-and-results)
- [Project layout](#project-layout)
- [Tests](#tests)
- [Limitations and next steps](#limitations-and-next-steps)

## What it does

- Generates 20,000 synthetic payments. About 4% are fraud, split across card-not-present theft, account takeover, card testing, and a subtler fraud group that overlaps normal behaviour.
- Trains a compact **two-layer MLP** (14 inputs, one 16-unit `tanh` hidden layer, one sigmoid output) in Python. The hidden layer captures interactions that a linear model cannot express, such as `new_device × is_cross_border × is_night` and `amount_to_avg` spikes.
- Exports the scaler, network weights, thresholds, metrics, and a cross-language parity fixture to `models/fraud_model.json` and `models/parity_cases.json`.
- Scores in Rust with the same formulas. Every prediction returns the risk score, a three-way decision, and the top four factors as **exact Shapley values of the log-odds** (computed over all 2¹⁴ feature coalitions) with the training mean as the baseline.
- Tracks `tx_count_24h`, `failed_attempts_24h`, and `avg_amount_30d` in an in-memory sliding window per `account_id`, and fills them automatically when callers omit them or set `live_window: true`.
- Persists every scored transaction, its factors, latency, and the analyst disposition (`PENDING`, `APPROVED_BY_ANALYST`, `CONFIRMED_FRAUD`) in PostgreSQL (Neon on Vercel, or any Postgres server).
- Streams new decisions in real time with Server-Sent Events (`GET /api/stream`) and replays realistic legitimate and attack traffic with `POST /api/simulate`.
- Serves the Aegis Risk OS console: decision queue from stored history, case inspector with analyst actions, scoring drawer with a live-window toggle, feedback KPIs, model health, live stream toggle with throughput and p95 latency, and a recent-decision feed.

## Architecture

```text
Raw transaction JSON ──► Rust API (axum)
                             │
                             ├─► validate + window enrichment (per account_id)
                             ├─► 14 features ──► tanh MLP ──► probability + exact Shapley factors
                             ├─► PostgreSQL (DATABASE_URL): scores, factors, latency, disposition
                             ├─► in-memory sliding window: 24h counts, failed attempts, 30d average
                             ├─► broadcast channel ──► GET /api/stream (Server-Sent Events)
                             └─► simulator ──► POST /api/simulate (start / stop / burst)
                                                      │
                                                      ▼
Browser (Aegis Risk OS) ◄── static files + REST + SSE

Python trainer (scikit-learn MLPClassifier) ──► models/fraud_model.json
                                              └► models/parity_cases.json
```

Python is used for the data and model work. Rust handles the request path and serves the static dashboard. The feature order and formulas live in two places:

- `python/fraudlab/features.py`
- `rust/src/features.rs`

The Rust model loader checks `feature_names`, the network shape, and the `tanh` activation against its own contract. If the model and service disagree, startup fails with an error instead of silently producing wrong scores.

## Quick start

Requirements: Python 3.11 or newer, Rust 1.75 or newer (with Cargo), a PostgreSQL database (Neon, or a local Postgres server), and `make`. The project was tested with Python 3.12 and Rust 1.100.

Aegis stores data in PostgreSQL. Set `DATABASE_URL` to the connection URL before `make dev`:

```bash
make setup         # create .venv and install Python packages
make train         # train the model (uses data/ieee_cis when present, else synthetic data)
export DATABASE_URL="postgresql://user:password@host/dbname?sslmode=require"
make dev           # start the Aegis API and dashboard on http://localhost:3000
```

The Vercel project has a Neon database attached, and Vercel sets `DATABASE_URL` for deployments. To get a connection URL locally, copy it from the Neon dashboard, or run `vercel env pull .env.local --environment=production` and source that file. Use a development branch from Neon if you do not want local writes in the production database. For a local Postgres server, use its connection URL instead.

To train on real data, download the Kaggle competition files first (this needs the Kaggle CLI and a Kaggle API token):

```bash
make download-data # unzip train_transaction.csv and train_identity.csv into data/ieee_cis/
make train-real    # train on IEEE-CIS with a chronological 70/15/15 split
```

Open <http://localhost:3000>. On the first page load with an empty database, the console sends the four sample cases to the API to fill the queue. Scores, analyst dispositions, and counters are stored in PostgreSQL and survive restarts. To start fresh, connect to the database and run `TRUNCATE TABLE transactions;`.

If Rust is installed with rustup but is not on your `PATH`, the Makefile adds `$HOME/.cargo/bin` for its own commands. To use another port, run `PORT=8080 make dev`.

Other commands:

| Command | Purpose |
| --- | --- |
| `make download-data` | Download and unzip the IEEE-CIS CSVs into `data/ieee_cis/` (needs the Kaggle CLI) |
| `make train` | Train with `--dataset auto`: IEEE-CIS when `data/ieee_cis/train_transaction.csv` exists, else synthetic data |
| `make train-real` | Train on IEEE-CIS in `data/ieee_cis/` with a chronological split |
| `make test` | Run both Python tests and Rust tests; Rust tests need `TEST_DATABASE_URL` |
| `make test-python` | Run only the Python tests (no database needed) |
| `make build` | Build the optimized binary at `rust/target/release/aegis-api` |
| `make clean` | Remove build output and caches (keeps database data) |

`python -m fraudlab.train` accepts `--dataset auto|ieee-cis|synthetic` (default `auto`), `--data-dir` (default `data/ieee_cis`), `--max-rows` (optional chronological row cap for IEEE-CIS), and `--dataset-out` (CSV output path for synthetic data). The exported artifact records `dataset_source` as `ieee-cis` or `synthetic`.

The server requires `DATABASE_URL` (a Postgres connection URL); `--db <URL>` overrides it. Optional variables and flags are `PORT` (`--port`, default `3000`), `MODEL_PATH` (`--model`), and `STATIC_DIR` (`--static-dir`). `make dev` stops with an error when `DATABASE_URL` is not set. Run `rust/target/release/aegis-api --help` for the flags.

In the console:

- Press `N` to open the scoring drawer, `T` to focus the first queue row, `Esc` to close the drawer. `Tab` stays inside the open drawer.
- Toggle **Live stream** to start or stop simulated traffic. New decisions appear through SSE; the pill shows rolling throughput and the p95 scoring latency from streamed events.
- In the drawer, turn on **Use live account window** to let the server fill velocity fields from the account's sliding window, or leave it off to enter manual overrides.
- In the case inspector, a `REVIEW` case shows **Approve case** and **Confirm fraud**. Each action calls `POST /api/transactions/:id/resolve` and updates the feedback KPIs.

## API

All endpoints return JSON unless noted. Unknown `/api/...` paths return `404`; validation and JSON errors return `400`.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, model version, feature count, simulator state |
| `GET` | `/api/model` | Model metadata, thresholds, test metrics, and feature labels (weights are not exposed) |
| `GET` | `/api/demo-cases` | The four sample transactions used to seed an empty database |
| `GET` | `/api/stats` | Decision counters, activity feed, and analyst feedback KPIs |
| `POST` | `/api/score` | Score one transaction, persist it, and broadcast it on the stream |
| `GET` | `/api/transactions` | Stored history: `?decision=&status=&limit=&offset=` |
| `POST` | `/api/transactions/:id/resolve` | Record an analyst disposition for a stored transaction |
| `GET` | `/api/stream` | Server-Sent Events stream of new scores (`event: transaction`) |
| `POST` | `/api/simulate` | Start, stop, or burst the traffic simulator |
| `GET` | `/api/simulator` | Whether the background simulator is running |
| `GET` | `/api/...` (unknown) | `404` with `{"error": "..."}` |

Static files: `GET /` and extension-less client routes serve `index.html`. Missing files under `/styles/`, `/fonts/`, or ending in `.js`, `.css`, or `.woff2` (and any other missing file with an extension) return a real `404` with a JSON error instead of falling back to the dashboard shell.

### `POST /api/score`

Example request with manual velocity fields:

```bash
curl -sS http://localhost:3000/api/score \
  -H 'Content-Type: application/json' \
  -d '{"transaction_id":"tx-demo-1","account_id":"acct_priya","amount":1850,"hour":3,"channel":"transfer","home_country":"US","merchant_country":"US","account_age_days":420,"tx_count_24h":3,"avg_amount_30d":74,"distance_from_home_km":620,"new_device":true,"failed_attempts_24h":4,"merchant_risk_score":0.54,"new_merchant":false}'
```

Example response (values rounded for display):

```json
{
  "transaction_id": "tx-demo-1",
  "account_id": "acct_priya",
  "customer": "Guest cardholder",
  "merchant": "Unknown merchant",
  "risk_score": 0.999999997,
  "decision": "DECLINE",
  "model_version": "2.0.0",
  "thresholds": { "review": 0.021642, "decline": 0.996253 },
  "top_factors": [
    { "feature": "merchant_risk_score", "label": "Merchant risk score", "impact": 10.1119, "direction": "increases" },
    { "feature": "log_distance_from_home_km", "label": "Distance from home", "impact": 9.7461, "direction": "increases" },
    { "feature": "log_amount", "label": "Log amount", "impact": 6.0556, "direction": "increases" },
    { "feature": "failed_attempts_24h", "label": "Failed attempts (24h)", "impact": 5.9222, "direction": "increases" }
  ],
  "latency_us": 10615,
  "scored_at_unix_ms": 1797426111379,
  "status": "PENDING",
  "resolved_at_unix_ms": null
}
```

- `risk_score` is the sigmoid probability from `0` to `1`.
- `top_factors` are the four largest **exact Shapley values of the log-odds**, sorted by absolute impact. Positive values raise the score; negative values lower it. They describe the model, not real-world causes.
- `latency_us` measures the feature-to-score call inside Rust, including the exact attribution pass, not the HTTP round trip. Expect about 10 ms per call on the development VM.
- `status` starts as `PENDING`. A new score for an existing `transaction_id` replaces the stored row and resets the disposition to `PENDING`.

Request fields:

| Field | Type | Rule |
| --- | --- | --- |
| `transaction_id` | string | Optional. Up to 80 characters. Generated as `txn_<unix_ms>_<sequence>` when omitted or blank. |
| `account_id` | string | Optional. Up to 64 characters. Defaults to `acct_guest` when omitted or blank. |
| `amount` | number | Finite, `>= 0` |
| `hour` | integer | `0` to `23`, local time |
| `channel` | string | `card_present`, `online`, `transfer`, or `atm` (case-insensitive) |
| `home_country` | string | Two letters, for example `US` |
| `merchant_country` | string | Two letters |
| `account_age_days` | integer | `>= 0` |
| `tx_count_24h` | integer | Optional, `>= 0`. Falls back to the account window. |
| `avg_amount_30d` | number | Optional, finite, `> 0`. Falls back to the account window. |
| `distance_from_home_km` | number | Finite, `>= 0` |
| `new_device` | boolean | Device not seen before for this customer |
| `failed_attempts_24h` | integer | Optional, `>= 0`. Falls back to the account window. |
| `merchant_risk_score` | number | `0` to `1` |
| `new_merchant` | boolean | First purchase from this merchant |
| `live_window` | boolean | Optional, default `false`. When `true`, the three velocity fields come from the account window and manual values are ignored. |
| `failed_attempt` | boolean | Optional, default `false`. Marks this call as a failed attempt for later window lookups. |
| `customer`, `merchant` | string | Optional display metadata stored with the score (80 characters each). |

Errors use the shape `{"error": "message"}`. Example: an `hour` of `24` returns `400` with `hour must be an integer from 0 to 23`.

### `GET /api/transactions`

Query parameters: `decision` (`APPROVE`, `REVIEW`, `DECLINE`), `status` (`PENDING`, `APPROVED_BY_ANALYST`, `CONFIRMED_FRAUD`), `limit` (`1` to `100`, default `20`), `offset` (`>= 0`, default `0`). Invalid values return `400`.

```json
{
  "items": [
    {
      "transaction": { "transaction_id": "tx-demo-1", "account_id": "acct_priya", "amount": 1850.0, "...": "validated fields" },
      "result": { "transaction_id": "tx-demo-1", "risk_score": 0.999999997, "decision": "DECLINE", "status": "PENDING", "...": "same shape as POST /api/score" }
    }
  ],
  "total": 9,
  "limit": 20,
  "offset": 0
}
```

Items are newest first.

### `POST /api/transactions/:id/resolve`

Body: `{"status": "APPROVED_BY_ANALYST"}` or `{"status": "CONFIRMED_FRAUD"}` (`resolution` is accepted as an alias). Returns the updated score response with `status` and `resolved_at_unix_ms`. An unknown transaction returns `404`; any other status returns `400`.

### `GET /api/stats`

```json
{
  "total": 9,
  "approved": 3,
  "review": 1,
  "declined": 5,
  "recent": [ "... eight newest score responses ..." ],
  "feedback": {
    "pending": 1,
    "resolved": 2,
    "approved_by_analyst": 1,
    "confirmed_fraud": 1,
    "review_precision": 0.5,
    "override_rate": 0.5
  }
}
```

`review_precision` is `confirmed_fraud / resolved`. `override_rate` is `approved_by_analyst / resolved`. Both are `null` until an analyst resolves a case.

### `POST /api/simulate`

| Body | Effect |
| --- | --- |
| `{"action":"start","interval_ms":1100}` | Starts a background task that scores one simulated transaction per interval (`50` to `10000` ms, default `900`). |
| `{"action":"stop"}` | Stops the background task. |
| `{"action":"burst","count":8}` | Scores `count` transactions synchronously (`1` to `50`, default `8`) and returns a decision summary. |

A burst starts before the card-testing beats, so an eight-transaction burst contains three normal payments and five card-testing attempts from one account. See [Traffic simulator and live stream](#traffic-simulator-and-live-stream).

### `GET /api/stream`

Returns `text/event-stream`. Each scored transaction is sent as:

```text
event: transaction
data: {"transaction_id":"txn_...","account_id":"acct_sim_tester","risk_score":0.99,"decision":"DECLINE",...}
```

Keep-alive comments are sent between events. The dashboard uses this stream for live queue updates and the throughput / p95 latency pill.

## Stateful velocity window

`rust/src/window.rs` keeps an in-memory map from `account_id` to a sliding window of recent entries (`amount`, `failed_attempt`, timestamp). For each account, before the current transaction:

- `tx_count_24h` counts entries younger than 24 hours.
- `failed_attempts_24h` counts entries younger than 24 hours with `failed_attempt: true`.
- `avg_amount_30d` is the mean amount of entries from the last 30 days (`null` when there is no history).

Resolution rules in `TransactionInput::resolve`:

- `live_window: true` always uses the snapshot and ignores manual fields.
- Omitted velocity fields fall back to the snapshot.
- Explicit manual fields stay untouched when `live_window` is off.
- With no history, a missing `avg_amount_30d` falls back to the current amount (or `1.0` for a zero amount), so `amount_to_avg` is `1`.
- After scoring, the transaction is recorded into the window under its `account_id` (default `acct_guest`).

The map is in memory and resets when the service restarts. Entries older than 30 days are pruned on write, and each account is capped at 1,000 entries.

## Persistence and analyst feedback

`rust/src/store.rs` uses `sqlx` with PostgreSQL through `DATABASE_URL`. On startup the server connects to Postgres and creates the `transactions` table and its indexes if they do not exist. On Vercel, the database is Neon from the Vercel Marketplace. Locally, it can be Neon or any Postgres server.

- Table `transactions`: primary key `transaction_id`, plus `account_id`, `customer`, `merchant`, `amount`, `decision`, `status`, `risk_score`, `scored_at_unix_ms`, `resolved_at_unix_ms`, `transaction_json`, and `response_json`. Indexed by scored time, decision, and status.
- Saving a score uses an upsert: the same `transaction_id` is replaced and its status returns to `PENDING`.
- Analyst resolutions update `status`, `resolved_at_unix_ms`, and the stored response JSON.
- `/api/stats` aggregates counters and feedback KPIs directly from PostgreSQL, so they survive restarts and container replacement on Vercel.
- `/api/transactions` supports filtering by decision and status plus `limit` / `offset` pagination.

The dashboard reads the newest 50 stored records for the queue. Cases marked `APPROVED_BY_ANALYST` or `CONFIRMED_FRAUD` show a small status mark in the queue and a disposition banner in the inspector.

## Traffic simulator and live stream

`rust/src/simulator.rs` is deterministic for a given `(sequence, seed)` and has a 20-beat cycle:

- Beats 0–14: returning customers making normal local payments from four accounts (`acct_sim_ava`, `acct_sim_liam`, `acct_sim_maya`, `acct_sim_noah`).
- Beat 5: an account-takeover style transfer from `acct_sim_takeover` (new device, night, far from home, failed attempt).
- Beats 15–19: a five-step card-testing burst from `acct_sim_tester` — tiny cross-border online charges at night, with the first three marked as failed attempts and the last two from a new device.

Simulated calls set `live_window: true`. In the first card-testing burst the risk moves from `APPROVE` on the first attempt to `REVIEW` on the next two and `DECLINE` on the last two, because `tx_count_24h` and `failed_attempts_24h` rise in the account window. Later bursts start with more accumulated velocity.

Every scored transaction (from `/api/score`, `/api/simulate`, or the background task) is saved and then broadcast on a `tokio::sync::broadcast` channel with capacity 256. `GET /api/stream` forwards those events as SSE. Slow clients that fall behind receive a `Lagged` error and continue from the newest events.

## Model, data and results

### Real data: IEEE-CIS Fraud Detection

`python/fraudlab/ieee_cis.py` adapts Kaggle's IEEE-CIS files to the same 15-field transaction schema, so the 14-feature contract shared with Rust does not change:

- `load_ieee_cis(data_dir="data/ieee_cis", max_rows=None)` reads `train_transaction.csv`, left-joins `train_identity.csv` on `TransactionID`, and sorts rows by `TransactionDT`.
- `transaction_id` is `ieee_<TransactionID>`; `amount` is `TransactionAmt`; `hour` is `(TransactionDT // 3600) % 24`.
- `channel` maps `ProductCD`: `W` → `online`, `H` / `R` → `transfer`, everything else → `card_present`.
- `home_country` comes from `addr2` (`87` → `US`), else the `P_emaildomain` suffix, else `US`. `merchant_country` comes from the email suffix (`.uk` → `GB`, `.de` → `DE`, `.fr` → `FR`, and so on), else `dist2`, else `id_31`, else the home country. Other numeric `addr2` / `dist2` codes map to stable two-letter codes in sorted numeric order, because the dataset has no public code table.
- `account_age_days` is `max(0, int(D1))`, or `365` when `D1` is missing. `distance_from_home_km` uses `dist1`, else `dist2`, else `0`.
- `tx_count_24h` and `avg_amount_30d` are causal rolling values per `card1` over the prior 24 hours and 30 days. The first row uses its own amount as the average.
- `new_device` is true on the first sight of a non-null `(card1, DeviceInfo)` pair; null devices are false. `new_merchant` is true on the first sight of `(card1, ProductCD, P_emaildomain)`.
- `failed_attempts_24h` counts prior events on the same `card1` in the last 24 hours where the gap to the previous row is under 300 seconds, or `C1` / `C2` is positive.
- `merchant_risk_score` is a smoothed fraud rate for `(ProductCD, P_emaildomain)` computed only from prior rows: `(fraud_sum + 20 × 0.035) / (count + 20)`. The current row's label is added after its score is computed, so there is no target leakage.

With `--dataset ieee-cis` (or `auto` when the files exist), the rows are split chronologically: the first 70% train, the next 15% validate thresholds, and the last 15% test. This shows how the model handles later time periods instead of a random mix. Synthetic data keeps the stratified split. `data/` is gitignored, including `data/ieee_cis/`.

### Synthetic data

`generate_transactions(rows=20000, fraud_rate=0.04, seed=42)` in `python/fraudlab/data.py` builds a reproducible, shuffled dataset:

- **Legitimate baseline:** mostly card-present and local, with known devices and low velocity. It still includes realistic overlap: cross-border payments, new devices, new merchants, occasional failed attempts, and small online purchases.
- **Card-not-present theft:** large online purchases, usually with a new device, high merchant risk, and often cross-border or overnight.
- **Account takeover:** large transfers or online payments, new devices, several failed attempts, far from home, often on a young account.
- **Card testing:** small online charges with high 24-hour velocity, new merchants, failed attempts, and often cross-border.
- **Subtle fraud:** moderate amounts and mostly normal-looking behaviour. This group creates the ambiguous cases that make the review band useful.

### Features

These are computed in the same order by both languages. The caps keep extreme inputs from dominating the model.

| Feature | Definition |
| --- | --- |
| `log_amount` | `ln(1 + amount)` |
| `amount_to_avg` | `min(amount / max(avg_amount_30d, 1), 20)` |
| `is_online` | `1` if channel is `online`, else `0` |
| `is_transfer` | `1` if channel is `transfer`, else `0` |
| `is_cross_border` | `1` if `home_country != merchant_country`, else `0` |
| `is_night` | `1` if hour `<= 5` or `>= 23`, else `0` |
| `new_device` | `1` if true, else `0` |
| `failed_attempts_24h` | Failed attempts in 24 hours, capped at `10` |
| `tx_count_24h` | Prior transactions in 24 hours, capped at `30` |
| `log_account_age_days` | `ln(1 + min(account_age_days, 100000))` |
| `log_distance_from_home_km` | `ln(1 + distance_from_home_km)` |
| `merchant_risk_score` | Risk score, clamped to `0..1` |
| `new_merchant` | `1` if true, else `0` |
| `small_online_amount` | `1` if channel is `online` and `amount < 10`, else `0` |

### Model and exact explanations

The model is a two-layer MLP from scikit-learn's `MLPClassifier`:

```text
z_i   = (x_i - mean_i) / scale_i          StandardScaler on the 14 features
h_j   = tanh(bias_j + Σ_i W[j][i] z_i)    j = 1..16 hidden units
logit = output_bias + Σ_j output_weight_j h_j
p     = sigmoid(logit)
```

`models/fraud_model.json` (`schema_version: 2`, `model_type: "mlp"`, `activation: "tanh"`, `model_version: "2.0.0"`) stores `means`, `scales`, `hidden_weights` (16 × 14), `hidden_bias` (16), `output_weights` (16), `output_bias`, thresholds, metrics, and training metadata.

**Attributions.** `top_factors` are exact Shapley values of the logit:

```text
φ_i = Σ_{S ⊆ N \ {i}}  [ |S|! (n - |S| - 1)! / n! ] · ( f(S ∪ {i}) - f(S) )
```

where `f(S)` is the model logit when features in `S` take the transaction's standardized values and the rest stay at the training mean (`z = 0`). The sum of all 14 values equals `logit(x) - logit(baseline)`. Because `n = 14`, both languages enumerate all 16,384 coalitions. `rust/src/model.rs` computes the hidden pre-activations with a subset DP; `python/fraudlab/scoring.py` uses the same formula with NumPy. This is what makes the attribution a true non-linear explanation rather than a linear weight times value.

### Training and thresholds

1. Generate 20,000 rows and split them into 14,000 train, 3,000 validation, and 3,000 test rows, stratified by label.
2. Fit `StandardScaler` + `MLPClassifier(hidden_layer_sizes=(16,), activation="tanh", solver="adam", alpha=1e-4, batch_size=512, learning_rate_init=0.02, max_iter=250, random_state=seed)` on the training rows.
3. Pick the review line on validation data: the lowest threshold whose precision is at least **55%**.
4. Pick the decline line the same way with a precision target of **97%**. If a target is not reached, fall back to `0.5` for review and `0.9` for decline.
5. Refit the model on the 17,000 train + validation rows. The test set is used only for the reported metrics.
6. Export the weights, thresholds, and metrics, then write `models/parity_cases.json`: 12 synthetic cases balanced across decisions plus five hand-built interaction cases, each with the Python probability, decision, and all 14 Shapley contributions. The export is checked against `predict_proba` before the fixture is written.

### Held-out test results

Test set: 3,000 rows, including 120 fraud cases. ROC AUC is **0.977** and PR AUC is **0.908**.

| Decision line | Threshold | Precision | Recall | False positive rate | Rows flagged |
| --- | --- | --- | --- | --- | --- |
| Review or decline (`p >=`) | 0.022 | 51.9% | 90.0% | 3.47% | 208 of 3,000 |
| Decline (`p >=`) | 0.996 | 100.0% | 77.5% | 0.00% | 93 of 3,000 |

The review line catches 108 of 120 fraud cases while 100 legitimate rows are flagged. The decline line flags 93 rows: all 93 are fraud and none are legitimate.

The included demo cases score as follows with the committed artifact:

| Sample case | Risk score | Decision |
| --- | --- | --- |
| Online shop | < 0.000001 | APPROVE |
| New phone | 0.618753 | REVIEW |
| Card testing | > 0.999999 | DECLINE |
| Account takeover | > 0.999999 | DECLINE |

These scores are about 10 ms per call with exact Shapley attributions on the development VM (model-only timing; HTTP adds its own overhead). Your numbers may differ slightly with another build or machine.

## Project layout

```text
.
├── Makefile
├── README.md
├── requirements.txt
├── data/
│   ├── transactions.csv            # generated by `make train` (ignored by git)
│   └── ieee_cis/                   # Kaggle CSVs from `make download-data` (ignored by git)
├── models/
│   ├── fraud_model.json            # MLP artifact shared by Python and Rust
│   └── parity_cases.json           # cross-language probability + Shapley fixtures
├── python/
│   ├── fraudlab/
│   │   ├── data.py                 # synthetic transactions
│   │   ├── features.py             # feature contract
│   │   ├── ieee_cis.py             # IEEE-CIS CSV adapter with causal features
│   │   ├── scoring.py              # reference scorer + exact Shapley values
│   │   └── train.py                # train, evaluate, export model and parity cases
│   └── tests/
│       ├── test_features.py
│       ├── test_ieee_cis.py
│       └── test_pipeline.py
└── rust/
    ├── Cargo.toml
    ├── Cargo.lock
    ├── src/
    │   ├── main.rs                 # startup, CLI flags, graceful shutdown
    │   ├── api.rs                  # routes, SSE, simulator control, static files, API tests
    │   ├── demo.rs                 # sample transactions
    │   ├── features.rs             # validation, window enrichment + feature vector
    │   ├── model.rs                # MLP validation, scoring, exact Shapley factors
    │   ├── simulator.rs            # deterministic legit + attack traffic
    │   ├── store.rs                # Postgres persistence, history, feedback stats
    │   └── window.rs               # per-account sliding velocity window
    └── static/
        ├── index.html
        ├── app.js
        ├── fonts/
        │   ├── geist-latin-wght-normal.woff2
        │   └── geist-mono-latin-wght-normal.woff2
        └── styles/
            ├── base.css
            ├── dashboard.css
            ├── drawer.css
            └── responsive.css
```

## Tests

```bash
make test
```

The Rust tests need a PostgreSQL test database that is separate from production. Set `TEST_DATABASE_URL` to the direct (unpooled) connection URL of a separate database or Neon branch:

```bash
export TEST_DATABASE_URL="postgresql://user:password@host/aegis_test?sslmode=require"
make test
```

- **Neon branch:** create a branch from `main` in the Neon console and copy its direct connection string.
- **Separate Neon database:** the project has an `aegis_test` database in the same Neon project. Use the unpooled URL and change the database name to `aegis_test`.
- **Local Postgres:** run `createdb aegis_test` and use that database URL.

Inside that database, the tests use the schema `aegis_test`, clear the `transactions` table before each test, and run one at a time. They do not start when `TEST_DATABASE_URL` is missing or points at the same host and database as `DATABASE_URL` / `DATABASE_URL_UNPOOLED`. Do not point `TEST_DATABASE_URL` at the production database. Python tests do not need a database; run them alone with `make test-python`.

- **Python (14 tests):** feature order and formulas, clipping, reproducible data generation, label counts, MLP training/export, exact Shapley sum property, non-linear interaction behaviour, reference scoring, fixture parity, IEEE-CIS column mapping, causal rolling velocity, zero target leakage on `merchant_risk_score`, IEEE-CIS training with a chronological split and Rust-compatible artifact, and `auto` fallback to synthetic data.
- **Rust (38 tests):** feature calculations and clipping, input validation, account IDs, manual vs live window resolution, model contract checks, two-layer network math, exact Shapley values (closed form + sum to logit gap), factor ordering, sample-case validity, sliding window counts and pruning, PostgreSQL persistence across a reconnect (against `TEST_DATABASE_URL`), history filters/pagination, analyst resolution and feedback KPIs, router-level tests for scoring, stateful velocity accumulation, manual overrides, simulator burst and background start/stop, SSE headers, and `404` handling for missing static assets.

### Cross-language parity

`models/parity_cases.json` is the bridge between the two languages:

- `python/tests/test_pipeline.py::test_repository_artifact_matches_parity_fixture` recomputes the probability and all 14 contributions with `python/fraudlab/scoring.py` and checks them against the fixture within `1e-5` (in practice they match to about `1e-12`).
- `rust/src/model.rs::matches_python_scores_and_shapley_values_within_tolerance` loads `models/fraud_model.json`, scores each fixture case with the Rust model, and checks the probability, decision, and all 14 contributions against the Python values within `1e-5`.

The parity fixture is regenerated by `make train`. If you retrain with different settings, run `make train` before `make test`.

## Limitations and next steps

- **Data source matters.** The default metrics are high because the synthetic patterns are generated, not discovered in real fraud. IEEE-CIS results are more realistic, but the adapter's country mapping and causal features are approximations, and the dataset is anonymised. Do not quote either result as production performance.
- **Small demonstration model.** The 16-unit MLP is compact and easy to export with exact attributions, but it is not tuned for production accuracy. Exact Shapley enumeration costs about 10 ms per prediction; a production system would use a faster TreeSHAP-style method or sample coalitions.
- **In-memory velocity window.** Windows reset on restart. A production feature store or streaming aggregator would persist them with point-in-time correctness and handle late events.
- **Single database.** Aegis stores data in PostgreSQL (Neon on Vercel) through a connection pool. Local runs need a reachable `DATABASE_URL`. Real use still needs schema migrations, backups, retention rules, access control, and an audit log.
- **Thresholds depend on costs.** The 55% and 97% precision targets are choices for this demo. Real limits should come from fraud losses, review capacity, and customer friction.
- **Feedback is a demo loop.** Resolutions update live KPIs, but they do not retrain or recalibrate the model. A closed loop would export labelled outcomes as training data and monitor drift.
- **Simulator is deterministic.** It is good for demos and tests, not for load testing or realistic traffic modelling.
- **No production controls.** Real use needs governed data, temporal validation, calibration checks, PII handling, compliance review, and a way to appeal decisions.

To retrain with another seed or row count, change the `make train` command and restart the service. The Rust binary reads the model at startup, so no Rust rebuild is needed when only weights and thresholds change. If you add or rename a feature, update both feature files, the tests, and retrain before restarting.
