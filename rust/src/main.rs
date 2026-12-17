mod api;
mod demo;
mod features;
mod model;
mod simulator;
mod store;
mod window;

use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use model::Model;
use store::Persistence;
use tracing_subscriber::EnvFilter;

struct Config {
    addr: SocketAddr,
    model_path: PathBuf,
    static_dir: PathBuf,
    database_url: Option<String>,
}

fn repo_path(parts: &[&str]) -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    for part in parts {
        path.push(part);
    }
    path
}

fn default_model_path() -> PathBuf {
    env::var_os("MODEL_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_path(&["models", "fraud_model.json"]))
}

fn default_static_dir() -> PathBuf {
    env::var_os("STATIC_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("static"))
}


fn config_from_args() -> Result<Config, String> {
    let mut port = match env::var("PORT") {
        Ok(value) => value
            .parse::<u16>()
            .map_err(|_| format!("PORT must be a valid port number, got '{value}'"))?,
        Err(_) => 3000,
    };
    let mut model_path = default_model_path();
    let mut static_dir = default_static_dir();
    let mut database_url = env::var("DATABASE_URL").ok().filter(|value| !value.trim().is_empty());

    let mut args = env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--port" => {
                let value = args.next().ok_or("--port requires a value")?;
                port = value
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port: '{value}'"))?;
            }
            "--model" => {
                model_path = PathBuf::from(args.next().ok_or("--model requires a value")?);
            }
            "--static-dir" => {
                static_dir = PathBuf::from(args.next().ok_or("--static-dir requires a value")?);
            }
            "--db" => {
                database_url = Some(args.next().ok_or("--db requires a value")?);
            }
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument '{other}' (try --help)")),
        }
    }

    Ok(Config {
        addr: SocketAddr::from(([0, 0, 0, 0], port)),
        model_path,
        static_dir,
        database_url,
    })
}

fn print_help() {
    println!(
        "Aegis risk scoring API\n\n\
         USAGE:\n    aegis-api [OPTIONS]\n\n\
         OPTIONS:\n\
         \x20   --port <PORT>       Port to listen on (default: 3000, env: PORT)\n\
         \x20   --model <PATH>      Model JSON path (env: MODEL_PATH)\n\
         \x20   --static-dir <DIR>  Dashboard asset directory (env: STATIC_DIR)\n\
         \x20   --db <URL>          Postgres connection URL (default: env DATABASE_URL)\n\
         \x20   -h, --help          Print this help"
    );
}

#[tokio::main]
async fn main() -> ExitCode {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("aegis_api=info,tower_http=info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), String> {
    let config = config_from_args()?;

    let raw_model = std::fs::read_to_string(&config.model_path).map_err(|error| {
        format!(
            "could not read model at {}: {error}. Run `make train` first, or pass --model <path>.",
            config.model_path.display()
        )
    })?;
    let model: Model = serde_json::from_str(&raw_model).map_err(|error| {
        format!(
            "could not parse model at {}: {error}",
            config.model_path.display()
        )
    })?;
    model.validate().map_err(|error| {
        format!(
            "model at {} failed validation: {error}",
            config.model_path.display()
        )
    })?;

    if !config.static_dir.join("index.html").is_file() {
        return Err(format!(
            "dashboard not found at {} (run from the repository or pass --static-dir <path>)",
            config.static_dir.display()
        ));
    }

    let database_url = config.database_url.as_deref().ok_or(
        "DATABASE_URL is not set. Connect a Postgres database to the project, or pass --db <postgres url>.",
    )?;
    let store = Persistence::open(database_url).await?;
    let state = api::AppState::new(
        Arc::new(model),
        demo::demo_cases(),
        Arc::new(store),
        config.static_dir.clone(),
    );
    let app = api::router(state);
    let listener = tokio::net::TcpListener::bind(config.addr)
        .await
        .map_err(|error| format!("could not bind to {}: {error}", config.addr))?;

    tracing::info!("Aegis API listening on http://{}", config.addr);
    tracing::info!(
        "Dashboard: http://localhost:{} | model: {} | database: {}",
        config.addr.port(),
        config.model_path.display(),
        "Postgres (DATABASE_URL)"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|error| format!("server error: {error}"))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }

    tracing::info!("shutdown signal received");
}
