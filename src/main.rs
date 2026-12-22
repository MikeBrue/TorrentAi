use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use torrentai::agent::{heartbeat_loop, Requester};
use torrentai::catalog::{self, AddRequest};
use torrentai::config::Config;
use torrentai::coordinator::{self, Registry};
use torrentai::identity::Identity;
use torrentai::mcp;
use torrentai::models;
use torrentai::nodemon::{self, ClusterState};
use torrentai::relay::{self, RelayClient};
use torrentai::runtime;
use torrentai::seed::{self, SeedState};
use torrentai::setup::{self, InitOpts};
use torrentai::smoke;
use tokio::sync::Mutex;

#[derive(Parser)]
#[command(name = "torrentai", version, about = "TorrentAI v1 node")]
struct Cli {
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Write a machine config. Use flags for a new machine, or a preset name.
    Init {
        #[arg(long)]
        machine: Option<String>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        role: Option<String>,
        #[arg(long)]
        hostname: Option<String>,
        #[arg(long)]
        coordinator: Option<String>,
        #[arg(long)]
        nodemon: Option<String>,
        /// Peer as name=host or name=host:port. Repeatable.
        #[arg(long = "peer")]
        peers: Vec<String>,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long)]
        load_seed_model: bool,
        #[arg(long)]
        cpu_seed: bool,
        #[arg(long)]
        relay: Option<String>,
    },
    /// Run coordinator, nodemon, seed, and requester from one config.
    Node,
    Coordinator,
    Nodemon,
    Seed,
    Requester,
    /// Run the outbound-only blind relay.
    Relay {
        #[arg(long, default_value = "0.0.0.0")]
        bind: String,
        #[arg(long, default_value_t = 7440)]
        port: u16,
        /// Other meeting point as host:port. Repeatable. Relays exchange signed announcements.
        #[arg(long = "exchange")]
        exchange: Vec<String>,
    },
    /// Print this node's public key and relay route, the pair a person can give to someone else.
    Share,
    /// Submit one job and print the verified result.
    Job {
        task: String,
        #[arg(long)]
        sensitive: bool,
        #[arg(long)]
        model: Option<String>,
    },
    Mcp {
        #[arg(long)]
        http: bool,
    },
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },
    Runtime {
        #[command(subcommand)]
        cmd: RuntimeCmd,
    },
    /// Mark a peer trusted by its Ed25519 public key.
    Trust {
        ed25519: String,
    },
    /// Print this node's Ed25519 public key.
    Identity,
    /// Show stored models advertised in the coordinator directory.
    Directory,
    /// Local loopback smoke test. Does not download multi-GB models.
    Smoke {
        #[arg(long)]
        two_node: bool,
    },
    /// Print placeholder defaults and pinned model hashes.
    Doctor,
}

#[derive(Subcommand)]
enum RuntimeCmd {
    Install {
        #[arg(long)]
        gpu: bool,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    InstallFixture,
    Download {
        #[arg(long)]
        role: Option<String>,
    },
    /// Add a model from Hugging Face or another verified web address.
    Add {
        #[arg(long)]
        name: String,
        #[arg(long)]
        hf: Option<String>,
        #[arg(long)]
        file: Option<String>,
        #[arg(long)]
        url: Option<String>,
        /// Expected SHA-256 from the source checksum or a pinned catalog.
        #[arg(long)]
        sha256: Option<String>,
        #[arg(long)]
        bytes: Option<u64>,
    },
    /// Add a local GGUF. Requires --sha256 unless you use `models seed`.
    AddLocal {
        #[arg(long)]
        name: String,
        #[arg(long)]
        path: PathBuf,
        #[arg(long)]
        sha256: Option<String>,
    },
    /// Seed a new open-weight model and record its computed manifest.
    Seed {
        #[arg(long)]
        name: String,
        #[arg(long)]
        path: PathBuf,
    },
    /// Fetch a verified model from seeds that already hold it.
    Fetch {
        #[arg(long)]
        name: String,
        #[arg(long)]
        sha256: String,
        #[arg(long)]
        model_id: Option<String>,
    },
    /// Print the stored split description for a verified model.
    Split {
        #[arg(long)]
        name: String,
    },
    List,
    Verify {
        path: PathBuf,
    },
    InspectGguf {
        path: PathBuf,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();
    let cli = Cli::parse();
    match cli.cmd {
        Command::Init {
            machine,
            name,
            role,
            hostname,
            coordinator,
            nodemon,
            peers,
            data_dir,
            load_seed_model,
            cpu_seed,
            relay,
        } => cmd_init(InitOpts {
            machine,
            name,
            role,
            hostname,
            coordinator,
            nodemon,
            peers,
            data_dir: data_dir.unwrap_or_else(|| PathBuf::from(".torrentai")),
            load_seed_model,
            cpu_seed,
            relay,
        }),
        Command::Smoke { two_node } => {
            let report = smoke::run(two_node).await?;
            print!("{report}");
            Ok(())
        }
        Command::Doctor => {
            print_doctor();
            Ok(())
        }
        Command::Relay {
            bind,
            port,
            exchange,
        } => {
            let exchange_secs = cli
                .config
                .as_ref()
                .and_then(|p| Config::load(p).ok())
                .map(|c| c.placeholders.announce_exchange_secs)
                .unwrap_or(30);
            relay::serve_meeting(bind, port, Identity::generate(), exchange, exchange_secs).await
        }
        other => {
            let mut cfg = load_cfg(cli.config)?;
            resolve_runtime(&mut cfg);
            run_with_cfg(cfg, other).await
        }
    }
}

fn cmd_init(opts: InitOpts) -> Result<()> {
    if opts.machine.is_none() && opts.name.is_none() && opts.coordinator.is_none() {
        bail!(
            "init needs --machine gpu-node|cpu-node|requester|loopback, or --name and --coordinator for a new machine"
        );
    }
    let cfg = setup::build_config(&opts)?;
    std::fs::create_dir_all(&cfg.node.data_dir)?;
    std::fs::create_dir_all(&cfg.models.store_dir)?;
    let path = cfg.node.data_dir.join("torrentai.toml");
    cfg.save(&path)?;
    let identity = Identity::load_or_create(&cfg.node.data_dir.join("identity.key"))?;
    println!("wrote {}", path.display());
    println!("hostname {}", cfg.node.hostname);
    println!("ed25519 {}", identity.public_hex());
    println!("trust a peer with: torrentai --config {} trust <ed25519>", path.display());
    Ok(())
}

fn load_cfg(path: Option<PathBuf>) -> Result<Config> {
    let path = path.unwrap_or_else(|| PathBuf::from(".torrentai/torrentai.toml"));
    Config::load(&path)
}

fn resolve_runtime(cfg: &mut Config) {
    if cfg.parser.llama_cli.is_empty() || cfg.parser.llama_cli == "llama-cli" {
        let installed = runtime::llama_cli_path(&cfg.node.data_dir);
        if installed.exists() {
            cfg.parser.llama_cli = installed.to_string_lossy().into_owned();
        }
    }
}

async fn run_with_cfg(cfg: Config, cmd: Command) -> Result<()> {
    std::fs::create_dir_all(&cfg.node.data_dir)?;
    std::fs::create_dir_all(&cfg.models.store_dir)?;
    let identity = Identity::load_or_create(&cfg.node.data_dir.join("identity.key"))?;
    match cmd {
        Command::Node => run_node(cfg, identity).await,
        Command::Coordinator => {
            let registry = Arc::new(Mutex::new(Registry::default()));
            let live = registry.lock().await.live.clone();
            tokio::spawn(torrentai::discovery::exchange_loop(
                identity.clone(),
                live,
                cfg.network.meeting_peers.clone(),
                cfg.placeholders.announce_exchange_secs,
            ));
            coordinator::serve(
                cfg.network.bind.clone(),
                cfg.network.coordinator_port,
                identity,
                registry,
            )
            .await
        }
        Command::Nodemon => {
            let state = Arc::new(Mutex::new(ClusterState::default()));
            nodemon::serve_usage(
                cfg.network.bind.clone(),
                cfg.network.usage_port,
                identity,
                state,
                cfg.placeholders.usage_tick_ms,
            )
            .await
        }
        Command::Seed => {
            if !cfg.models.store_dir.join("tiny-open-v1/manifest.json").exists() {
                seed::install_fixture(&cfg)?;
            }
            let state = Arc::new(Mutex::new(SeedState::load(cfg.clone(), identity.clone())?));
            tokio::spawn(heartbeat_loop(cfg.clone(), identity.clone(), state.clone()));
            spawn_relay_accept(cfg, identity, state.clone()).await?;
            seed::serve(state).await
        }
        Command::Requester => {
            println!("requester ready; use `torrentai job` or `torrentai mcp`");
            println!("ed25519 {}", identity.public_hex());
            tokio::signal::ctrl_c().await?;
            Ok(())
        }
        Command::Job {
            task,
            sensitive,
            model,
        } => {
            if !cfg.models.store_dir.join("tiny-open-v1/manifest.json").exists() {
                seed::install_fixture(&cfg)?;
            }
            let req = Requester::new(cfg, identity);
            let job_id = req.submit(&task, sensitive, model.as_deref()).await?;
            let st = req.status(&job_id).await.unwrap();
            if let Some(err) = st.error {
                bail!("{err}");
            }
            println!("job_id={job_id}");
            println!("{}", st.result.unwrap_or_default());
            Ok(())
        }
        Command::Mcp { http } => {
            if !cfg.models.store_dir.join("tiny-open-v1/manifest.json").exists() {
                seed::install_fixture(&cfg)?;
            }
            let req = Arc::new(Requester::new(cfg.clone(), identity));
            if http {
                mcp::serve_http(
                    req,
                    cfg.mcp.http_bind.clone(),
                    cfg.mcp.http_port,
                    cfg.mcp.bearer_token.clone(),
                )
                .await
            } else {
                mcp::serve_stdio(req).await
            }
        }
        Command::Runtime { cmd } => match cmd {
            RuntimeCmd::Install { gpu } => {
                let path = runtime::install(&cfg.node.data_dir, gpu).await?;
                println!("runtime {}", path.display());
                Ok(())
            }
        },
        Command::Trust { ed25519 } => {
            let mut cfg = cfg;
            if ed25519.len() != 64 || !ed25519.chars().all(|c| c.is_ascii_hexdigit()) {
                bail!("trust expects a 64-character Ed25519 public key");
            }
            if !cfg.trust.trusted_keys.iter().any(|k| k.eq_ignore_ascii_case(&ed25519)) {
                cfg.trust.trusted_keys.push(ed25519.to_ascii_lowercase());
            }
            let path = cfg.node.data_dir.join("torrentai.toml");
            cfg.save(&path)?;
            println!("trusted {ed25519}");
            Ok(())
        }
        Command::Identity => {
            println!("{}", identity.public_hex());
            Ok(())
        }
        Command::Share => {
            let route = torrentai::discovery::relay_route_for(&cfg);
            println!("{}", torrentai::discovery::share_pair(&identity, &route));
            Ok(())
        }
        Command::Directory => {
            let mut nodes = coordinator::lookup(
                &cfg.network.coordinator,
                cfg.network.coordinator_port,
                &identity,
                "",
            )
            .await
            .unwrap_or_default();
            if nodes.is_empty() {
                if let Ok(anns) =
                    torrentai::discovery::pull_from_bootstrap(&cfg, &identity, &[]).await
                {
                    for ann in anns {
                        nodes.push(torrentai::discovery::descriptor_from_announcement(&ann));
                    }
                }
            }
            if nodes.is_empty() {
                println!("directory empty");
            }
            for node in nodes {
                println!(
                    "node {} key={} host={} relay={}",
                    node.node_id, node.ed25519_public, node.listen_host, node.relay_route
                );
                println!(
                    "  gpu {} total_mb={} free_mb={} reserved_mb={} used_reserved_mb={} free_reserved_mb={}",
                    node.gpu_model,
                    node.vram_mb,
                    node.vram_free_mb,
                    node.reserved_vram_mb,
                    node.used_reserved_vram_mb,
                    node.free_reserved_vram_mb
                );
                for m in node.stored_models {
                    println!(
                        "  model {} id={} precision={} bytes={} hot={}",
                        m.name, m.model_id_hex, m.precision, m.bytes, m.hot_in_memory
                    );
                }
            }
            Ok(())
        }
        Command::Models { cmd } => match cmd {
            ModelsCmd::InstallFixture => {
                let m = seed::install_fixture(&cfg)?;
                println!("fixture model_id={}", m.model_id_hex());
                Ok(())
            }
            ModelsCmd::Download { role } => {
                for pin in &cfg.models.seed_models {
                    if let Some(r) = &role {
                        if &pin.role != r {
                            continue;
                        }
                    }
                    if pin.role == "seed" && !cfg.resources.load_seed_model {
                        println!("skipping {} on this machine (load_seed_model=false)", pin.filename);
                        continue;
                    }
                    let dest = cfg.models.store_dir.join(&pin.filename);
                    println!("downloading {} ...", pin.filename);
                    models::download_pinned(&pin.repo, &pin.filename, &dest, pin.bytes, &pin.sha256)
                        .await?;
                    let manifest = catalog::install_verified(
                        &cfg.models.store_dir,
                        &pin.name,
                        &dest,
                        &pin.sha256,
                        &format!("pinned:{}", pin.repo),
                    )?;
                    println!(
                        "verified {} model_id={} content={}",
                        dest.display(),
                        manifest.model_id_hex(),
                        manifest.content_hash
                    );
                }
                Ok(())
            }
            ModelsCmd::Add {
                name,
                hf,
                file,
                url,
                sha256,
                bytes,
            } => {
                let manifest = catalog::add_external(
                    &cfg,
                    &identity,
                    AddRequest {
                        name,
                        hf_repo: hf,
                        filename: file,
                        url,
                        sha256,
                        bytes,
                    },
                )
                .await?;
                print_manifest(&manifest);
                Ok(())
            }
            ModelsCmd::AddLocal { name, path, sha256 } => {
                let manifest = catalog::add_local(&cfg, &name, &path, sha256.as_deref())?;
                print_manifest(&manifest);
                Ok(())
            }
            ModelsCmd::Seed { name, path } => {
                let manifest = catalog::seed_new(&cfg, &name, &path)?;
                print_manifest(&manifest);
                println!("split description stored; start or wait for the node heartbeat to advertise it");
                Ok(())
            }
            ModelsCmd::Fetch {
                name,
                sha256,
                model_id,
            } => {
                let manifest =
                    catalog::fetch_from_seeds(&cfg, &identity, &name, &sha256, model_id.as_deref())
                        .await?;
                print_manifest(&manifest);
                Ok(())
            }
            ModelsCmd::Split { name } => {
                let manifest = catalog::split_description(&cfg.models.store_dir, &name)?;
                print_manifest(&manifest);
                println!("layers={}", manifest.layers.len());
                println!("tensors={}", manifest.tensors.len());
                Ok(())
            }
            ModelsCmd::List => {
                for entry in catalog::load_catalog(&cfg.models.store_dir).models {
                    println!(
                        "{} verified={} precision={} hash={} source={}",
                        entry.name, entry.verified, entry.precision, entry.content_hash, entry.source
                    );
                }
                Ok(())
            }
            ModelsCmd::Verify { path } => {
                if path.is_dir() {
                    let m = models::verify_stored_model(&path, None)?;
                    println!("ok model_id={}", m.model_id_hex());
                } else {
                    let (bytes, hash) = models::sha256_file(&path)?;
                    println!("bytes={bytes} sha256={hash}");
                }
                Ok(())
            }
            ModelsCmd::InspectGguf { path } => {
                let meta = models::read_gguf_meta(&path)?;
                println!(
                    "gguf v{} arch={} layers={} hidden={} tensors={} name={}",
                    meta.version, meta.architecture, meta.n_layers, meta.hidden_size, meta.n_tensors, meta.name
                );
                Ok(())
            }
        },
        _ => bail!("command needs a config"),
    }
}

fn print_manifest(manifest: &models::ModelManifest) {
    println!("model_id={}", manifest.model_id_hex());
    println!("content_hash={}", manifest.content_hash);
    println!("architecture={}", manifest.architecture_id);
    println!("precision={}", manifest.precision);
    println!("layers={}", manifest.architecture.n_layers);
}

async fn spawn_relay_accept(
    cfg: Config,
    identity: Identity,
    state: Arc<Mutex<SeedState>>,
) -> Result<()> {
    if !cfg.network.relay_enabled || cfg.network.relay_addr.is_empty() {
        return Ok(());
    }
    let client = match RelayClient::connect(&cfg.network.relay_addr, identity.public_bytes()).await {
        Ok(client) => client,
        Err(e) => {
            tracing::warn!("relay unreachable, local jobs continue: {e:#}");
            return Ok(());
        }
    };
    tokio::spawn(async move {
        while let Some(stream) = client.accept().await {
            let identity = identity.clone();
            let state = state.clone();
            tokio::spawn(async move {
                if let Err(e) = seed::handle(stream, identity, state).await {
                    tracing::warn!("relay seed session: {e:#}");
                }
            });
        }
    });
    Ok(())
}

async fn run_node(cfg: Config, identity: Identity) -> Result<()> {
    if !cfg.models.store_dir.join("tiny-open-v1/manifest.json").exists() {
        seed::install_fixture(&cfg)?;
    }
    let role = cfg.node.role.clone();
    let hosts_control = role == "coordinator"
        || cfg.network.coordinator == cfg.node.hostname
        || cfg.node.hostname == "127.0.0.1";
    if hosts_control {
        let registry = Arc::new(Mutex::new(Registry::default()));
        let live = registry.lock().await.live.clone();
        tokio::spawn(torrentai::discovery::exchange_loop(
            identity.clone(),
            live,
            cfg.network.meeting_peers.clone(),
            cfg.placeholders.announce_exchange_secs,
        ));
        let id = identity.clone();
        let bind = cfg.network.bind.clone();
        let port = cfg.network.coordinator_port;
        tokio::spawn(async move {
            let _ = coordinator::serve(bind, port, id, registry).await;
        });
        let state = Arc::new(Mutex::new(ClusterState::default()));
        let id = identity.clone();
        let bind = cfg.network.bind.clone();
        let port = cfg.network.usage_port;
        let tick = cfg.placeholders.usage_tick_ms;
        tokio::spawn(async move {
            let _ = nodemon::serve_usage(bind, port, id, state, tick).await;
        });
    }
    if role == "seed" || role == "both" || role == "coordinator" {
        let state = Arc::new(Mutex::new(SeedState::load(cfg.clone(), identity.clone())?));
        tokio::spawn(heartbeat_loop(cfg.clone(), identity.clone(), state.clone()));
        spawn_relay_accept(cfg.clone(), identity.clone(), state.clone()).await?;
        tokio::spawn(seed::serve(state));
    }
    println!(
        "torrentai node {} role={} data={} usage={} coordinator={} ed25519={}",
        cfg.node.name,
        cfg.node.role,
        cfg.network.data_port,
        cfg.network.usage_port,
        cfg.network.coordinator_port,
        identity.public_hex()
    );
    tokio::signal::ctrl_c().await?;
    Ok(())
}

fn print_doctor() {
    println!("TorrentAI v1 doctor");
    println!("parser: {} / {} ({} bytes) sha256={}", torrentai::config::PARSER_REPO, torrentai::config::PARSER_FILE, torrentai::config::PARSER_BYTES, torrentai::config::PARSER_SHA256);
    println!("seed:   {} / {} ({} bytes) sha256={}", torrentai::config::SEED_REPO, torrentai::config::SEED_FILE, torrentai::config::SEED_BYTES, torrentai::config::SEED_SHA256);
    println!("runtime: llama.cpp {}", runtime::LLAMA_TAG);
    match torrentai::gpu::detect() {
        Some(gpu) => println!(
            "gpu: {} total_mb={} free_mb={}",
            gpu.name, gpu.total_mb, gpu.free_mb
        ),
        None => println!("gpu: none detected; reserved VRAM stays 0 and execution stays on the CPU"),
    }
    println!("placeholders:");
    let p = torrentai::config::PlaceholderConfig::default();
    println!("  debt ratios ahead/behind/restricted/local_only = {}/{}/{}/{}", p.debt_ahead_ratio, p.debt_behind_ratio, p.debt_restricted_ratio, p.debt_local_only_ratio);
    println!("  debt_grace_flops = {}", p.debt_grace_flops);
    println!("  directory_refresh_secs = {}", p.directory_refresh_secs);
    println!("  announce_exchange_secs = {}", p.announce_exchange_secs);
    println!("  noise_inside_quic = {}", p.noise_inside_quic);
    println!("  chunk_memory_tier_gib = {}", p.chunk_memory_tier_gib);
    println!("  backpressure_queue_threshold = {}", p.backpressure_queue_threshold);
    println!("{}", torrentai::noise::relay_status());
}
