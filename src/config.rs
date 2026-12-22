//! Node configuration, including clearly marked placeholder defaults for undecided spec items.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const PARSER_REPO: &str = "mradermacher/Qwen3-4B-Uncensored-GGUF";
pub const PARSER_FILE: &str = "Qwen3-4B-Uncensored.Q4_K_M.gguf";
pub const PARSER_BYTES: u64 = 2_497_281_152;
pub const PARSER_SHA256: &str = "068a85dc9ccd9c66e4aca6b07d600e136ae859be7311bec6c09e48d68f4e0975";

pub const SEED_REPO: &str = "bartowski/huihui-ai_Qwen3-14B-abliterated-GGUF";
pub const SEED_FILE: &str = "huihui-ai_Qwen3-14B-abliterated-Q6_K.gguf";
pub const SEED_BYTES: u64 = 12_121_933_888;
pub const SEED_SHA256: &str = "d449c72782138a8e0e3c799862812571e342c25959387df0e6c2d300fdac5dfb";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub node: NodeConfig,
    pub network: NetworkConfig,
    pub resources: ResourceConfig,
    pub models: ModelConfig,
    pub parser: ParserConfig,
    pub mcp: McpConfig,
    pub placeholders: PlaceholderConfig,
    pub trust: TrustConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeConfig {
    pub name: String,
    pub role: String, // requester | seed | both | coordinator
    pub data_dir: PathBuf,
    pub hostname: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NetworkConfig {
    pub bind: String,
    pub data_port: u16,
    pub usage_port: u16,
    pub coordinator: String,
    pub coordinator_port: u16,
    pub nodemon: String,
    pub nodemon_port: u16,
    /// Transport label. Trusted peers use QUIC when it opens; otherwise the relay.
    pub transport: String,
    pub peers: Vec<PeerConfig>,
    /// When true, untrusted peers are reached through `relay_addr`. Trusted peers may connect directly.
    pub relay_enabled: bool,
    pub relay_addr: String,
    /// Bootstrap meeting points shipped with a new install. A node connects outbound to one entry.
    #[serde(default)]
    pub bootstrap: Vec<BootstrapEntry>,
    /// Other coordinators or relays that exchange signed announcements with this meeting point.
    #[serde(default)]
    pub meeting_peers: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BootstrapEntry {
    /// `coordinator` or `relay`.
    pub kind: String,
    /// host:port of the meeting point. Placeholder hosts only in shipped configs.
    pub addr: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeerConfig {
    pub name: String,
    pub host: String,
    pub data_port: u16,
    pub usage_port: u16,
    /// Informational only. Trust is decided by `trust.trusted_keys`, not by this flag or the name.
    pub trusted: bool,
    /// Peer's Ed25519 public key, hex. Required before a direct path is used.
    #[serde(default)]
    pub ed25519: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResourceConfig {
    pub reserved_vram_mb: u32,
    pub reserved_ram_mb: u32,
    pub load_seed_model: bool,
    pub cpu_seed: bool,
    /// Informational preset label. Detection uses nvidia-smi, not this field.
    pub gpu_name: String,
    /// Informational preset size. Detection uses free VRAM from nvidia-smi, not this field.
    pub vram_mb: u32,
    pub ram_mb: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelConfig {
    pub store_dir: PathBuf,
    pub seed_models: Vec<PinnedModel>,
    pub auto_download: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PinnedModel {
    pub name: String,
    pub repo: String,
    pub filename: String,
    pub bytes: u64,
    pub sha256: String,
    pub role: String, // parser | seed | fixture
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParserConfig {
    pub backend: String, // heuristic | llama
    pub llama_cli: String,
    pub model_path: PathBuf,
    pub n_ctx: u32,
    pub threads: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct McpConfig {
    pub http_bind: String,
    pub http_port: u16,
    pub bearer_token: String,
}

/// Undecided spec items. Values below are placeholders, not measured policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlaceholderConfig {
    /// PLACEHOLDER: debt-level thresholds. Spec left the cut-points undecided.
    pub debt_ahead_ratio: f64,
    pub debt_behind_ratio: f64,
    pub debt_restricted_ratio: f64,
    pub debt_local_only_ratio: f64,
    /// PLACEHOLDER: received FLOPs a node may take before unpaid debt can force local-only.
    pub debt_grace_flops: f64,
    /// PLACEHOLDER: directory refresh interval in seconds.
    pub directory_refresh_secs: u64,
    /// PLACEHOLDER: how often relays and coordinators exchange signed announcements, in seconds.
    #[serde(default = "default_announce_exchange_secs")]
    pub announce_exchange_secs: u64,
    /// PLACEHOLDER: whether Noise runs inside QUIC. This build keeps the value false: QUIC uses TLS 1.3, and Noise stays on the TCP relay.
    pub noise_inside_quic: bool,
    /// PLACEHOLDER: fused-chunk memory tier in GiB (spec listed 4 / 8 / 16).
    pub chunk_memory_tier_gib: u32,
    /// PLACEHOLDER: queue-depth threshold that triggers backpressure.
    pub backpressure_queue_threshold: u32,
    /// PLACEHOLDER: usage-tick cadence, milliseconds, clamped to 250–1000 by the spec.
    pub usage_tick_ms: u64,
    /// PLACEHOLDER: result-hold ring lifetime, seconds (spec: 30–60).
    pub result_hold_secs: u64,
    /// PLACEHOLDER: work-unit lease, seconds (spec: 15–30).
    pub lease_secs: u64,
    /// PLACEHOLDER: Freivalds relative tolerance for FP32 fixture math.
    pub freivalds_alpha_fp32: f64,
    /// PLACEHOLDER: spot-check relative tolerance for fused chunks.
    pub spot_check_alpha: f64,
    /// PLACEHOLDER: fused spot-check sample rate once a seed is established (spec: 2–5%).
    pub established_audit_rate: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrustConfig {
    /// Ignored for trust decisions. Kept so older configs still load.
    #[serde(default)]
    pub mutual_tailnet_trust: bool,
    /// Names never confer trust. Kept so older configs still load.
    #[serde(default)]
    pub trusted_names: Vec<String>,
    /// Ed25519 public keys, hex, that the user has explicitly marked trusted.
    #[serde(default)]
    pub trusted_keys: Vec<String>,
}

impl TrustConfig {
    pub fn key_trusted(&self, ed25519_hex: &str) -> bool {
        let want = ed25519_hex.to_ascii_lowercase();
        self.trusted_keys
            .iter()
            .any(|k| k.eq_ignore_ascii_case(&want))
    }
}

impl Default for PlaceholderConfig {
    fn default() -> Self {
        Self {
            debt_ahead_ratio: 1.15,
            debt_behind_ratio: 0.85,
            debt_restricted_ratio: 0.50,
            debt_local_only_ratio: 0.25,
            debt_grace_flops: 1.0e12,
            directory_refresh_secs: 30,
            announce_exchange_secs: default_announce_exchange_secs(),
            noise_inside_quic: false,
            chunk_memory_tier_gib: 4,
            backpressure_queue_threshold: 32,
            usage_tick_ms: 250,
            result_hold_secs: 45,
            lease_secs: 20,
            freivalds_alpha_fp32: 1e-4,
            spot_check_alpha: 1e-4,
            established_audit_rate: 0.05,
        }
    }
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let cfg: Config = toml::from_str(&text).context("parse config")?;
        Ok(cfg)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, toml::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn loopback(data_dir: PathBuf) -> Self {
        let mut cfg = Self::for_machine("loopback", "both", data_dir, "127.0.0.1", 0, 4096, true, false);
        // Local loopback talks to the configured coordinator. Tests set bootstrap when they need it.
        cfg.network.bootstrap.clear();
        cfg
    }

    pub fn for_machine(
        name: &str,
        role: &str,
        data_dir: PathBuf,
        hostname: &str,
        reserved_vram_mb: u32,
        reserved_ram_mb: u32,
        load_seed_model: bool,
        cpu_seed: bool,
    ) -> Self {
        let store_dir = data_dir.join("models");
        Self {
            node: NodeConfig {
                name: name.to_string(),
                role: role.to_string(),
                data_dir: data_dir.clone(),
                hostname: hostname.to_string(),
            },
            network: NetworkConfig {
                bind: "0.0.0.0".into(),
                data_port: 7420,
                usage_port: 7421,
                coordinator: "coord.example".into(),
                coordinator_port: 7422,
                nodemon: "coord.example".into(),
                nodemon_port: 7421,
                transport: "tcp-noise-tailscale".into(),
                peers: vec![],
                relay_enabled: false,
                relay_addr: String::new(),
                bootstrap: crate::discovery::shipped_bootstrap(),
                meeting_peers: vec![],
            },
            resources: ResourceConfig {
                reserved_vram_mb,
                reserved_ram_mb,
                load_seed_model,
                cpu_seed,
                gpu_name: if reserved_vram_mb > 0 {
                    "discrete".into()
                } else {
                    "cpu".into()
                },
                vram_mb: reserved_vram_mb,
                ram_mb: reserved_ram_mb,
            },
            models: ModelConfig {
                store_dir,
                seed_models: default_pins(load_seed_model),
                auto_download: false,
            },
            parser: ParserConfig {
                backend: "llama".into(),
                llama_cli: String::new(),
                model_path: data_dir.join("models").join(PARSER_FILE),
                n_ctx: 4096,
                threads: 4,
            },
            mcp: McpConfig {
                http_bind: "127.0.0.1".into(),
                http_port: 7430,
                bearer_token: String::new(),
            },
            placeholders: PlaceholderConfig::default(),
            trust: TrustConfig {
                mutual_tailnet_trust: false,
                trusted_names: vec![],
                trusted_keys: vec![],
            },
        }
    }
}

fn default_announce_exchange_secs() -> u64 {
    30
}

pub fn default_pins(include_seed_14b: bool) -> Vec<PinnedModel> {
    let mut pins = vec![PinnedModel {
        name: "qwen3-4b-uncensored-q4km".into(),
        repo: PARSER_REPO.into(),
        filename: PARSER_FILE.into(),
        bytes: PARSER_BYTES,
        sha256: PARSER_SHA256.into(),
        role: "parser".into(),
    }];
    if include_seed_14b {
        pins.push(PinnedModel {
            name: "qwen3-14b-abliterated-q6k".into(),
            repo: SEED_REPO.into(),
            filename: SEED_FILE.into(),
            bytes: SEED_BYTES,
            sha256: SEED_SHA256.into(),
            role: "seed".into(),
        });
    }
    pins
}

pub fn example_gpu_node(data_dir: PathBuf) -> Config {
    let mut cfg = Config::for_machine(
        "node-a",
        "both",
        data_dir,
        "node-a.example",
        8_192,
        8_192,
        true,
        false,
    );
    cfg.resources.gpu_name = "discrete".into();
    cfg.resources.vram_mb = 0;
    cfg.resources.ram_mb = 16_384;
    cfg.network.peers = example_peers();
    cfg
}

pub fn example_cpu_node(data_dir: PathBuf) -> Config {
    let mut cfg = Config::for_machine(
        "node-a",
        "both",
        data_dir,
        "node-a.example",
        0,
        4_096,
        false,
        true,
    );
    cfg.resources.gpu_name = "cpu".into();
    cfg.resources.vram_mb = 0;
    cfg.resources.ram_mb = 8_192;
    cfg.network.peers = example_peers();
    cfg
}

pub fn example_requester(data_dir: PathBuf) -> Config {
    let mut cfg = Config::for_machine(
        "node-a",
        "requester",
        data_dir,
        "node-a.example",
        0,
        4_096,
        false,
        true,
    );
    cfg.resources.gpu_name = "cpu".into();
    cfg.resources.vram_mb = 0;
    cfg.resources.ram_mb = 8_192;
    cfg.network.peers = example_peers();
    cfg
}

fn example_peers() -> Vec<PeerConfig> {
    vec![PeerConfig {
        name: "other".into(),
        host: "other.example".into(),
        data_port: 7420,
        usage_port: 7421,
        trusted: false,
        ed25519: String::new(),
    }]
}
