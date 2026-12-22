//! Loopback and two-node smoke: parse, split, compute, verify, reassemble.

use crate::agent::{heartbeat_loop, Requester};
use crate::config::Config;
use crate::coordinator::{self, Registry};
use crate::identity::Identity;
use crate::nodemon::{self, ClusterState};
use crate::seed::{self, SeedState};
use anyhow::{bail, Result};
use std::sync::Arc;
use tokio::sync::Mutex;

pub async fn run(two_node: bool) -> Result<String> {
    let base = std::env::temp_dir().join(format!("torrentai-smoke-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base)?;

    let coord_port = 17422;
    let usage_port = 17421;
    let seed_port = 17420;
    let req_data_port = 17430;

    let mut seed_cfg = Config::loopback(base.join("seed"));
    seed_cfg.node.hostname = "127.0.0.1".into();
    seed_cfg.node.name = "smoke-seed".into();
    seed_cfg.network.bind = "127.0.0.1".into();
    seed_cfg.network.data_port = seed_port;
    seed_cfg.network.usage_port = usage_port;
    seed_cfg.network.coordinator = "127.0.0.1".into();
    seed_cfg.network.coordinator_port = coord_port;
    seed_cfg.network.nodemon = "127.0.0.1".into();
    seed_cfg.network.nodemon_port = usage_port;
    seed_cfg.resources.reserved_ram_mb = 512;
    seed_cfg.resources.cpu_seed = true;
    seed_cfg.parser.backend = "heuristic".into();
    seed_cfg.trust.mutual_tailnet_trust = false;

    let mut req_cfg = seed_cfg.clone();
    req_cfg.node.data_dir = base.join("requester");
    req_cfg.node.name = "smoke-requester".into();
    req_cfg.models.store_dir = req_cfg.node.data_dir.join("models");
    req_cfg.network.data_port = req_data_port;
    req_cfg.parser.model_path = req_cfg.models.store_dir.join(crate::config::PARSER_FILE);
    req_cfg.parser.backend = "heuristic".into();

    seed::install_fixture(&seed_cfg)?;
    seed::install_fixture(&req_cfg)?;

    let coord_id = Identity::generate();
    let seed_id = Identity::load_or_create(&seed_cfg.node.data_dir.join("identity.key"))?;
    let req_id = Identity::load_or_create(&req_cfg.node.data_dir.join("identity.key"))?;
    let nodemon_id = Identity::generate();

    let registry = Arc::new(Mutex::new(Registry::default()));
    let cluster = Arc::new(Mutex::new(ClusterState::default()));

    let coord_id_c = coord_id.clone();
    let registry_c = registry.clone();
    tokio::spawn(async move {
        let _ = coordinator::serve("127.0.0.1".into(), coord_port, coord_id_c, registry_c).await;
    });
    let nodemon_id_c = nodemon_id.clone();
    let cluster_c = cluster.clone();
    tokio::spawn(async move {
        let _ = nodemon::serve_usage("127.0.0.1".into(), usage_port, nodemon_id_c, cluster_c, 250).await;
    });

    // Direct path requires the verified Ed25519 key plus an explicit trusted flag.
    req_cfg.trust.trusted_keys = vec![seed_id.public_hex()];
    seed_cfg.trust.trusted_keys = vec![req_id.public_hex()];
    let seed_state = Arc::new(Mutex::new(SeedState::load(seed_cfg.clone(), seed_id.clone())?));
    let cap = seed_state.lock().await.descriptor();
    let seed_state_c = seed_state.clone();
    tokio::spawn(async move {
        let _ = seed::serve(seed_state_c).await;
    });

    // Give listeners a moment, then register.
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;
    coordinator::register("127.0.0.1", coord_port, &seed_id, &cap).await?;
    tokio::spawn(heartbeat_loop(
        seed_cfg.clone(),
        seed_id.clone(),
        seed_state.clone(),
    ));

    let requester = Requester::new(req_cfg, req_id);
    let task = "Embed these prompts with tiny-open-v1: alpha beta | gamma delta";
    let job_id = requester.submit(task, false, Some("tiny-open-v1")).await?;
    let status = requester
        .status(&job_id)
        .await
        .ok_or_else(|| anyhow::anyhow!("missing job"))?;
    if let Some(err) = status.error {
        bail!("smoke job failed: {err}");
    }
    let result = status.result.unwrap_or_default();
    if !result.contains("verified_chunks=2") {
        bail!("expected two verified chunks, got: {result}");
    }
    let remote = requester.remote_chunks.load(std::sync::atomic::Ordering::Relaxed);
    if remote < 2 {
        bail!(
            "expected both chunks to run on the remote seed, remote={remote} local={}",
            requester.local_chunks.load(std::sync::atomic::Ordering::Relaxed)
        );
    }

    // Sensitive job may run because the seed's verified key was explicitly trusted.
    let sens = requester
        .submit("Embed this sensitive job: alpha | beta", true, Some("tiny-open-v1"))
        .await?;
    let sens_status = requester.status(&sens).await.unwrap();
    if sens_status.error.is_some() {
        bail!("sensitive smoke failed: {:?}", sens_status.error);
    }

    let mode = if two_node { "two-node" } else { "loopback" };
    Ok(format!(
        "smoke {mode} ok\njob_id={job_id}\nparsed=embeddings model=tiny-open-v1\nremote_chunks={remote}\n{result}\nsensitive_job={sens}\n"
    ))
}
