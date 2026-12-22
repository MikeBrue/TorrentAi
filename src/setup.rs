//! First-run setup. Detects the local hostname and writes a config without hand-editing.

use crate::config::{Config, PeerConfig};
use anyhow::{bail, Result};
use std::path::PathBuf;
use std::process::Command;

pub struct InitOpts {
    pub machine: Option<String>,
    pub name: Option<String>,
    pub role: Option<String>,
    pub hostname: Option<String>,
    pub coordinator: Option<String>,
    pub nodemon: Option<String>,
    pub peers: Vec<String>,
    pub data_dir: PathBuf,
    pub load_seed_model: bool,
    pub cpu_seed: bool,
    pub relay: Option<String>,
}

pub fn detect_hostname() -> String {
    if let Some(dns) = tailscale_dns_name() {
        return dns;
    }
    Command::new("hostname")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "127.0.0.1".into())
}

fn tailscale_dns_name() -> Option<String> {
    let out = Command::new("tailscale")
        .args(["status", "--json"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
    let dns = v.pointer("/Self/DNSName")?.as_str()?.trim_end_matches('.').to_string();
    if dns.is_empty() {
        None
    } else {
        Some(dns)
    }
}

pub fn build_config(opts: &InitOpts) -> Result<Config> {
    if let Some(machine) = &opts.machine {
        let mut cfg = match machine.as_str() {
            "gpu-node" => crate::config::example_gpu_node(opts.data_dir.clone()),
            "cpu-node" => crate::config::example_cpu_node(opts.data_dir.clone()),
            "requester" => crate::config::example_requester(opts.data_dir.clone()),
            "loopback" => Config::loopback(opts.data_dir.clone()),
            other => bail!("unknown machine preset {other}"),
        };
        if let Some(host) = &opts.hostname {
            cfg.node.hostname = host.clone();
        }
        return Ok(cfg);
    }
    let hostname = opts
        .hostname
        .clone()
        .unwrap_or_else(detect_hostname);
    let name = opts.name.clone().unwrap_or_else(|| hostname.clone());
    let role = opts.role.clone().unwrap_or_else(|| "both".into());
    if !matches!(role.as_str(), "requester" | "seed" | "both" | "coordinator") {
        bail!("role must be requester, seed, both, or coordinator");
    }
    let mut cfg = Config::for_machine(
        &name,
        &role,
        opts.data_dir.clone(),
        &hostname,
        0,
        4096,
        opts.load_seed_model,
        opts.cpu_seed,
    );
    let coord = opts
        .coordinator
        .clone()
        .unwrap_or_else(|| hostname.clone());
    let (ch, cp) = split_host_port(&coord, 7422);
    cfg.network.coordinator = ch;
    cfg.network.coordinator_port = cp;
    let nodemon = opts.nodemon.clone().unwrap_or_else(|| coord.clone());
    let (nh, np) = split_host_port(&nodemon, 7421);
    cfg.network.nodemon = nh;
    cfg.network.nodemon_port = np;
    cfg.network.peers = opts
        .peers
        .iter()
        .map(|p| parse_peer(p))
        .collect::<Result<Vec<_>>>()?;
    if let Some(relay) = &opts.relay {
        cfg.network.relay_enabled = true;
        cfg.network.relay_addr = relay.clone();
    }
    cfg.trust.mutual_tailnet_trust = false;
    cfg.trust.trusted_names.clear();
    cfg.parser.backend = "llama".into();
    Ok(cfg)
}

fn split_host_port(spec: &str, default_port: u16) -> (String, u16) {
    if let Some((h, p)) = spec.rsplit_once(':') {
        if let Ok(port) = p.parse() {
            return (h.to_string(), port);
        }
    }
    (spec.to_string(), default_port)
}

fn parse_peer(spec: &str) -> Result<PeerConfig> {
    // name=host or name=host:port
    let (name, hostport) = spec
        .split_once('=')
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .unwrap_or_else(|| (spec.to_string(), spec.to_string()));
    let (host, port) = split_host_port(&hostport, 7420);
    Ok(PeerConfig {
        name,
        host,
        data_port: port,
        usage_port: 7421,
        trusted: false,
        ed25519: String::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_init_does_not_trust_by_name() {
        let opts = InitOpts {
            machine: None,
            name: Some("fresh-node".into()),
            role: Some("both".into()),
            hostname: Some("fresh.example".into()),
            coordinator: Some("coord.example:7422".into()),
            nodemon: Some("coord.example:7421".into()),
            peers: vec!["other=other.example".into()],
            data_dir: PathBuf::from("/tmp/tai-init"),
            load_seed_model: false,
            cpu_seed: true,
            relay: Some("relay.example:7440".into()),
        };
        let cfg = build_config(&opts).unwrap();
        assert_eq!(cfg.node.name, "fresh-node");
        assert_eq!(cfg.network.coordinator, "coord.example");
        assert_eq!(cfg.parser.backend, "llama");
        assert!(!cfg.trust.mutual_tailnet_trust);
        assert!(cfg.trust.trusted_keys.is_empty());
        assert!(cfg.network.relay_enabled);
        assert_eq!(cfg.network.peers[0].host, "other.example");
        assert!(!cfg.network.peers[0].trusted);
    }

    #[test]
    fn example_presets_use_placeholder_hosts() {
        let gpu = crate::config::example_gpu_node(PathBuf::from("/tmp/tai-gpu"));
        let cpu = crate::config::example_cpu_node(PathBuf::from("/tmp/tai-cpu"));
        let requester = crate::config::example_requester(PathBuf::from("/tmp/tai-req"));
        for cfg in [&gpu, &cpu, &requester] {
            assert_eq!(cfg.node.name, "node-a");
            assert_eq!(cfg.node.hostname, "node-a.example");
            assert_eq!(cfg.network.coordinator, "coord.example");
            assert_eq!(cfg.network.peers[0].host, "other.example");
            assert_eq!(cfg.network.bootstrap[0].addr, "coord.example:7422");
            assert_eq!(cfg.network.bootstrap[1].addr, "relay.example:7440");
        }
        assert!(!gpu.resources.cpu_seed);
        assert!(cpu.resources.cpu_seed);
        assert_eq!(requester.node.role, "requester");
    }
}
