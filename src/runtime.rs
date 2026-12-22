//! llama.cpp runtime installed by the program. The user does not install llama-cli by hand.

use crate::models::{download_url, sha256_file};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const LLAMA_TAG: &str = "b13091";

pub struct RuntimePin {
    pub asset: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
}

pub fn pin_for_host(prefer_gpu: bool) -> RuntimePin {
    let windows = cfg!(windows);
    if prefer_gpu && windows {
        RuntimePin {
            asset: "llama-b13091-bin-win-cuda-12.4-x64.zip",
            sha256: "5c55549c9f09bc856a37a351c315f83984adfbd4dd9bbca606625bd8a0e786c5",
            bytes: 0, // size checked by hash; GitHub asset size is recorded in the README
        }
    } else if windows {
        RuntimePin {
            asset: "llama-b13091-bin-win-cpu-x64.zip",
            sha256: "d4cf34a4023eccf66e5983feef1f75431ac48057e79ded63161f5234de620c59",
            bytes: 25_644_574,
        }
    } else if prefer_gpu {
        RuntimePin {
            asset: "llama-b13091-bin-ubuntu-cuda-12.8-x64.tar.gz",
            sha256: "e6c6de4700df298e0efbb7c0e74db7033fe53b60b9582777b350f4b98851964b",
            bytes: 0,
        }
    } else {
        RuntimePin {
            asset: "llama-b13091-bin-ubuntu-x64.tar.gz",
            sha256: "60d2b48694717a06c919b97f0cc3af915c9b9e71e00091c5703fc0b6deaebf6f",
            bytes: 23_835_474,
        }
    }
}

pub fn runtime_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("runtime").join(LLAMA_TAG)
}

pub fn llama_cli_path(data_dir: &Path) -> PathBuf {
    let dir = runtime_dir(data_dir);
    let name = if cfg!(windows) { "llama-cli.exe" } else { "llama-cli" };
    find_named(&dir, name).unwrap_or_else(|| dir.join(name))
}

pub fn llama_tokenize_path(data_dir: &Path) -> PathBuf {
    let dir = runtime_dir(data_dir);
    let name = if cfg!(windows) {
        "llama-tokenize.exe"
    } else {
        "llama-tokenize"
    };
    find_named(&dir, name).unwrap_or_else(|| dir.join(name))
}

fn find_named(dir: &Path, name: &str) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.exists() {
        return Some(direct);
    }
    let nested = dir.join(format!("llama-{LLAMA_TAG}")).join(name);
    if nested.exists() {
        return Some(nested);
    }
    None
}

pub fn gpu_available() -> bool {
    Command::new("nvidia-smi")
        .arg("-L")
        .output()
        .map(|o| o.status.success() && !o.stdout.is_empty())
        .unwrap_or(false)
}

pub async fn install(data_dir: &Path, prefer_gpu: bool) -> Result<PathBuf> {
    let pin = pin_for_host(prefer_gpu && gpu_available());
    let dir = runtime_dir(data_dir);
    let cli = llama_cli_path(data_dir);
    if cli.exists() {
        return Ok(cli);
    }
    fs_create(&dir)?;
    let archive = dir.join(pin.asset);
    let url = format!(
        "https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{}",
        pin.asset
    );
    let bytes = if pin.bytes == 0 { None } else { Some(pin.bytes) };
    download_url(&url, &archive, bytes, pin.sha256)
        .await
        .with_context(|| format!("download runtime {}", pin.asset))?;
    let (got, hash) = sha256_file(&archive)?;
    if hash != pin.sha256 {
        bail!("runtime hash mismatch: {got} bytes {hash}");
    }
    extract(&archive, &dir)?;
    let cli = llama_cli_path(data_dir);
    if !cli.exists() {
        bail!("runtime extracted but {} is missing", cli.display());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&cli)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&cli, perms)?;
    }
    Ok(cli)
}

fn fs_create(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    Ok(())
}

fn extract(archive: &Path, dest: &Path) -> Result<()> {
    let status = if archive.extension().and_then(|s| s.to_str()) == Some("zip")
        || archive.to_string_lossy().ends_with(".zip")
    {
        Command::new("tar")
            .args(["-xf", &archive.to_string_lossy(), "-C", &dest.to_string_lossy()])
            .status()?
    } else {
        Command::new("tar")
            .args(["-xzf", &archive.to_string_lossy(), "-C", &dest.to_string_lossy()])
            .status()?
    };
    if !status.success() {
        bail!("failed to extract {}", archive.display());
    }
    Ok(())
}

pub fn runtime_ready(data_dir: &Path) -> bool {
    llama_cli_path(data_dir).exists()
}
