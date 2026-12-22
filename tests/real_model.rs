//! Optional real-model check. Skips unless TORRENTAI_REAL_GGUF points at a Qwen3 GGUF.

use torrentai::allowlist::OPCODE_EMBED;
use torrentai::models::manifest_from_gguf;
use torrentai::qwen::{execute_qwen, QwenModel};

#[test]
fn real_qwen3_embed_if_present() {
    let Ok(path) = std::env::var("TORRENTAI_REAL_GGUF") else {
        eprintln!("skip: TORRENTAI_REAL_GGUF not set");
        return;
    };
    let path = std::path::PathBuf::from(path);
    if !path.exists() {
        eprintln!("skip: {} missing", path.display());
        return;
    }
    let manifest = manifest_from_gguf(&path, "real").expect("manifest");
    assert_eq!(manifest.architecture_id, "qwen3");
    let model = QwenModel::load(&path).expect("load");
    let mut input = Vec::new();
    for t in [1u32, 2, 3, 4] {
        input.extend_from_slice(&t.to_le_bytes());
    }
    let out = execute_qwen(
        &model,
        &manifest,
        OPCODE_EMBED,
        0,
        manifest.architecture.n_layers as u16,
        &[4],
        &input,
    )
    .expect("embed");
    let vals = torrentai::models::bytes_to_f32(&out.data).expect("f32");
    assert_eq!(vals.len(), manifest.architecture.hidden_size as usize);
    assert!(vals.iter().all(|v| v.is_finite()), "non-finite embedding");
    let again = execute_qwen(
        &model,
        &manifest,
        OPCODE_EMBED,
        0,
        manifest.architecture.n_layers as u16,
        &[4],
        &input,
    )
    .expect("embed again");
    assert_eq!(out.data, again.data);
    eprintln!(
        "real embed ok layers={} hidden={} precision={} first={:.5}",
        manifest.architecture.n_layers, manifest.architecture.hidden_size, manifest.precision, vals[0]
    );
}
