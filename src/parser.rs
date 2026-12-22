//! Lightweight planner. Parses and later helps recompose. It does not emit the chunk graph.
//! Default weights: Qwen3-4B-Uncensored Q4_K_M, run by the llama.cpp runtime the program installs.
//! The heuristic parser runs only when `parser.backend = "heuristic"`.

use crate::config::ParserConfig;
use crate::trust::job_is_sensitive;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedJob {
    pub job_type: String, // prefill | batch_score | embeddings | gemm | decode | generate
    pub model: String,
    pub batch: u32,
    pub sequence: u32,
    pub requested_result: String,
    pub sensitive: bool,
    pub prompts: Vec<String>,
    #[serde(default)]
    pub raw: String,
}

pub fn parse_request(raw: &str, sensitive_flag: bool, cfg: &ParserConfig) -> Result<ParsedJob> {
    if cfg.backend == "heuristic" {
        return Ok(parse_heuristic(raw, sensitive_flag));
    }
    if cfg.backend != "llama" {
        anyhow::bail!(
            "parser backend {} is not supported; use llama or the explicit heuristic opt-in",
            cfg.backend
        );
    }
    if !Path::new(&cfg.model_path).exists() {
        anyhow::bail!(
            "parser model is missing at {}. Download it with `torrentai models download --role parser`. The heuristic parser is not used unless parser.backend=heuristic",
            cfg.model_path.display()
        );
    }
    if cfg.llama_cli.is_empty() || !Path::new(&cfg.llama_cli).exists() {
        anyhow::bail!(
            "llama runtime is missing. Run `torrentai runtime install`. The heuristic parser is not used unless parser.backend=heuristic"
        );
    }
    let mut parsed = parse_with_llama(raw, sensitive_flag, cfg).map_err(|e| {
        anyhow::anyhow!(
            "parser model failed: {e:#}. The heuristic parser is not used unless parser.backend=heuristic"
        )
    })?;
    parsed.job_type = normalize_job_type(&parsed.job_type);
    parsed.requested_result = parsed.job_type.clone();
    Ok(parsed)
}

fn normalize_job_type(job_type: &str) -> String {
    match job_type.to_ascii_lowercase().as_str() {
        "embed" | "embedding" | "embeddings" => "embeddings".into(),
        "score" | "batch_score" | "batch-score" => "batch_score".into(),
        "prefill" => "prefill".into(),
        "gemm" | "matmul" => "gemm".into(),
        "decode" => "decode".into(),
        _ => "generate".into(),
    }
}

pub fn parse_heuristic(raw: &str, sensitive_flag: bool) -> ParsedJob {
    let lower = raw.to_ascii_lowercase();
    let job_type = if lower.contains("decode") {
        "decode"
    } else if lower.contains("gemm") || lower.contains("matmul") || lower.contains("matrix") {
        "gemm"
    } else if lower.contains("embed") {
        "embeddings"
    } else if lower.contains("score") || lower.contains("batch") {
        "batch_score"
    } else if lower.contains("prefill") {
        "prefill"
    } else {
        "generate"
    };
    let model = if lower.contains("qwen3-14b") || lower.contains("14b") {
        "qwen3-14b-abliterated-q6k"
    } else if lower.contains("qwen3-4b") || lower.contains("4b") {
        "qwen3-4b-uncensored-q4km"
    } else {
        "tiny-open-v1"
    };
    let prompts = split_prompts(raw);
    let batch = prompts.len().max(1) as u32;
    let sequence = prompts
        .iter()
        .map(|p| p.split_whitespace().count() as u32)
        .max()
        .unwrap_or(1)
        .max(1);
    ParsedJob {
        job_type: job_type.into(),
        model: model.into(),
        batch,
        sequence,
        requested_result: job_type.into(),
        sensitive: job_is_sensitive(sensitive_flag, raw),
        prompts,
        raw: raw.to_string(),
    }
}

fn split_prompts(raw: &str) -> Vec<String> {
    if let Some(idx) = raw.find(':') {
        let rest = raw[idx + 1..].trim();
        if rest.contains('|') {
            return rest
                .split('|')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
        if !rest.is_empty() {
            return vec![rest.to_string()];
        }
    }
    vec![raw.trim().to_string()]
}

fn parse_with_llama(raw: &str, sensitive_flag: bool, cfg: &ParserConfig) -> Result<ParsedJob> {
    let prompt = format!(
        "Parse the job. Reply with JSON only, keys job_type, model, batch, sequence, requested_result, sensitive, prompts.\nJob: {raw}\n"
    );
    let out = Command::new(&cfg.llama_cli)
        .args([
            "-m",
            cfg.model_path.to_str().unwrap_or(""),
            "-p",
            &prompt,
            "-n",
            "256",
            "-c",
            &cfg.n_ctx.to_string(),
            "-t",
            &cfg.threads.to_string(),
            "--temp",
            "0",
            "-ngl",
            "0",
            "--no-display-prompt",
            "-st",
            "--reasoning",
            "off",
            "--json-schema",
            r#"{"type":"object","properties":{"job_type":{"type":"string"},"model":{"type":"string"},"batch":{"type":"integer"},"sequence":{"type":"integer"},"requested_result":{"type":"string"},"sensitive":{"type":"boolean"},"prompts":{"type":"array","items":{"type":"string"}}},"required":["job_type","model","batch","sequence","requested_result","sensitive","prompts"]}"#,
        ])
        .output()?;
    if !out.status.success() && out.stdout.is_empty() {
        anyhow::bail!(
            "llama-cli exited {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let json_start = text.find('{').unwrap_or(0);
    let json_end = text.rfind('}').map(|i| i + 1).unwrap_or(text.len());
    let mut parsed: ParsedJob = serde_json::from_str(&text[json_start..json_end])?;
    parsed.sensitive = parsed.sensitive || job_is_sensitive(sensitive_flag, raw);
    parsed.raw = raw.to_string();
    let listed = split_prompts(raw);
    // The model names the job. The batch items the user listed after ':' stay the batch.
    if parsed.prompts.is_empty() || listed.len() > parsed.prompts.len() {
        parsed.prompts = listed;
    }
    if parsed.batch < parsed.prompts.len() as u32 {
        parsed.batch = parsed.prompts.len() as u32;
    }
    Ok(parsed)
}

pub fn tokenize(text: &str, vocab: u32) -> Vec<u32> {
    text.split_whitespace()
        .map(|w| {
            let mut h = 2166136261u32;
            for b in w.as_bytes() {
                h ^= *b as u32;
                h = h.wrapping_mul(16777619);
            }
            (h % vocab.max(1)).max(1)
        })
        .collect()
}

pub fn recompose(job: &ParsedJob, pieces: &[Vec<u8>]) -> String {
    match job.job_type.as_str() {
        "embeddings" | "batch_score" | "prefill" | "gemm" => {
            let mut lines = Vec::new();
            for (i, p) in pieces.iter().enumerate() {
                let vals = crate::models::bytes_to_f32(p).unwrap_or_default();
                let preview: Vec<String> = vals.iter().take(4).map(|v| format!("{v:.4}")).collect();
                lines.push(format!("chunk {i}: [{}]", preview.join(", ")));
            }
            format!(
                "job_type={} model={} batch={} verified_chunks={}\n{}",
                job.job_type,
                job.model,
                job.batch,
                pieces.len(),
                lines.join("\n")
            )
        }
        "decode" => format!(
            "decode stays local in v1; model={} prompt={}",
            job.model,
            job.prompts.first().cloned().unwrap_or_default()
        ),
        _ => format!(
            "parsed generate job for model {}; {} prompt(s). Distributed decode is local-only in v1; prefill/embed/score chunks were verified.",
            job.model,
            job.prompts.len()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_llama_model_does_not_fall_back() {
        let cfg = ParserConfig {
            backend: "llama".into(),
            llama_cli: "llama-cli".into(),
            model_path: "definitely-missing-parser.gguf".into(),
            n_ctx: 512,
            threads: 1,
        };
        let err = parse_request("embed hello", false, &cfg).unwrap_err().to_string();
        assert!(err.contains("parser model is missing"), "{err}");
    }

    #[test]
    fn heuristic_parse_does_not_emit_chunks() {
        let j = parse_heuristic("Embed these prompts with tiny-open-v1: alpha beta | gamma", false);
        assert_eq!(j.job_type, "embeddings");
        assert_eq!(j.batch, 2);
        assert_eq!(j.model, "tiny-open-v1");
        assert!(!j.sensitive);
    }

    #[test]
    fn sensitive_prompt_is_marked() {
        let j = parse_heuristic("this job is sensitive: secret", false);
        assert!(j.sensitive);
    }
}
