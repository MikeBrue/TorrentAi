//! MCP server on the lightweight planner. stdio locally; Streamable HTTP on loopback or tailnet with a bearer token.
//! The MCP layer validates tool calls and hands the job to the planner. It does not dispatch chunks.

use crate::agent::Requester;
use crate::debt::DebtLevel;
use anyhow::Result;
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tracing::info;

pub async fn serve_stdio(requester: Arc<Requester>) -> Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let mut lines = stdin.lines();
    let mut stdout = tokio::io::stdout();
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = serde_json::from_str(&line)?;
        let resp = handle_rpc(&requester, req).await;
        let mut out = serde_json::to_vec(&resp)?;
        out.push(b'\n');
        stdout.write_all(&out).await?;
        stdout.flush().await?;
    }
    Ok(())
}

pub async fn serve_http(requester: Arc<Requester>, bind: String, port: u16, token: String) -> Result<()> {
    let listener = TcpListener::bind((bind.as_str(), port)).await?;
    info!("MCP HTTP on {bind}:{port}");
    loop {
        let (mut stream, _) = listener.accept().await?;
        let requester = requester.clone();
        let token = token.clone();
        tokio::spawn(async move {
            let mut buf = vec![0u8; 65536];
            let n = match stream.read(&mut buf).await {
                Ok(n) => n,
                Err(_) => return,
            };
            let req = String::from_utf8_lossy(&buf[..n]);
            if !token.is_empty() {
                let needle = format!("Authorization: Bearer {token}");
                if !req.contains(&needle) {
                    let _ = stream
                        .write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
                        .await;
                    return;
                }
            }
            let body = req.split("\r\n\r\n").nth(1).unwrap_or("{}");
            let parsed: Value = serde_json::from_str(body).unwrap_or(json!({}));
            let resp = handle_rpc(&requester, parsed).await;
            let payload = serde_json::to_vec(&resp).unwrap_or_else(|_| b"{}".to_vec());
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                payload.len()
            );
            let _ = stream.write_all(header.as_bytes()).await;
            let _ = stream.write_all(&payload).await;
        });
    }
}

pub async fn handle_rpc(requester: &Requester, req: Value) -> Value {
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or(json!({}));
    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "torrentai", "version": "0.1.0"},
            "capabilities": {"tools": {}}
        })),
        "tools/list" => Ok(tools_list()),
        "tools/call" => call_tool(requester, &params).await,
        "submit_job" => call_tool(requester, &json!({"name":"submit_job","arguments": params})).await,
        "get_job_status" => call_tool(requester, &json!({"name":"get_job_status","arguments": params})).await,
        "get_cluster_usage" => call_tool(requester, &json!({"name":"get_cluster_usage","arguments": params})).await,
        "cancel_job" => call_tool(requester, &json!({"name":"cancel_job","arguments": params})).await,
        "get_debt_level" => call_tool(requester, &json!({"name":"get_debt_level","arguments": params})).await,
        _ => Err(format!("unknown method {method}")),
    };
    match result {
        Ok(v) => json!({"jsonrpc":"2.0","id": id, "result": v}),
        Err(e) => json!({"jsonrpc":"2.0","id": id, "error": {"code": -32000, "message": e}}),
    }
}

fn tools_list() -> Value {
    json!({
        "tools": [
            {"name": "submit_job", "description": "Parse a job, split it, and run it", "inputSchema": {"type":"object","properties":{"task":{"type":"string"},"sensitive":{"type":"boolean"},"model":{"type":"string"},"priority":{"type":"string"}},"required":["task"]}},
            {"name": "get_job_status", "description": "Chunk counts and verified result", "inputSchema": {"type":"object","properties":{"job_id":{"type":"string"}},"required":["job_id"]}},
            {"name": "get_cluster_usage", "description": "Live nodemon view", "inputSchema": {"type":"object","properties":{"model":{"type":"string"}}}},
            {"name": "cancel_job", "description": "Cancel a job", "inputSchema": {"type":"object","properties":{"job_id":{"type":"string"}},"required":["job_id"]}},
            {"name": "get_debt_level", "description": "This node's debt level and counters", "inputSchema": {"type":"object"}}
        ]
    })
}

async fn call_tool(requester: &Requester, params: &Value) -> Result<Value, String> {
    let name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
    let args = params.get("arguments").cloned().unwrap_or(json!({}));
    let content = match name {
        "submit_job" => {
            let task = args.get("task").and_then(|t| t.as_str()).ok_or("task required")?;
            let sensitive = args.get("sensitive").and_then(|s| s.as_bool()).unwrap_or(false);
            let model = args.get("model").and_then(|m| m.as_str());
            let job_id = requester
                .submit(task, sensitive, model)
                .await
                .map_err(|e| e.to_string())?;
            let status = requester.status(&job_id).await;
            json!({"job_id": job_id, "status": status})
        }
        "get_job_status" => {
            let job_id = args.get("job_id").and_then(|t| t.as_str()).ok_or("job_id required")?;
            match requester.status(job_id).await {
                Some(s) => serde_json::to_value(s).unwrap_or(json!({})),
                None => json!({"error": "unknown job"}),
            }
        }
        "get_cluster_usage" => {
            json!({
                "note": "usage ticks are served by nodemon on the usage port",
                "coordinator": requester.cfg.network.coordinator,
                "model_filter": args.get("model")
            })
        }
        "cancel_job" => {
            let job_id = args.get("job_id").and_then(|t| t.as_str()).ok_or("job_id required")?;
            json!({"cancelled": requester.cancel(job_id).await})
        }
        "get_debt_level" => {
            let mut debt = requester.debt.lock().await;
            debt.decay_to_now();
            let level: DebtLevel = debt.level(&requester.cfg.placeholders);
            json!({
                "level": level.as_str(),
                "put_up": debt.put_up,
                "received": debt.received,
                "availability_seconds": debt.availability_seconds
            })
        }
        _ => return Err(format!("unknown tool {name}")),
    };
    Ok(json!({"content": [{"type": "text", "text": content.to_string()}], "structured": content}))
}
