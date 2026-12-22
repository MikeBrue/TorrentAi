# TorrentAI v1

Copyright 2026 Michael Brue

TorrentAI is a requester-led distributed compute network. A local planner parses a request, a deterministic splitter cuts the work into chunks, registered seeds that already store the named open-weight model compute those chunks, and the requester verifies and reassembles the results.

The requirements a reader can check the code against are in [docs/requirements.md](docs/requirements.md).

This tree has not been deployed to any user's machines.

## License

TorrentAI is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

```
Copyright 2026 Michael Brue

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0
```

Request parsing uses llama.cpp build `b13091`, which is MIT-licensed. The notice is in [third_party/llama.cpp-LICENSE.txt](third_party/llama.cpp-LICENSE.txt). `torrentai runtime install` downloads that runtime and checks its SHA-256. The llama.cpp binaries are not stored in this repository.

## What runs

A job can be parsed, split, sent to a seed, computed on a stored model, verified, and reassembled.

- The fixture model `tiny-open-v1` is used by the automated tests.
- A stored Qwen3 GGUF runs on the built-in CPU engine, including layer ranges. The seed loads the file from its own disk. Weights are not sent with the work unit.
- The default parser is Qwen3-4B-Uncensored Q4_K_M on CPU, using the runtime the program installs. If that model or runtime is missing, the command fails. The heuristic parser runs only when `parser.backend = "heuristic"`.

When NodeMon detects an NVIDIA GPU and reserves available VRAM, the seed runs stored Qwen3 layer-range matmuls on that GPU, within the reservation. The CUDA driver is loaded at runtime when it is present. It is not bundled. Quantized rows are expanded with the same dequantizer as the CPU path, and the row dot runs on the GPU. If detection fails, the reservation is zero, or CUDA is unavailable, the seed stays on the CPU. This build environment has no NVIDIA GPU, so GPU kernels were not run on real hardware.

## Pinned models

Verified on Hugging Face on 22 December 2026:

| Role | Repository | File | Bytes | SHA-256 |
| --- | --- | --- | --- | --- |
| Parser default | `mradermacher/Qwen3-4B-Uncensored-GGUF` | `Qwen3-4B-Uncensored.Q4_K_M.gguf` | 2,497,281,152 | `068a85dc9ccd9c66e4aca6b07d600e136ae859be7311bec6c09e48d68f4e0975` |
| Default seed | `bartowski/huihui-ai_Qwen3-14B-abliterated-GGUF` | `huihui-ai_Qwen3-14B-abliterated-Q6_K.gguf` | 12,121,933,888 | `d449c72782138a8e0e3c799862812571e342c25959387df0e6c2d300fdac5dfb` |

## Build

```bash
cargo test
cargo build --release
./target/release/torrentai smoke --two-node
```

Release binaries:

```bash
./scripts/build-release.sh
./scripts/package-source.sh
```

That writes Linux and Windows executables, install scripts, and `dist/torrentai-source.tar.gz`. The source archive includes the source, tests, README, `docs/requirements.md`, `LICENSE`, `NOTICE`, and the llama.cpp license notice. It leaves out build outputs, caches, and downloaded models.

## First run

A new machine does not need a hand-edited config.

```bash
./torrentai init --name my-node --role both --coordinator coord.example:7422 --nodemon coord.example:7421 --peer other=other.example --data-dir .torrentai
./torrentai --config .torrentai/torrentai.toml runtime install
./torrentai --config .torrentai/torrentai.toml models download --role parser
./torrentai --config .torrentai/torrentai.toml identity
```

`init` detects the local hostname, and the Tailscale DNS name when `tailscale` is installed. Example configs are in `configs/example-gpu-node.toml`, `configs/example-cpu-node.toml`, and `configs/example-requester.toml`. Those files use placeholder names and hosts such as `node-a`, `coord.example`, and `other.example`. Presets `gpu-node`, `cpu-node`, `requester`, and `loopback` write the same kind of generic config.

Trust is not granted by a machine name. After a node starts, it prints its Ed25519 public key. Mark that key trusted on the other machine:

```bash
./torrentai --config .torrentai/torrentai.toml trust <ed25519-hex>
```

A direct connection requires that flag. An untrusted peer is used only when `relay_enabled = true` and `relay_addr` is set. Start a relay with:

```bash
./torrentai relay --bind 0.0.0.0 --port 7440
```

Then set `relay_enabled = true` and `relay_addr = "relay-host:7440"` on each node. Both sides connect outbound. The relay forwards Noise frames and does not decrypt them.

A trusted peer uses QUIC over UDP when that path opens. Both sides send outward. QUIC uses TLS 1.3 and the peer's Ed25519 key is checked against the handshake. If QUIC cannot be opened, the peers use the relay over TCP. `noise_inside_quic` stays false: Noise is not run inside QUIC. That item is still TBD.

## Install scripts

Linux:

```bash
./scripts/install-linux.sh ./torrentai-linux-x86_64
```

Set `COORDINATOR`, `NAME`, and `DOWNLOAD_MODELS=1` to choose the coordinator and download the parser model. Uninstall with `./scripts/uninstall-linux.sh`, or remove the install prefix.

Windows PowerShell:

```powershell
.\scripts\install-windows.ps1 -Binary .\torrentai-windows-x86_64.exe -Prefix C:\TorrentAI
```

Uninstall by removing `C:\TorrentAI`.

## Models

`models download` fetches the pinned parser file and, when `load_seed_model = true`, the 14B Q6_K file. Each file is accepted only when the byte count and SHA-256 match the pins. After the check, the program writes the manifest and records the model in the catalog.

Add a model from Hugging Face. If `--sha256` is omitted, the program reads the checksum Hugging Face publishes for that file:

```bash
torrentai --config torrentai.toml models add --name my-model --hf owner/repo --file model.gguf
```

Add a model from another web address. The expected hash is required:

```bash
torrentai --config torrentai.toml models add --name my-model --url https://example.com/model.gguf --sha256 <hex>
```

If the web source is unavailable or fails the hash check, the same command tries seeds listed in `network.peers`.

Add a local GGUF only with a trusted expected hash:

```bash
torrentai --config torrentai.toml models add-local --name my-model --path ./model.gguf --sha256 <hex>
```

Without `--sha256`, the local file is rejected.

Seed a new open model. This records the computed manifest, including architecture, layers, tensor shapes, precision, piece hashes, and content hash:

```bash
torrentai --config torrentai.toml models seed --name my-model --path ./model.gguf
torrentai --config torrentai.toml models split --name my-model
```

Fetch a verified copy from seeds:

```bash
torrentai --config torrentai.toml models fetch --name my-model --sha256 <hex>
```

Each piece is checked against the manifest. The model is advertised only after the whole-file hash matches.

```bash
torrentai --config torrentai.toml models list
torrentai --config torrentai.toml directory
```

A running node reloads the catalog on its heartbeat, re-detects the GPU, and advertises verified models plus the GPU reservation to the coordinator and NodeMon. `directory` prints the detected GPU, total VRAM, free VRAM, reserved VRAM, used reserved VRAM, free reserved VRAM, and the stored models other nodes have advertised.

A new install starts from the shipped bootstrap list: `coord.example:7422` and `relay.example:7440`. The node connects outbound to one of those meeting points, announces its Ed25519 public key, stored models, and reservation, and pulls announcements it has not seen. The announcement is signed. It does not include a home IP. `torrentai share` prints the public key and relay route a person can give to someone else. If every bootstrap entry is unreachable, local jobs still run and the node retries.

`models verify` and `models inspect-gguf` check a file or a stored manifest. `models install-fixture` writes `tiny-open-v1`.

## Jobs

```bash
torrentai --config torrentai.toml job "Embed these prompts with tiny-open-v1: alpha beta | gamma delta" --model tiny-open-v1
```

A sensitive job is marked with `--sensitive`, or when the prompt says the job is sensitive, including PII or NSFW. Sensitive jobs go only to seeds whose verified key is in `trust.trusted_keys`, or stay local.

If the job names an open model the requester does not store, the requester fetches it first, verifies it, and only then splits. A seed that receives work for a model it does not store tries the same verified fetch from other seeds. If that fetch fails, the seed returns `CACHE_MISS`.

## MCP

```bash
torrentai --config torrentai.toml mcp
torrentai --config torrentai.toml mcp --http
```

stdio is the local transport. HTTP binds to `127.0.0.1:7430` by default. Tools: `submit_job`, `get_job_status`, `get_cluster_usage`, `cancel_job`, `get_debt_level`.

## Smoke test

```bash
torrentai smoke --two-node
```

The smoke test uses the fixture model and the explicit heuristic parser. It starts a coordinator, NodeMon, and a seed, then a requester parses, splits, sends both chunks to the seed, verifies them, and reassembles the result. The smoke requester trusts the seed's Ed25519 key explicitly. Loopback is not trusted by name.

## Implemented, stubbed, and placeholder

Implemented:

- TAI1 framing, message types `0x01` through `0x14`, allowlist, and work idkey
- Signed discovery announcements, bootstrap connect, live-set expiry, pull of unseen announcements, and relay or coordinator exchange
- Noise_XX over TCP on the relay path, with the Ed25519 identity bound to the Noise static key
- QUIC over UDP with TLS 1.3 for a trusted direct path, falling back to the relay
- NodeMon GPU detection, VRAM reservation from free memory, and GPU matmuls when that reservation is usable
- Coordinator registration and model lookup
- NodeMon usage ticks, snapshots, Bloom digest, and stored-model advertisements
- Deterministic splitter: batch axis, fused layer ranges, decode kept local
- Fixture runtime, and a Qwen3 engine for stored GGUF layer ranges, with CPU fallback
- Parser path that uses the installed llama.cpp runtime and the 4B model, with no silent heuristic fallback
- Model manifest, piece hashes, add from Hugging Face or a web address, local add with a trusted hash, seeding a new open model, and piece fetch from seeds
- Debt counter with 1/10 availability and decay
- Trust by verified Ed25519 key plus an explicit flag
- Sensitive-job rule
- Outbound blind relay
- Generic `init`, install scripts, and uninstall instructions
- MCP stdio and loopback HTTP

Stubbed or deferred:

- CUDA pinned arenas, `mlock`, seccomp, and AppArmor.
- Cross-worker Freivalds quorum. The smoke and job paths use local Freivalds or local spot-check replication.
- GPU execution was compiled and the CPU fallback was tested. No NVIDIA GPU was present, so the CUDA kernels were not run on a real GPU.

Placeholder defaults, because the spec left these undecided:

| Config key | Default | Meaning |
| --- | --- | --- |
| `debt_ahead_ratio` | 1.15 | TBD cut from current to ahead |
| `debt_behind_ratio` | 0.85 | TBD cut from current to behind |
| `debt_restricted_ratio` | 0.50 | TBD cut from behind to restricted |
| `debt_local_only_ratio` | 0.25 | TBD cut from restricted to local-only |
| `debt_grace_flops` | 1e12 | Placeholder received-FLOP floor before local-only can apply |
| `directory_refresh_secs` | 30 | TBD directory refresh interval |
| `announce_exchange_secs` | 30 | TBD interval for relay and coordinator announcement exchange |
| `noise_inside_quic` | false | TBD. This build keeps Noise on the TCP relay and uses TLS 1.3 on QUIC |
| `chunk_memory_tier_gib` | 4 | TBD fused-chunk memory tier |
| `backpressure_queue_threshold` | 32 | TBD queue depth for backpressure |
| `usage_tick_ms` | 250 | Tick cadence inside the spec's 250 ms to 1 s range |
| `result_hold_secs` | 45 | Result-hold lifetime inside the spec's 30 to 60 s range |
| `lease_secs` | 20 | Work-unit lease inside the spec's 15 to 30 s range |
| `freivalds_alpha_fp32` | 1e-4 | Placeholder FP32 Freivalds tolerance |
| `spot_check_alpha` | 1e-4 | Placeholder fused spot-check tolerance |
| `established_audit_rate` | 0.05 | Placeholder established spot-check rate |

`torrentai doctor` prints the pins and these placeholders.
