# TorrentAI requirements

Author: Michael Brue

Copyright 2026 Michael Brue

This document states the TorrentAI requirements and the decisions of 22 December 2026. A reader can check the code and the README against these statements. Items the design left open are marked TBD.

## Purpose

TorrentAI is a requester-led distributed compute network for open-weight models.

1. A requester parses a request with a lightweight local model.
2. A deterministic splitter cuts the work into chunks from the stored model's own description.
3. Chunks run on registered compute seeds that already store that open-weight model.
4. The requester verifies each result and reassembles the answer.
5. Weights are never sent with a work unit. A work unit names the model ID, the layer range, and the input.

## Roles

- Requester: owns parse, split, dispatch, verification, reassembly, and its own debt counter.
- Compute seed: stores chosen open-weight models, runs fixed tensor opcodes, and returns results. A seed is otherwise stateless apart from the stored-model cache and a short result-hold ring.
- Coordinator: registration and discovery only. It does not carry tensor data and does not keep a debt ledger.
- NodeMon: telemetry and the stored-model catalog. It never schedules work and never carries tensor payloads.
- Blind relay: forwards opaque end-to-end encrypted frames. It cannot read prompts, weights, or results.

The requester's own machine is also a seed in the same pool. Self-work does not count as matching compute.

## NodeMon GPU reservation

Decision of 22 December 2026: NodeMon may use the GPU available on its machine. NodeMon reserves GPU VRAM and host RAM for TorrentAI and reports allocated resources and queue depth.

- NodeMon detects the GPU actually present and how much VRAM is available. A hardcoded `gpu_name` and `vram_mb` in the config are not the detection result.
- NodeMon may reserve and use that available GPU. The reservation is taken from VRAM that is actually available. Memory already used by other programs is not treated as available.
- The configured reservation is a cap. If detected available VRAM is smaller, the reservation shrinks to what is available.
- NodeMon advertises the detected GPU, total VRAM, reserved VRAM, used reserved VRAM, and free reserved VRAM.
- When NodeMon has reserved available GPU memory, the local seed runs stored-model work on that GPU, within the reservation. When no usable GPU is available, the seed stays on the CPU.
- A machine with no discrete GPU, or with no usable VRAM reservation, keeps reserved VRAM at 0 and runs on the CPU.
- NodeMon still never schedules work and never carries tensor payloads.
- Detection uses `nvidia-smi` when it is present. A failed detection does not invent a GPU.

## Deterministic splitter

Decision of 22 December 2026: the lightweight model does not decide the chunk graph.

- The parser names the job type, the stored model, the batch size, the sequence size, and the requested result.
- The splitter reads the stored model's layer list and tensor shapes, identified by the model's content hash.
- The split cuts only along independent batch items.
- One prefill is not split across seeds. Later token blocks attend to earlier blocks.
- A fused stack is not split into matrix tiles.
- Consecutive layers stay fused inside one piece, sized to a fixed memory tier, and kept inside the straggler timeout. The tier does not depend on which seed is chosen.
- The same parsed job and the same stored model always produce the same chunks.
- Single-token decode stays local in v1.
- If a job names an open model the requester does not store, the requester fetches that model, including its split description, before splitting. The source is Hugging Face, the verified web source, or seeds that hold a verified copy. The expected hash comes from the pinned catalog or the advertised content hash. The model is verified before the split.
- If a seed receives a work unit for a model it does not store, it may fetch that model from other seeds, verify it, and then run the work. If the fetch fails, the seed returns `CACHE_MISS`.

TBD: the fused-chunk memory tier. The spec listed 4, 8, or 16 GiB. The placeholder default is 4 GiB.

## Parser

- Default parser: Qwen3-4B-Uncensored, Q4_K_M GGUF, about 2.5 GB, running on CPU in host RAM.
- Pinned file: `mradermacher/Qwen3-4B-Uncensored-GGUF` / `Qwen3-4B-Uncensored.Q4_K_M.gguf`, 2,497,281,152 bytes, SHA-256 `068a85dc9ccd9c66e4aca6b07d600e136ae859be7311bec6c09e48d68f4e0975`.
- The program installs the llama.cpp runtime. The user is not required to install `llama-cli` by hand.
- The parser parses and tokenizes. It does not emit the chunk graph.
- If the parser model or runtime is missing or fails, the program reports that failure. It does not silently fall back to a heuristic parser.
- A heuristic parser is allowed only as an explicit opt-in, for tests.

## Default seed model

- Default seed model: abliterated Qwen3-14B, Q6_K GGUF, for a machine with about 16 GB of VRAM.
- Pinned file: `bartowski/huihui-ai_Qwen3-14B-abliterated-GGUF` / `huihui-ai_Qwen3-14B-abliterated-Q6_K.gguf`, 12,121,933,888 bytes, SHA-256 `d449c72782138a8e0e3c799862812571e342c25959387df0e6c2d300fdac5dfb`.
- A smaller machine may run as a requester or a CPU seed without loading the 14B model.

## Stored open-weight models

Decision of 22 December 2026: at NodeMon setup the user chooses the open-weight models to store.

- There are no private models. Every model in the system is open.
- A model comes from a verified Hugging Face repository, another verified web address, or other seeds that already hold a verified copy.
- The user can change the stored-model selection later.
- NodeMon downloads only the models the user picked.
- A requester never supplies weights.
- Disk storage does not replace loading weights into reserved VRAM or RAM.
- NodeMon advertises each stored model with the content hash of the exact files and the precision stored on disk. An INT4 copy and an FP16 copy are different hashes.
- NodeMon advertises whether a stored model is hot in memory or only on disk.
- Stored models are kept because the user chose them. They are not evicted by a short-lived cache.
- A model is advertised as available only after verification passes.

### Add from Hugging Face or another verified web address

- The expected hash comes from the public source's published checksum or a pinned catalog.
- The download is accepted only when the file matches that hash.
- The public download does not use the relay.

### Add from a local file

- A GGUF already on disk is accepted only when a trusted expected hash is available and the file matches it.
- If no trusted expected hash is available, the local file is rejected, unless the user explicitly records it as the seed of a new model.

### Seed a new open model

- The user can seed a new open-weight model: the model files plus the model manifest.
- The manifest holds the architecture ID, the architecture config, the layer list, tensor shapes, stored precision, piece size, ordered piece hashes, and the content hash of the exact files.
- The architecture ID must be on the fixed runtime allowlist.
- The split description is accepted only as part of the manifest whose hash is the model ID.
- The seeded files are checked against the content hash from the public source or a pinned catalog. When the user is the origin of a new open model, the computed content hash is recorded as that catalog entry.
- The model is advertised only after that check passes.
- Other nodes can then download the verified files and the split description from seeds that hold them.

### Fetch pieces from other seeds

- Other seeds are a fallback when the web source is unavailable or fails verification.
- Before requesting pieces, the node obtains the manifest. The model ID is the hash of that manifest.
- Each piece is checked against the piece hash in the manifest. A piece hash sent by the serving seed is not the check.
- A bad piece is discarded and requested again from another seed.
- After assembly, the file is checked against the expected content hash, including the stored precision.
- A seed serves pieces only for a model it has verified and its user chose to store.

## NodeMon advertisement

- After a model is verified and stored, NodeMon advertises it as available in the stored-model catalog and in usage broadcasts.
- Other nodes' directories pick up that advertisement.
- A requester assigns a chunk only to a seed whose advertised model matches. Otherwise the chunk is a cache miss: another seed, or local execution.

TBD: directory refresh interval. The placeholder default is 30 seconds.

## Discovery and spread

Decision of 22 December 2026: the network needs a way to find other seeds and to spread. Discovery is part of the requirements and the protocol.

- A new install starts from a small bootstrap list of relay and coordinator addresses shipped with the program. The shipped list uses generic placeholder hosts `coord.example:7422` and `relay.example:7440`.
- A node connects outbound to one bootstrap entry. It does not need an inbound port. Discovery does not teach a node another node's home IP.
- The node announces itself with its Ed25519 public key, the models it stores, and its reservation. The announcement is signed by that key.
- The meeting point, a coordinator or a relay, keeps the live set and drops a node when its heartbeats stop.
- A node periodically asks for announcements it has not seen, and may pass along announcements whose signatures it has checked.
- Relays and coordinators exchange those signed announcements with each other, so a node that joined through one relay becomes visible to nodes that joined through another.
- A shared seed is its public key plus a relay route, not a home IP. A person can give that pair to someone else, and the new node learns the rest from announcements after it connects.
- Untrusted traffic stays on the single relay hop. Two seeds marked trusted may try direct QUIC and fall back to the relay.
- Discovery does not carry tensor payloads. NodeMon still never schedules work.
- If every bootstrap entry is unreachable, the node keeps running locally and retries. It does not fail the local job path.
- Nodes that already have a coordinator configured still use the existing coordinator lookup.

Cadence used by this build:

- A node announces and pulls on the existing 5 second heartbeat.
- A meeting point drops a node after the existing 15 second NodeMon heartbeat timeout.
- How often relays and coordinators exchange announcements remains TBD. The placeholder `announce_exchange_secs` is 30 seconds. The unused directory refresh placeholder stays 30 seconds and is not the exchange interval.

## Protocol

- Magic `TAI1` (`0x54414931`), version 1, 32-byte big-endian header, payload, CRC32C.
- Message types `0x01` through `0x14`. Retired types `0x02` and `0x08`, including inline weights and credit receipts, are rejected.
- Discovery message types, added 22 December 2026:
  - `0x12` `ANNOUNCE`. Direction: node to meeting point, meeting point to meeting point, or node passing along a checked announcement. Payload JSON fields: `ed25519_public`, `relay_route`, `stored_models`, `reserved_vram_mb`, `reserved_ram_mb`, `used_reserved_vram_mb`, `free_reserved_vram_mb`, `sequence`, `timestamp_ms`, `signature_hex`. The signature covers those fields except `signature_hex`. The payload does not include a home IP, `listen_host`, hostname, or data port.
  - `0x13` `ANNOUNCE_PULL`. Direction: node to meeting point, or meeting point to meeting point. Payload JSON field: `seen`, a list of announcement ids already held, each `ed25519_public:sequence`. An empty list asks for the live set.
  - `0x14` `ANNOUNCE_LIST`. Direction: meeting point to node, or meeting point to meeting point. Payload JSON field: `announcements`, a list of signed `ANNOUNCE` payloads. A bad signature is rejected and is not listed or forwarded.
- Discovery frames use the same 32-byte header, payload, and CRC32C as every other TAI1 frame.
- `WORK_UNIT` carries the model ID, layer range, and input. It does not carry weights.
- A seed that does not store the named model returns `CACHE_MISS`.
- `MODEL_PIECE_REQUEST` and `MODEL_PIECE` move stored-model pieces.
- `USAGE_TICK` stays 64 bytes.
- Work identity uses a 128-bit job id, a packed chunk id, an attempt number, and an optional input hash.
- Every connection is checked against a command allowlist after the handshake. Trust does not bypass the allowlist.
- Seeds run only fixed tensor opcodes. Requester-supplied code, plugins, and pickle files are rejected.

## Verification

- A result counts toward the debt match only after the check for that opcode class passes.
- Pure GEMM chunks use Freivalds verification.
- Fused chunks, including attention, norms, and activations, use spot-check replication within a calibrated bound.
- The requester accepts the first verified result for a job id and chunk id. A later hedge does not count twice.

TBD: Freivalds and spot-check tolerances, and the established spot-check sample rate. The spec named about 2–5% after a seed is established. Placeholder defaults are recorded in the README.

## Debt

Credits are not used. Each node keeps its own debt counter.

- Matching compute is verified FLOPs done for other participants.
- Availability without computing counts as 1/10 of computing time.
- The counter decays toward current at 1/10 of maximum availability.
- A newcomer starts at current.
- Self-work does not count.
- Levels: ahead, current, behind, restricted, local only.
- A seed that is ahead or current, and has been available, can receive normal job access. A seed that is behind or restricted receives less.
- Each node judges debt from the verified work and availability it has seen itself.

TBD: the numeric cut-points between debt levels. Placeholder ratios are recorded in the README.

## Trust and sensitive jobs

- Trust is tied to the peer's verified Ed25519 identity. That key is bound in the handshake.
- A name, a hostname, or a loopback address does not make a seed trusted.
- A person can set a manual trusted flag for a verified identity.
- A direct path requires that manual flag, because a direct connection reveals IP addresses.
- Debt level and availability alone do not open a direct path.
- A job is sensitive when it contains personally identifiable information (PII), NSFW content, or anything similar.
- A job is marked sensitive when the user selects the sensitive option, or when the prompt itself says the job is sensitive. Either one is enough.
- A sensitive job goes only to seeds the requester's user has flagged as trusted, or stays local. It is never sent to an untrusted seed.
- A job that is not marked sensitive may go to an untrusted seed through the relay.

## Transport and relay

- Sessions are authenticated by the node's Ed25519 identity.
- End-to-end encryption protects frames. The relay forwards ciphertext and cannot read it.
- v1 uses a single blind relay, not a multi-hop design.
- Both requesters and seeds open outbound-only connections to the relay. Home routers do not need inbound ports.
- Untrusted peers always go through the relay.
- A trusted seed and the requester may use a direct encrypted path.
- Two trusted seeds may exchange stored-model pieces directly. If either seed is not trusted, pieces go through the relay.
- Decision of 22 December 2026: the direct path uses QUIC over UDP when that path can be opened. Both sides send outward at the same time. QUIC carries TLS 1.3 and resends lost packets. If the direct QUIC path cannot be opened, the peers stay on the relay over TCP.
- The QUIC peer identity is the verified Ed25519 key, signed over the TLS exporter of that session.

TBD: whether Noise runs inside QUIC. The placeholder `noise_inside_quic` stays false. This build's choice: Noise does not run inside QUIC. The direct path is QUIC with TLS 1.3, and the relay path stays Noise over TCP.

## Fault tolerance

- A blocked chunk is parked. Other ready chunks keep moving.
- On cache miss, the chunk moves to another seed that stores the model, or runs locally. Weights are not sent.
- At 1.5 times the expected wall time, or when the connection drops, the requester may send a hedged duplicate to a second seed.
- The seed holds a finished result for 30–60 seconds so the requester can reclaim it after reconnecting.
- The first verified result wins.

TBD: backpressure queue-depth threshold, result-hold lifetime inside 30–60 seconds, and work-unit lease inside 15–30 seconds. Placeholder defaults are recorded in the README.

## What this document does not decide

The following remain TBD:

- Debt-level thresholds.
- Directory refresh interval.
- How often relays and coordinators exchange signed announcements.
- Whether Noise runs inside QUIC.
- Fused-chunk memory tier, and the backpressure queue threshold.
- Controls that prove two boxes have different owners, for the same-owner debt rule.
