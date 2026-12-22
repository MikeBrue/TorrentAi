//! Trusted peers fall back to the relay when the QUIC path cannot be opened.

use torrentai::config::Config;
use torrentai::frame::{Frame, FrameType};
use torrentai::identity::Identity;
use torrentai::link::connect_peer;
use torrentai::noise::Session;
use torrentai::relay::{self, RelayClient};

#[tokio::test]
async fn trusted_peer_falls_back_to_relay_when_quic_is_closed() {
    let relay_port = 19540;
    tokio::spawn(async move {
        let _ = relay::serve("127.0.0.1".into(), relay_port).await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;

    let seed_id = Identity::generate();
    let req_id = Identity::generate();
    let seed_pub = seed_id.public_bytes();
    let seed_id_c = seed_id.clone();
    tokio::spawn(async move {
        let client = RelayClient::connect(&format!("127.0.0.1:{relay_port}"), seed_pub)
            .await
            .unwrap();
        let stream = client.accept().await.unwrap();
        let mut session = Session::accept_io(stream, &seed_id_c).await.unwrap();
        let frame = session.recv_frame().await.unwrap();
        assert_eq!(frame.frame_type, FrameType::Heartbeat);
        session
            .send_frame(&Frame::new(FrameType::Heartbeat, b"relay-ok".to_vec()))
            .await
            .unwrap();
        // Keep the relay session open until the requester has read the reply.
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;

    let mut cfg = Config::loopback(std::env::temp_dir().join("tai-quic-fallback"));
    cfg.trust.trusted_keys = vec![seed_id.public_hex()];
    cfg.network.relay_enabled = true;
    cfg.network.relay_addr = format!("127.0.0.1:{relay_port}");
    let mut relay = None;
    // Nothing is listening for QUIC on this port, so the trusted path must use the relay.
    let mut link = connect_peer(
        &cfg,
        &req_id,
        "127.0.0.1",
        19541,
        Some(seed_pub),
        &mut relay,
    )
    .await
    .expect("relay fallback");
    assert_eq!(link.path_name(), "relay");
    assert_eq!(link.peer_ed25519(), seed_pub);
    link.send_frame(&Frame::new(FrameType::Heartbeat, b"ping".to_vec()))
        .await
        .unwrap();
    let reply = link.recv_frame().await.unwrap();
    assert_eq!(reply.payload, b"relay-ok");
}
