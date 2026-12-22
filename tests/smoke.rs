#[tokio::test]
async fn two_node_smoke_parses_splits_computes_verifies_and_reassembles() {
    let report = torrentai::smoke::run(true).await.expect("smoke");
    assert!(report.contains("smoke two-node ok"), "{report}");
    assert!(report.contains("verified_chunks=2"), "{report}");
    assert!(report.contains("remote_chunks=2"), "{report}");
}
