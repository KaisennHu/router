#![cfg(all(test, feature = "cpu", feature = "ready"))]

use super::*;
use crate::backend::pb;
use grpc_metadata::{KvCacheGroup, KvCacheMetadata, KvCacheRank};
use prost::Message;

fn rank() -> KvCacheRank {
    KvCacheRank {
        rank: 2,
        publisher_topic: "kv/2".into(),
        hash_algorithm: NATIVE_HASH_ALGORITHM.into(),
        root_hash: vec![0xab; 32],
        hash_block_size: 16,
        groups: vec![KvCacheGroup {
            kind: "full_attention".into(),
            block_size: 16,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn discover(ranks: Vec<KvCacheRank>, boot: &str) -> WorkerDiscovery {
    // A complete native report takes precedence over the older JSON field.
    probe_worker(Some(ranks), boot, "tcp://*:2222", Some(b"invalid".to_vec()))
}

fn probe_worker(
    ranks: Option<Vec<KvCacheRank>>,
    boot: &str,
    replay: &str,
    legacy: Option<Vec<u8>>,
) -> WorkerDiscovery {
    let response = GrpcKvEventSourcesResponse {
        sources: vec![pb::KvEventSource {
            transport: "zmq".into(),
            endpoint: "tcp://*:1111".into(),
            replay_endpoint: replay.into(),
            topic: "kv/2".into(),
            data_parallel_rank: Some(2),
            ..Default::default()
        }],
        kv_routing_capabilities: legacy,
        cache_metadata: ranks.map(|ranks| KvCacheMetadata { ranks }),
    };
    let bytes = response.encode_to_vec();
    let model = pb::ModelInfo {
        model_id: "checkpoint".into(),
        served_model_name: "alias".into(),
        ..Default::default()
    };
    let server = pb::ServerInfo {
        instance_id: boot.into(),
        ..Default::default()
    };
    let url = "grpc://worker:9001";
    let (sources, layout) = probe::grpc_sources(
        url,
        Ok(GrpcKvEventSourcesResponse::decode(bytes.as_slice()).unwrap()),
        Some(&model),
        Some(&server),
    );
    let info = ServerInfo {
        model_id: Some(model.model_id.clone()),
        served_model_aliases: vec![model.served_model_name],
        instance_id: Some(boot.into()),
        kv_block_size: Some(16),
        ..Default::default()
    };
    native_worker_discovery(
        url,
        Ok(info),
        sources.map(|s| s.entries),
        Ok(Some(model.model_id)),
        layout,
    )
}

#[test]
fn unavailable_metadata_never_falls_back_to_json_or_plain_attention() {
    let mut old = plain_full_layout("alias", "kv/2", 16);
    old.ranks[0].rank = 2;
    let legacy = Some(serde_json::to_vec(&old).unwrap());
    let probe = |ranks, old| probe_worker(ranks, "boot", "tcp://*:2222", old);
    assert!(probe(None, None).assumed_plain_full);
    assert_eq!(probe(None, legacy.clone()).hybrid, Some(old));
    for old in [legacy, None] {
        let worker = probe(Some(vec![]), old);
        assert!(!worker.assumed_plain_full);
        assert!(worker.hybrid.is_none());
    }
    assert!(probe_worker(Some(vec![rank()]), "boot", "", None)
        .hybrid
        .is_none());
}

#[test]
fn explicit_metadata_requires_matching_boot_rank_and_publisher() {
    let first = discover(vec![rank()], "boot-1").hybrid.unwrap();
    let next = discover(vec![rank()], "boot-2").hybrid.unwrap();
    assert_eq!(first.ranks[0].model, "alias");
    assert_eq!(first.ranks[0].root_hash, Some("ab".repeat(32)));
    assert_ne!(first.local_layout(), next.local_layout());
    assert!(discover(vec![rank()], "").hybrid.is_none());
    for ranks in [
        vec![rank(), rank()],
        vec![KvCacheRank { rank: 0, ..rank() }],
        vec![KvCacheRank {
            publisher_topic: "other".into(),
            ..rank()
        }],
        vec![KvCacheRank {
            root_hash: vec![0; 31],
            ..rank()
        }],
    ] {
        let worker = discover(ranks, "boot-1");
        assert!(!worker.assumed_plain_full);
        assert!(worker.hybrid.is_none());
    }
}

#[test]
fn native_prefill_keeps_hash_lookahead_without_scheduling_drafts() {
    let mut rank = rank();
    rank.hash_lookahead_tokens = 1;
    rank.connector_metadata_json =
        Some(r#"{"prefill_backoff":{"min_tokens":4,"checkpoint_alignment_tokens":16}}"#.into());
    let layout = discover(vec![rank], "boot").hybrid.unwrap();
    let rank = &layout.ranks[0];
    assert_eq!(rank.speculative_tokens, 0);
    assert_eq!(rank.hash_lookahead_tokens, 1);
    let backoff = rank.prefill_backoff.unwrap();
    assert_eq!(backoff.min_tokens, 4);
    assert_eq!(backoff.checkpoint_alignment_tokens.unwrap().get(), 16);
    let mut json = serde_json::to_value(layout).unwrap();
    json["ranks"][0]["reports_scheduled_drafts"] = true.into();
    let old: CacheCapabilities = serde_json::from_value(json).unwrap();
    assert!(old.verify_layout(2, None, None, Some("replay")).is_err());
}

#[test]
fn native_hybrid_keeps_the_hash_unit_and_checkpoint_page_size() {
    let mut rank = rank();
    rank.partial_hash_hits = true;
    rank.groups.push(KvCacheGroup {
        group_idx: 1,
        kind: "mamba".into(),
        block_size: 32,
        ..Default::default()
    });
    let layout = discover(vec![rank], "boot").hybrid.unwrap();
    let verified = layout.verify_layout(2, None, None, Some("replay")).unwrap();
    assert!(verified.partial_hash_hits);
    assert_eq!(verified.hash_block_size, 16);
    assert_eq!(verified.groups[1].block_size, 32);
    assert_eq!(
        verified.groups[1].kind,
        crate::kv_index::GroupRule::Checkpoint
    );
}

#[test]
fn native_window_reach_must_fit_the_reported_pages() {
    let with_window = |reach, draft_window| {
        let mut rank = rank();
        rank.groups.push(KvCacheGroup {
            group_idx: 1,
            kind: "sliding_window".into(),
            block_size: 16,
            sliding_window: Some(16),
            window_reach: reach,
            draft_window,
        });
        discover(vec![rank], "boot").hybrid
    };
    for reach in [None, Some(14), Some(17), Some(u32::MAX)] {
        assert!(with_window(reach, false).is_none());
    }
    assert!(with_window(Some(15), false).is_some());
    assert!(with_window(Some(16), false).is_some());
    assert!(with_window(Some(16), true).is_none());
}

#[test]
fn native_store_identity_uses_the_master_and_fails_independently() {
    let mut rank = rank();
    rank.connector_metadata_json = Some(
        serde_json::json!({
            "mooncake_store": {
                "data_master": "master:50051", "tenant_id": "default", "allow_mixed_media": true,
                "groups": [{"group_idx": 0, "chunk_tokens": 16, "object_prefixes": ["model@"]}]
            }
        })
        .to_string(),
    );
    let layout = discover(vec![rank.clone()], "boot").hybrid.unwrap();
    let access = layout.ranks[0].mooncake_store.as_ref().unwrap();
    assert_eq!(access.backend_id, "master:50051");
    assert!(access.allow_mixed_media);
    rank.connector_metadata_json = Some(r#"{"mooncake_store":{"unknown":1}}"#.into());
    let local = discover(vec![rank], "boot").hybrid.unwrap();
    assert_eq!(local, layout.local_layout());
}

#[tokio::test]
async fn native_grpc_retries_identity_probes_but_revokes_confirmed_changes() {
    use super::reconcile::native_sources_match;
    use axum::{
        extract::Request,
        routing::{post, MethodRouter},
    };
    use tonic_prost::ProstCodec;

    // All three Control requests are empty protobuf messages.
    fn rpc<T: Message + Clone + 'static>(
        reply: impl Fn() -> Option<T> + Clone + Send + Sync + 'static,
    ) -> MethodRouter {
        post(move |req: Request| {
            let value = reply();
            async move {
                let service = tower::service_fn(move |_| {
                    let result = value
                        .clone()
                        .map(tonic::Response::new)
                        .ok_or_else(|| tonic::Status::unavailable("probe failed"));
                    std::future::ready(result)
                });
                let codec = ProstCodec::<T, pb::GetKvEventSourcesRequest>::default();
                tonic::server::Grpc::new(codec).unary(service, req).await
            }
        })
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Fault {
        None,
        Model,
        Server,
        Confirm,
        Restart,
        Replaced,
        Empty,
    }
    let state = Arc::new(Mutex::new((Fault::None, 0)));
    let mut sources = Vec::new();
    let mut ranks = Vec::new();
    let mut bound = HashMap::new();
    let sockets = [layout_endpoints(), layout_endpoints()];
    for (i, (endpoint, replay, _, _)) in sockets.iter().enumerate() {
        let id = i as u32;
        let topic = format!("kv/{id}");
        let source = BoundSource {
            endpoint: endpoint.clone(),
            replay_endpoint: Some(replay.clone()),
            topic: topic.clone(),
        };
        bound.insert(id, source);
        sources.push(pb::KvEventSource {
            transport: "zmq".into(),
            endpoint: endpoint.clone(),
            replay_endpoint: replay.clone(),
            topic: topic.clone(),
            data_parallel_rank: Some(id),
            ..Default::default()
        });
        ranks.push(KvCacheRank {
            rank: id,
            publisher_topic: topic,
            ..rank()
        });
    }
    let control = state.clone();
    let server = rpc(move || {
        let (fault, count) = &mut *control.lock();
        *count += 1;
        let boot = match (*fault, *count) {
            (Fault::Server, _) | (Fault::Confirm, 2) => return None,
            (Fault::Replaced, _) | (Fault::Restart, 2) => "boot-2",
            _ => "boot-1",
        };
        Some(pb::ServerInfo {
            instance_id: boot.into(),
            kv_block_size: 16,
            ..Default::default()
        })
    });
    let control = state.clone();
    let model = rpc(move || {
        (control.lock().0 != Fault::Model).then(|| pb::ModelInfo {
            model_id: "model".into(),
            served_model_name: "alias".into(),
            ..Default::default()
        })
    });
    let control = state.clone();
    let events = rpc(move || {
        let ranks = if control.lock().0 == Fault::Empty {
            vec![]
        } else {
            ranks.clone()
        };
        Some(GrpcKvEventSourcesResponse {
            sources: sources.clone(),
            cache_metadata: Some(KvCacheMetadata { ranks }),
            ..Default::default()
        })
    });
    let app = axum::Router::new()
        .route("/vllm.Control/GetServerInfo", server)
        .route("/vllm.Control/GetModelInfo", model)
        .route("/vllm.Control/GetKvEventSources", events);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("grpc://{}", listener.local_addr().unwrap());
    let _server = AbortTestServer(tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_routes(app.into())
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener))
            .await
            .unwrap();
    }));
    let client = reqwest::Client::new();
    for failure in [Fault::Model, Fault::Server, Fault::Confirm, Fault::Restart] {
        let (supervisor, _) = KvIndexSupervisor::new_http_full_attention(client.clone());
        *state.lock() = (failure, 0);
        let first = supervisor.on_worker_added(&url).await.unwrap();
        assert!(first.cache_key.is_none());
        *state.lock() = (Fault::None, 0);
        supervisor.refresh_discovered_workers().await;
        assert!(supervisor
            .workers_have_cache_bindings([(url.as_str(), 0), (url.as_str(), 1)].into_iter()));
        supervisor.on_worker_removed(&url);
    }
    let expected = discover_worker(&client, &url, false, None, false)
        .await
        .hybrid
        .unwrap();
    let failed = StaticHybridMatch::Unavailable(SourcesProbe::Failed);
    for (fault, outcome) in [
        (Fault::None, StaticHybridMatch::Matches),
        (Fault::Server, failed),
        (Fault::Model, failed),
        (Fault::Replaced, StaticHybridMatch::Differs),
        (Fault::Empty, StaticHybridMatch::Differs),
    ] {
        *state.lock() = (fault, 0);
        let (actual, _) = native_sources_match(&client, &url, None, Some(&expected), &bound).await;
        assert_eq!(actual, outcome);
    }
}
