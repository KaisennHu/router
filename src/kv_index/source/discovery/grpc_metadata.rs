//! Adapt Control.GetKvEventSources to the same checked layout as HTTP and
//! manual configuration. Mirror the new fields until vllm-proto ships them.

use crate::backend::pb::{ModelInfo, ServerInfo};
use crate::kv_index::layout::PrefillBackoff;
use crate::kv_index::{CacheCapabilities, GroupCapability, PoolAccess, PoolGroup, RankCapability};

#[derive(Clone, PartialEq, prost::Message)]
pub struct KvCacheMetadata {
    #[prost(message, repeated, tag = "1")]
    pub ranks: Vec<KvCacheRank>,
}

#[derive(Clone, PartialEq, prost::Message)]
pub struct KvCacheRank {
    #[prost(uint32, tag = "1")]
    pub rank: u32,
    #[prost(string, tag = "2")]
    pub publisher_topic: String,
    #[prost(string, tag = "3")]
    pub hash_algorithm: String,
    #[prost(bytes = "vec", tag = "4")]
    pub root_hash: Vec<u8>,
    #[prost(uint32, tag = "5")]
    pub hash_block_size: u32,
    #[prost(uint32, tag = "6")]
    pub hash_lookahead_tokens: u32,
    #[prost(uint32, tag = "7")]
    pub scheduled_spec_tokens: u32,
    #[prost(bool, tag = "8")]
    pub partial_hash_hits: bool,
    #[prost(message, repeated, tag = "9")]
    pub groups: Vec<KvCacheGroup>,
    #[prost(string, optional, tag = "10")]
    pub connector_metadata_json: Option<String>,
}

#[derive(Clone, PartialEq, prost::Message)]
pub struct KvCacheGroup {
    #[prost(uint32, tag = "1")]
    pub group_idx: u32,
    #[prost(string, tag = "2")]
    pub kind: String,
    #[prost(uint32, tag = "3")]
    pub block_size: u32,
    #[prost(uint32, optional, tag = "4")]
    pub sliding_window: Option<u32>,
    #[prost(uint32, optional, tag = "5")]
    pub window_reach: Option<u32>,
    #[prost(bool, tag = "6")]
    pub draft_window: bool,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum Connector {
    MooncakeStore(serde_json::Value),
    PrefillBackoff(PrefillBackoff),
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Store {
    data_master: String,
    tenant_id: String,
    allow_mixed_media: bool,
    groups: Vec<PoolGroup>,
}

impl KvCacheMetadata {
    pub(super) fn into_layout(
        self,
        model: Option<&ModelInfo>,
        server: Option<&ServerInfo>,
        sources: &super::KvEventSourcesResponse,
    ) -> Result<CacheCapabilities, String> {
        if self.ranks.is_empty() {
            return Err("worker cannot describe this KV cache layout".into());
        }
        let model = model
            .filter(|m| {
                !m.supports_lora
                    && !m.model_id.trim().is_empty()
                    && !m.served_model_name.trim().is_empty()
            })
            .ok_or("missing or unsupported gRPC model identity")?;
        let instance = server
            .map(|s| s.instance_id.as_str())
            .filter(|id| !id.trim().is_empty())
            .ok_or("missing gRPC instance identity")?;
        let mut ranks = self
            .ranks
            .into_iter()
            .map(|rank| {
                let source = sources
                    .get(&rank.rank.to_string())
                    .ok_or("missing KV publisher")?;
                rank.into_capability(&model.served_model_name, instance, &source.topic)
            })
            .collect::<Result<Vec<_>, _>>()?;
        ranks.sort_unstable_by_key(|rank| rank.rank);
        Ok(CacheCapabilities {
            schema_version: 1,
            adapters: Vec::new(),
            ranks,
            mooncake_pools: Vec::new(),
        })
    }
}

impl KvCacheRank {
    fn into_capability(
        self,
        model: &str,
        instance: &str,
        topic: &str,
    ) -> Result<RankCapability, &'static str> {
        if self.root_hash.len() != 32 || self.publisher_topic.trim().is_empty() {
            return Err("missing gRPC hash or publisher identity");
        }
        let connector = self
            .connector_metadata_json
            .as_deref()
            .map(serde_json::from_str::<Connector>)
            .transpose()
            .map_err(|_| "unsupported KV connector metadata")?;
        let (mooncake_store, prefill_backoff) = match connector {
            None => (None, None),
            Some(Connector::PrefillBackoff(backoff)) => (None, Some(backoff)),
            Some(Connector::MooncakeStore(value)) => {
                // An incompatible Store report cannot invalidate local KV events.
                let access = serde_json::from_value::<Store>(value)
                    .ok()
                    .map(|store| PoolAccess {
                        backend_id: store.data_master.clone(),
                        data_master: store.data_master,
                        tenant_id: store.tenant_id,
                        allow_mixed_media: store.allow_mixed_media,
                        groups: store.groups,
                    });
                (access, None)
            }
        };
        let groups = self
            .groups
            .into_iter()
            .enumerate()
            .map(|(i, group)| group.into_capability(i))
            .collect::<Result<Vec<_>, _>>()?;
        // vLLM advertises only complete, prefix-cacheable groups with full
        // hashes, fixed weights, no replay and no tail drop. The publisher
        // topic must still match the rank's actual source before admission.
        Ok(RankCapability {
            rank: self.rank,
            mooncake_store,
            declared_groups: Some(u32::try_from(groups.len()).map_err(|_| "too many KV groups")?),
            model: model.to_owned(),
            weight_version: instance.to_owned(),
            instance_topic: self.publisher_topic == topic,
            publisher_topic: Some(self.publisher_topic),
            hash_algorithm: self.hash_algorithm,
            root_hash: Some(self.root_hash.iter().map(|b| format!("{b:02x}")).collect()),
            hash_seed: None,
            full_hashes: true,
            hash_block_size: Some(self.hash_block_size),
            partial_hash_hits: self.partial_hash_hits,
            hash_lookahead_tokens: self.hash_lookahead_tokens,
            speculative_tokens: self.scheduled_spec_tokens,
            reports_scheduled_drafts: true,
            tail_drop_groups: Some(Vec::new()),
            dense_lookup_groups: None,
            prefill_truncates_prompt: None,
            prefill_backoff,
            prefix_caching: true,
            groups,
        })
    }
}

impl KvCacheGroup {
    fn into_capability(self, index: usize) -> Result<GroupCapability, &'static str> {
        if self.group_idx as usize != index || self.block_size == 0 {
            return Err("invalid KV group index or block size");
        }
        let spec = match (
            self.kind.as_str(),
            self.sliding_window,
            self.window_reach,
            self.draft_window,
        ) {
            ("full_attention", None, None, false) => "FullAttentionSpec",
            ("mla_attention", None, None, false) => "MLAAttentionSpec",
            ("mamba", None, None, false) => "MambaSpec",
            (
                kind @ ("sliding_window" | "sliding_window_mla"),
                Some(window),
                Some(reach),
                draft,
            ) if window > 0 => {
                // A longer speculative reach is safe only within the same pages.
                let pages = (window - 1).div_ceil(self.block_size).max(1);
                if reach < window - 1 || reach.div_ceil(self.block_size) > pages {
                    return Err("unsupported KV window reach");
                }
                match (kind, draft) {
                    ("sliding_window", true) if reach == window - 1 => "DFlashSlidingWindowSpec",
                    ("sliding_window", false) => "SlidingWindowSpec",
                    ("sliding_window_mla", false) => "SlidingWindowMLASpec",
                    _ => return Err("unsupported draft window"),
                }
            }
            _ => return Err("unsupported KV group"),
        };
        Ok(GroupCapability {
            group_idx: self.group_idx,
            kind: self.kind,
            spec_type: spec.to_owned(),
            block_size: self.block_size,
            sliding_window: self.sliding_window,
            prefix_cacheable: true,
            prefix_replay_tokens: 0,
            mamba_cache_mode: (spec == "MambaSpec").then(|| "align".to_owned()),
            tokens_per_state: None,
            cache_role: self.draft_window.then(|| "dflash".to_owned()),
        })
    }
}
