// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Prefix-cache scorer.
//!
//! Scores a worker by how much of the request's block-hash chain it already
//! holds, read from the KV-event-fed [`HashTree`]. Where `cache_aware_zmq` uses
//! a binary hit/miss, this returns a continuous depth in `[0, 1]` (whole prefix
//! 1.0, half ~0.5, none 0.0), so the cache term can be traded off against load.
//!
//! [`HashTree::match_prefix`] only reports the workers at the deepest matched
//! node, so answering "how deep is *this* worker" means probing growing
//! prefixes `hashes[..k]` and keeping the largest `k` still matched. Stopping at
//! the first miss is sound because on a fixed request path a worker that
//! diverges at depth `k` cannot reappear below it.
//!
//! # Which tokens we hash
//!
//! The engines key their KV blocks on the tokens they actually ran, so the
//! router must hash the same ones or every lookup misses. For a chat request on
//! a model with a chat encoder that is the **chat-templated** token stream, not
//! the raw joined `messages[*].content`: block hashes chain from block 0, so a
//! constant template prefix makes every block hash differ and the cache term
//! goes silently inert. Those ids are computed once at ingress and handed to us
//! on the [`SelectionContext`](crate::policies::SelectionContext); we consume
//! them and only re-derive via [`request_tokens_for`] for callers that did not
//! pre-tokenize, the same source of truth `cache_aware_zmq` uses.
//!
//! Requests we cannot hash (no body, no tokenizer, no published block size)
//! score `NEUTRAL` on every worker, leaving the decision to the other scorers.

use super::{ScoreContext, Scorer};
use crate::policies::kv_events::{
    compute_block_hashes, compute_block_hashes_bigram, BlockSizeOracle, HashTree,
};
use crate::policies::request_tokens_for;
use crate::tokenizer::TokenizerRegistry;
use crate::workers::Worker;
use std::sync::Arc;

/// Score used when there is no cache signal. Higher is better, so a neutral
/// scorer sits at the top of the range and lets other scorers decide.
const NEUTRAL: f32 = 1.0;

/// Prefix-depth machinery behind [`PrefixCacheScorer`], and the one place any
/// future [`Filter`](super::Filter) reusing prefix depth should get it from, so
/// there is exactly **one** implementation of "which tokens do we hash".
pub struct PrefixDepthProbe {
    /// Written by the `KvEventIndex` pump; read-only here.
    tree: Arc<HashTree>,
    tokenizers: Arc<TokenizerRegistry>,
    /// The router must hash at the same block size the engines publish at,
    /// or the hashes won't line up.
    block_size_oracle: Arc<BlockSizeOracle>,
}

impl std::fmt::Debug for PrefixDepthProbe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefixDepthProbe")
            .field("tree_nodes", &self.tree.node_count())
            .finish()
    }
}

impl PrefixDepthProbe {
    pub fn new(
        tree: Arc<HashTree>,
        tokenizers: Arc<TokenizerRegistry>,
        block_size_oracle: Arc<BlockSizeOracle>,
    ) -> Self {
        Self {
            tree,
            tokenizers,
            block_size_oracle,
        }
    }

    /// Fraction of this request's block chain that each of `ctx.candidates()`
    /// holds, in `[0, 1]`, parallel to the candidate slice. `None` when the
    /// request is unhashable, the same condition under which
    /// [`PrefixCacheScorer`] returns `NEUTRAL`. Equivalent to
    /// [`Self::worker_depth`] per candidate, but shares the k-loop across the
    /// set: `match_prefix(hashes[..k])` names every worker at depth `k`.
    pub fn candidate_depths(&self, ctx: &ScoreContext<'_>) -> Option<Vec<f32>> {
        let hashes = self.request_block_hashes(ctx)?;
        let candidates = ctx.candidates();
        let mut depth = vec![0usize; candidates.len()];
        let mut alive = vec![true; candidates.len()];
        for k in 1..=hashes.len() {
            let m = self.tree.match_prefix(None, &hashes[..k]);
            // matched_blocks < k means the returned workers sit at a
            // shallower node, so nobody reaches depth k on this path.
            if m.matched_blocks != k {
                break;
            }
            let mut any_alive = false;
            for (i, w) in candidates.iter().enumerate() {
                if !alive[i] {
                    continue;
                }
                if m.workers.iter().any(|kw| kw.url == w.url) {
                    depth[i] = k;
                    any_alive = true;
                } else {
                    alive[i] = false;
                }
            }
            if !any_alive {
                break;
            }
        }
        let blocks = hashes.len() as f32;
        Some(depth.into_iter().map(|d| d as f32 / blocks).collect())
    }

    /// `None` when the request cannot be hashed: no body, no tokenizer, no
    /// block size, or an empty chain.
    ///
    /// Token source, in the same priority order `cache_aware_zmq` uses so both
    /// policies query the tree with identical hashes: the ids computed once at
    /// ingress if present, otherwise re-derived from the body.
    pub fn request_block_hashes(&self, ctx: &ScoreContext<'_>) -> Option<Vec<i64>> {
        let block_size = self.block_size_oracle.get()? as usize;

        let fallback_ids;
        let tokens: &[u32] = match ctx.selection().request_tokens() {
            Some(t) if !t.is_empty() => t,
            _ => {
                let body = ctx.selection().request_body().filter(|b| !b.is_empty())?;
                let value: serde_json::Value = serde_json::from_slice(body).ok()?;
                let rt = request_tokens_for(&self.tokenizers, ctx.selection().model(), &value)?;
                fallback_ids = rt.ids;
                &fallback_ids
            }
        };

        // EAGLE-family workers hash KV blocks over token bigrams. The query
        // hashes must use the same variant the workers publish at, or every
        // lookup misses and the cache term is silently dead.
        let hashes = if self.block_size_oracle.is_bigram() {
            compute_block_hashes_bigram(tokens, block_size)
        } else {
            compute_block_hashes(tokens, block_size)
        };
        if hashes.is_empty() {
            None
        } else {
            Some(hashes)
        }
    }

    /// Largest `k` such that this worker is in `match_prefix(hashes[..k])`.
    pub fn worker_depth(&self, url: &str, hashes: &[i64]) -> usize {
        let mut depth = 0usize;
        for k in 1..=hashes.len() {
            let m = self.tree.match_prefix(None, &hashes[..k]);
            if m.matched_blocks == k && m.workers.iter().any(|w| w.url == url) {
                depth = k;
            } else {
                break;
            }
        }
        depth
    }

    /// Tokens per KV block, as the engines publish them. `None` before the
    /// first worker has reported a page size. Exposed so a token-denominated
    /// scorer need not keep a second `BlockSizeOracle` handle.
    pub fn block_size(&self) -> Option<usize> {
        self.block_size_oracle.get().map(|b| b as usize)
    }
}

/// Scores workers by continuous KV-cache prefix-hit depth in `[0, 1]`.
pub struct PrefixCacheScorer {
    weight: f32,
    probe: PrefixDepthProbe,
}

impl std::fmt::Debug for PrefixCacheScorer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefixCacheScorer")
            .field("weight", &self.weight)
            .field("probe", &self.probe)
            .finish()
    }
}

impl PrefixCacheScorer {
    /// `weight` is the non-negative multiplier applied in the fused sum.
    pub fn new(
        weight: f32,
        tree: Arc<HashTree>,
        tokenizers: Arc<TokenizerRegistry>,
        block_size_oracle: Arc<BlockSizeOracle>,
    ) -> Self {
        Self {
            weight,
            probe: PrefixDepthProbe::new(tree, tokenizers, block_size_oracle),
        }
    }
}

impl Scorer for PrefixCacheScorer {
    fn score(&self, worker: &Arc<Worker>, ctx: &ScoreContext<'_>) -> f32 {
        let Some(hashes) = self.probe.request_block_hashes(ctx) else {
            return NEUTRAL;
        };
        // Deliberately the single-worker walk, not `candidate_depths`: a
        // `Scorer` is asked about one worker at a time, so taking one slot out
        // of a set-wide result would do the set's work once per member.
        let depth = self.probe.worker_depth(&worker.url, &hashes);
        depth as f32 / hashes.len() as f32
    }

    fn weight(&self) -> f32 {
        self.weight
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{tiny_registry, worker_with_load};
    use super::*;
    use crate::discovery::ModelId;
    use crate::policies::kv_events::tree::KvWorkerId;
    use crate::policies::SelectionContext;
    use crate::tokenizer::adapter;

    fn oracle(block_size: u32) -> Arc<BlockSizeOracle> {
        let o = BlockSizeOracle::new();
        o.try_set(block_size).expect("fresh oracle accepts set");
        o
    }

    fn encode(registry: &TokenizerRegistry, text: &str) -> Vec<u32> {
        adapter::encode(&registry.get("tiny").unwrap(), text).unwrap()
    }

    fn score_one(
        scorer: &PrefixCacheScorer,
        worker: &Arc<Worker>,
        candidates: &[Arc<Worker>],
        body: &[u8],
    ) -> f32 {
        let model = ModelId("tiny".into());
        let sel = SelectionContext::new(&model, Some(body));
        let ctx = ScoreContext::new(&sel, candidates);
        scorer.score(worker, &ctx)
    }

    /// Depth is continuous, not binary: whole prefix 1.0, half strictly inside
    /// `(0, 1)`, none 0.0. Also the raw-prompt path — a `/v1/completions`-shaped
    /// body on a model with no chat encoder is hashed from the prompt text.
    #[test]
    fn depth_is_the_fraction_of_the_chain_the_worker_holds() {
        let registry = tiny_registry();
        assert!(!registry.has_chat_encoder("tiny"), "no-chat-encoder path");
        let text = "hello world hello world hello world hello world";
        let bs = 4u32;
        let hashes = compute_block_hashes(&encode(&registry, text), bs as usize);
        assert!(hashes.len() >= 2, "need ≥2 blocks for a partial hit");
        let partial_len = hashes.len() / 2;

        let tree = Arc::new(HashTree::new());
        tree.insert(&KvWorkerId::new("http://a".into(), 0), None, &hashes);
        tree.insert(
            &KvWorkerId::new("http://b".into(), 0),
            None,
            &hashes[..partial_len],
        );

        let scorer = PrefixCacheScorer::new(3.0, tree, registry, oracle(bs));
        // a holds it all, b the first half, c nothing.
        let workers: Vec<_> = ["http://a", "http://b", "http://c"]
            .into_iter()
            .map(|u| worker_with_load(u, 0))
            .collect();
        let body = serde_json::to_vec(&serde_json::json!({ "prompt": text })).unwrap();
        let score = |w| score_one(&scorer, w, &workers, &body);

        let expected = partial_len as f32 / hashes.len() as f32;
        for (i, want) in [(0, 1.0), (1, expected), (2, 0.0)] {
            let got = score(&workers[i]);
            assert!(
                (got - want).abs() < 1e-6,
                "{} must score {want}, got {got}",
                workers[i].url
            );
        }
        let partial = score(&workers[1]);
        assert!(
            partial > 0.0 && partial < 1.0,
            "a partial hit must be strictly inside (0,1), got {partial}"
        );
    }

    /// A request the scorer cannot hash scores `NEUTRAL` on every worker rather
    /// than 0.0, so an absent cache signal does not penalize anyone.
    #[test]
    fn unhashable_request_is_neutral() {
        let a = worker_with_load("http://a", 0);
        let model = ModelId("tiny".into());
        for (why, body, oracle) in [
            ("no body", None, oracle(4)),
            (
                "no published block size",
                Some(&br#"{"prompt":"hello world"}"#[..]),
                BlockSizeOracle::new(),
            ),
        ] {
            let scorer =
                PrefixCacheScorer::new(3.0, Arc::new(HashTree::new()), tiny_registry(), oracle);
            let sel = SelectionContext::new(&model, body);
            let ctx = ScoreContext::new(&sel, std::slice::from_ref(&a));
            assert_eq!(scorer.score(&a, &ctx), NEUTRAL, "{why} → neutral");
        }
    }

    /// Both halves of *Which tokens we hash*, on one fixture whose tree holds the
    /// chain of the **chat-templated** stream the engines cached. `body fallback`
    /// pins that a chat body with no ingress ids is templated here — hashing the
    /// raw joined `messages[*].content` would differ from block 0 on and the
    /// holder would score 0.0 like everyone else. `ingress ids` pins that supplied
    /// ids are used *instead of* the body, by handing over a body whose own tokens
    /// cannot reach the tree; that is what keeps this scorer and `cache_aware_zmq`
    /// querying with identical hashes.
    #[test]
    fn the_chat_templated_ingress_tokens_are_what_gets_hashed() {
        let registry = tiny_registry();
        registry.attach_chat_template_for_test(
            "tiny",
            &serde_json::json!({
                "chat_template": "{{ bos_token }}{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}<|assistant|>",
                "bos_token": "<s>",
            }),
        );
        let bs = 4u32;
        let content = "hello world hello world hello world";
        let messages = serde_json::json!([{"role": "user", "content": content}]);
        let templated = registry.encode_chat("tiny", &messages).unwrap();
        let hashes = compute_block_hashes(&templated, bs as usize);
        assert!(!hashes.is_empty(), "need ≥1 templated block");
        // Without this the raw and templated paths would agree and both arms
        // below would pass for the wrong reason.
        assert_ne!(
            hashes,
            compute_block_hashes(&encode(&registry, content), bs as usize),
            "templated and raw hashes must differ, or this test is vacuous"
        );

        let tree = Arc::new(HashTree::new());
        tree.insert(&KvWorkerId::new("http://a".into(), 0), None, &hashes);
        let scorer = PrefixCacheScorer::new(1.0, tree, registry, oracle(bs));
        let a = worker_with_load("http://a", 0);
        let model = ModelId("tiny".into());
        let chat = serde_json::to_vec(&serde_json::json!({"model": "tiny", "messages": messages}))
            .unwrap();
        let raw = serde_json::to_vec(&serde_json::json!({ "prompt": content })).unwrap();

        for (path, sel) in [
            ("body fallback", SelectionContext::new(&model, Some(&chat))),
            (
                "ingress ids",
                SelectionContext::new(&model, Some(&raw)).with_request_tokens(Some(&templated)),
            ),
        ] {
            let ctx = ScoreContext::new(&sel, std::slice::from_ref(&a));
            let s = scorer.score(&a, &ctx);
            assert!(
                (s - 1.0).abs() < 1e-6,
                "{path}: the holder of the whole templated prefix must score 1.0, got {s}"
            );
        }
    }

    /// EAGLE-family workers publish bigram-hashed blocks, so this scorer must
    /// branch on the oracle's flag as `cache_aware_zmq` does, or the cache term
    /// is silently dead for the whole cluster. The holder assertion alone would
    /// be satisfiable by the unhashable-request `NEUTRAL` (also 1.0), so a
    /// non-holder is pinned at 0.0 in the same pipeline — reachable only by
    /// actually hashing and missing.
    #[test]
    fn bigram_cluster_is_scored_with_bigram_hashes() {
        let registry = tiny_registry();
        let bs = 4u32;
        let text = "hello world hello world hello world";
        let ids = encode(&registry, text);
        let bigram_hashes = compute_block_hashes_bigram(&ids, bs as usize);
        assert!(!bigram_hashes.is_empty());
        assert_ne!(
            bigram_hashes,
            compute_block_hashes(&ids, bs as usize),
            "bigram and unigram hashings must differ, or this test is vacuous"
        );
        let tree = Arc::new(HashTree::new());
        tree.insert(&KvWorkerId::new("http://a".into(), 0), None, &bigram_hashes);

        let o = oracle(bs);
        o.set_bigram(true);
        let scorer = PrefixCacheScorer::new(1.0, tree, registry, o);
        let candidates: Vec<_> = ["http://a", "http://b"]
            .into_iter()
            .map(|u| worker_with_load(u, 0))
            .collect();
        let body = serde_json::to_vec(&serde_json::json!({ "prompt": text })).unwrap();

        let s = score_one(&scorer, &candidates[0], &candidates, &body);
        assert!((s - 1.0).abs() < 1e-6, "holder must score 1.0, got {s}");
        assert_eq!(
            score_one(&scorer, &candidates[1], &candidates, &body),
            0.0,
            "a non-holder at 0.0 proves the request was hashed and missed, so \
             the 1.0 above is a real hit and not NEUTRAL"
        );
    }
}
