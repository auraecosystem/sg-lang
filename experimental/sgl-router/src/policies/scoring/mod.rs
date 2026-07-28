// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Pluggable **Filter → Score → Pick** routing framework.
//!
//! ```text
//! candidates = workers.filter(all filters)              // eligibility
//! scored     = candidates.map(w => Σ weight_i · score_i(w, ctx))
//! winner     = selector.select_one(scored)              // argmax or sampled
//! ```
//!
//! This is *additive*: the pre-existing policies are untouched. [`ScoredPolicy`]
//! composes any set of [`Filter`] / [`Scorer`] / [`Selector`] plugins and
//! implements the existing [`Policy`] trait, so it drops into the same
//! [`PolicyRegistry`](super::PolicyRegistry).
//!
//! A selector is *total*: a non-empty candidate set always yields a worker, and
//! if every worker is filtered out the pipeline falls back to the full set
//! rather than failing to route.
//!
//! ## Score convention
//! Every [`Scorer::score`] returns a value in **`[0, 1]`**, **higher is
//! better**, and weights are non-negative multipliers. A scorer with no signal
//! for the current request returns a neutral `1.0` rather than `0.0`, so an
//! absent signal does not penalize a worker.

pub mod load_scorer;
pub mod pickers;
pub mod prefix_cache_scorer;

use super::{Policy, SelectionContext};
use crate::workers::Worker;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Scoring-time view handed to every [`Filter`] and [`Scorer`]: the
/// request-level [`SelectionContext`] plus the candidate set, so a scorer that
/// normalizes relative to the field need not reach into global state.
pub struct ScoreContext<'a> {
    sel: &'a SelectionContext<'a>,
    candidates: &'a [Arc<Worker>],
    decision: u64,
}

impl<'a> ScoreContext<'a> {
    pub fn new(sel: &'a SelectionContext<'a>, candidates: &'a [Arc<Worker>]) -> Self {
        Self {
            sel,
            candidates,
            decision: 0,
        }
    }

    /// Stamp this context with the id of the routing decision it serves.
    /// [`ScoredPolicy::select`] does this once per call; a context built
    /// directly keeps the default `0`.
    pub fn with_decision(mut self, decision: u64) -> Self {
        self.decision = decision;
        self
    }

    /// Monotonic id of the [`ScoredPolicy::select`] call this context belongs to,
    /// shared by every filter and scorer within one decision so a per-*candidate*
    /// diagnostic can be regrouped by decision. Concurrent `select` calls
    /// interleave, so timestamps cannot recover that grouping.
    pub fn decision(&self) -> u64 {
        self.decision
    }

    /// The underlying request-level selection context (model + body).
    pub fn selection(&self) -> &SelectionContext<'a> {
        self.sel
    }

    /// Workers that survived filtering — the set being scored.
    pub fn candidates(&self) -> &[Arc<Worker>] {
        self.candidates
    }
}

/// Eligibility gate: narrow the candidate set before scoring. Called once per
/// request with the surviving pool in [`ScoreContext::candidates`].
///
/// The set-level shape is deliberate: a per-worker `keep(worker) -> bool`
/// cannot express a top-k or a two-subset comparison without rebuilding the
/// whole picture, and re-hashing the request, once per worker.
///
/// Implementations must return a subset of `ctx.candidates()`. An empty set
/// means "no worker is eligible", which [`ScoredPolicy::select`] resolves with
/// its cold-start fallback rather than failing to route.
pub trait Filter: Send + Sync + std::fmt::Debug {
    fn retain(&self, ctx: &ScoreContext<'_>) -> Vec<Arc<Worker>>;
}

/// A weighted per-worker scorer, obeying the module-level *Score convention*:
/// [`Self::score`] is in `[0, 1]` and higher is more desirable.
pub trait Scorer: Send + Sync + std::fmt::Debug {
    fn score(&self, worker: &Arc<Worker>, ctx: &ScoreContext<'_>) -> f32;
    fn weight(&self) -> f32;

    /// Called after the selector, exactly once per routed request, on **every**
    /// scorer, naming the worker the selector chose. Defaults to a no-op; it
    /// exists so a *stateful* scorer can keep its own bookkeeping off the
    /// request path.
    ///
    /// It runs **before** the caller takes the worker's dispatch `LoadGuard`,
    /// so `worker.active_load()` does not yet include this request: a scorer
    /// reconciling its own book against it must tolerate being one ahead.
    fn on_selected(&self, _worker: &Arc<Worker>, _ctx: &ScoreContext<'_>) {}
}

/// What the filter chain did to one decision — the payload behind the
/// `fused_score::engagement` debug line.
///
/// A filter with no end-to-end effect is ambiguous: it may have run without ever
/// being the binding constraint, or narrowed nothing at all. Separating those
/// costs a second scoring pass, hence its own tracing target rather than being
/// on by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FilterEngagement {
    /// Candidates the chain removed from the full worker set.
    pub dropped: usize,
    /// The chain removed **every** worker achieving the top aggregate score over
    /// the *unfiltered* set, so the scorers' first choice was not available to
    /// the selector. A **lower** bound on "the filter changed the pick" — the gap
    /// is [`Self::top_cut`] — and under
    /// [`SoftmaxSelector`](pickers::SoftmaxSelector) also an *upper* bound, since
    /// that selector can decline the argmax either way.
    pub binding: bool,
    /// The chain removed at least one, but not all, of the workers within
    /// [`SCORE_EPSILON`] of the best unfiltered score. Bounds `binding`'s
    /// undercount rather than resolving it: whether such a cut *did* move the
    /// winner depends on a tiebreak this diagnostic does not re-run.
    pub top_cut: bool,
}

/// Aggregate scores are `f32` sums of weighted terms, so `binding` must not be
/// reported for a worker that lost by a rounding error.
const SCORE_EPSILON: f32 = 1e-6;

/// Chooses a winner from `(worker, aggregated_score)` pairs. Implementations
/// must be *total*: a non-empty slice always yields `Some`.
pub trait Selector: Send + Sync + std::fmt::Debug {
    fn select_one(&self, scored: &[(Arc<Worker>, f32)]) -> Option<Arc<Worker>>;
}

/// A [`Policy`] assembled from a set of filters, weighted scorers, and a
/// selector. A new scorer plugs in by pushing a `Box<dyn Scorer>` here and
/// registering a name in `factory.rs` — no change to this file.
pub struct ScoredPolicy {
    filters: Vec<Box<dyn Filter>>,
    scorers: Vec<Box<dyn Scorer>>,
    selector: Box<dyn Selector>,
    /// Source of the per-decision id on [`ScoreContext::decision`].
    decisions: AtomicU64,
}

impl std::fmt::Debug for ScoredPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScoredPolicy")
            .field("filters", &self.filters)
            .field("scorers", &self.scorers)
            .field("selector", &self.selector)
            .finish()
    }
}

impl ScoredPolicy {
    pub fn new(
        filters: Vec<Box<dyn Filter>>,
        scorers: Vec<Box<dyn Scorer>>,
        selector: Box<dyn Selector>,
    ) -> Self {
        Self {
            filters,
            scorers,
            selector,
            decisions: AtomicU64::new(0),
        }
    }

    /// Builder-style: append a filter.
    pub fn with_filter(mut self, f: Box<dyn Filter>) -> Self {
        self.filters.push(f);
        self
    }

    /// Shared by the real scoring pass and the engagement counterfactual so the
    /// two cannot drift.
    fn aggregate(&self, worker: &Arc<Worker>, ctx: &ScoreContext<'_>) -> f32 {
        self.scorers
            .iter()
            .map(|s| s.weight() * s.score(worker, ctx))
            .sum()
    }

    /// Did the filter chain actually constrain this decision? See
    /// [`FilterEngagement`].
    ///
    /// Scored over the **full** worker set, not over `retained`: that is the set
    /// the question is about. [`Scorer::on_selected`] is deliberately not fired
    /// here — a diagnostic that moved a stateful scorer's book would change the
    /// behaviour it was reporting on.
    fn engagement(
        &self,
        workers: &[Arc<Worker>],
        retained: &[Arc<Worker>],
        ctx: &SelectionContext<'_>,
        decision: u64,
    ) -> FilterEngagement {
        let dropped = workers.len().saturating_sub(retained.len());
        if dropped == 0 {
            return FilterEngagement {
                dropped: 0,
                binding: false,
                top_cut: false,
            };
        }
        let fctx = ScoreContext::new(ctx, workers).with_decision(decision);
        // Materialized rather than folded: the top set is relative to a maximum
        // only known after the last worker is scored.
        let scored: Vec<(f32, bool)> = workers
            .iter()
            .map(|w| {
                (
                    self.aggregate(w, &fctx),
                    retained.iter().any(|r| Arc::ptr_eq(r, w)),
                )
            })
            .collect();
        let best_all = scored.iter().fold(f32::NEG_INFINITY, |m, (s, _)| m.max(*s));
        let top: Vec<bool> = scored
            .iter()
            .filter(|(s, _)| *s + SCORE_EPSILON >= best_all)
            .map(|(_, kept)| *kept)
            .collect();
        let top_kept = top.iter().filter(|k| **k).count();
        FilterEngagement {
            dropped,
            binding: top_kept == 0,
            top_cut: top_kept > 0 && top_kept < top.len(),
        }
    }

    /// Builder-style: append a scorer.
    pub fn with_scorer(mut self, s: Box<dyn Scorer>) -> Self {
        self.scorers.push(s);
        self
    }
}

impl Policy for ScoredPolicy {
    fn select(&self, workers: &[Arc<Worker>], ctx: &SelectionContext<'_>) -> Option<Arc<Worker>> {
        if workers.is_empty() {
            return None;
        }
        // Relaxed: a grouping label for diagnostics, not a synchronization edge.
        let decision = self.decisions.fetch_add(1, Ordering::Relaxed);
        let mut candidates: Vec<Arc<Worker>> = workers.to_vec();
        for flt in &self.filters {
            candidates = {
                let fctx = ScoreContext::new(ctx, &candidates).with_decision(decision);
                flt.retain(&fctx)
            };
            if candidates.is_empty() {
                break;
            }
        }
        // Cold-start fallback: route over the full set rather than not at all.
        let scored_over: Vec<Arc<Worker>> = if candidates.is_empty() {
            workers.to_vec()
        } else {
            candidates
        };

        // One line per decision, including the ones the chain left alone, so
        // the denominator is in the log too.
        if !self.filters.is_empty()
            && tracing::enabled!(target: "fused_score::engagement", tracing::Level::DEBUG)
        {
            let e = self.engagement(workers, &scored_over, ctx, decision);
            tracing::debug!(
                target: "fused_score::engagement",
                decision,
                before = workers.len(),
                after = scored_over.len(),
                dropped = e.dropped,
                binding = e.binding,
                top_cut = e.top_cut,
                "filter_engagement"
            );
        }

        let sctx = ScoreContext::new(ctx, &scored_over).with_decision(decision);
        let scored: Vec<(Arc<Worker>, f32)> = scored_over
            .iter()
            .map(|w| (w.clone(), self.aggregate(w, &sctx)))
            .collect();

        let winner = self.selector.select_one(&scored)?;
        // Kept out of the selector so a `Selector` stays a pure function of the
        // scored pairs, and every scorer sees the same winner whichever picker
        // chose it.
        for s in &self.scorers {
            s.on_selected(&winner, &sctx);
        }
        Some(winner)
    }

    /// `true`: [`PrefixCacheScorer`](prefix_cache_scorer::PrefixCacheScorer)
    /// routes by prompt prefix, so it wants the ingress-tokenized ids for the
    /// same reason `cache_aware_zmq` does — without them a prefix-routed model
    /// with **no** chat encoder is never tokenized at ingress and every scored
    /// request re-derives the ids. Read off the *selected* policy only, so no
    /// other policy's behaviour changes.
    fn needs_request_tokens(&self) -> bool {
        true
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
    use crate::workers::Worker;
    use std::sync::Arc;

    /// Build a plain worker with `n` in-flight requests already registered.
    pub fn worker_with_load(url: &str, load: usize) -> Arc<Worker> {
        let w = Arc::new(Worker::new(WorkerSpec {
            id: WorkerId(url.into()),
            url: url.into(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("m".into())],
            bootstrap_port: None,
        }));
        // active_load() reads active_requests; bump it via load guards that we
        // deliberately leak for the lifetime of the test worker.
        for _ in 0..load {
            std::mem::forget(w.load_guard());
        }
        w
    }

    /// A tree where `http://a` holds the FULL block chain of the returned request
    /// body and `http://b` holds HALF of it, plus the matching block-size oracle.
    pub fn split_prefix_fixture(
        registry: &Arc<crate::tokenizer::TokenizerRegistry>,
    ) -> (
        Arc<crate::policies::kv_events::HashTree>,
        Arc<crate::policies::kv_events::BlockSizeOracle>,
        Vec<u8>,
    ) {
        use crate::policies::kv_events::{
            compute_block_hashes, tree::KvWorkerId, BlockSizeOracle, HashTree,
        };

        let text = "hello world hello world hello world hello world";
        let block_size = 4u32;
        let ids = crate::tokenizer::adapter::encode(&registry.get("tiny").unwrap(), text).unwrap();
        let hashes = compute_block_hashes(&ids, block_size as usize);
        assert!(hashes.len() >= 2, "need >=2 blocks for a partial hit");

        let tree = Arc::new(HashTree::new());
        tree.insert(&KvWorkerId::new("http://a".into(), 0), None, &hashes);
        tree.insert(
            &KvWorkerId::new("http://b".into(), 0),
            None,
            &hashes[..hashes.len() / 2],
        );
        let oracle = BlockSizeOracle::new();
        oracle.try_set(block_size).unwrap();
        let body = serde_json::to_vec(&serde_json::json!({ "prompt": text })).unwrap();
        (tree, oracle, body)
    }

    /// Tiny-tokenizer registry (model id `tiny`), so a request is actually
    /// hashable and `PrefixCacheScorer` returns a real depth rather than its
    /// unhashable-request `NEUTRAL`. Same fixture the cache-aware tests use.
    pub fn tiny_registry() -> Arc<crate::tokenizer::TokenizerRegistry> {
        let cfg = crate::config::Config {
            server: crate::config::ServerConfig {
                host: "0".into(),
                port: 0,
            },
            observability: Default::default(),
            model: crate::config::ModelConfig {
                id: "tiny".into(),
                tokenizer_path: "tests/fixtures/tiny_tokenizer.json".into(),
                policy: crate::config::PolicyKind::RoundRobin,
                circuit_breaker: None,
                cache_aware: None,
                sticky: None,
                fused_score: None,
            },
            discovery: crate::config::DiscoveryBackend::StaticUrls(
                crate::config::StaticUrlsDiscoveryConfig {
                    urls: vec!["http://placeholder:0".into()],
                },
            ),
            proxy: crate::config::ProxyConfig::default(),
            active_load: crate::config::ActiveLoadConfig::default(),
        };
        Arc::new(
            crate::tokenizer::TokenizerRegistry::load_from_config(&cfg).expect("tiny tokenizer"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::load_scorer::LoadScorer;
    use super::pickers::ArgmaxSelector;
    use super::prefix_cache_scorer::PrefixCacheScorer;
    use super::test_support::{split_prefix_fixture, tiny_registry, worker_with_load};
    use super::*;
    use crate::discovery::ModelId;
    use crate::policies::kv_events::{BlockSizeOracle, HashTree};
    use crate::tokenizer::TokenizerRegistry;

    /// The weights `factory.rs`'s `PolicyKind::FusedScore` arm ships, so a test
    /// claiming to run "at the defaults" cannot drift from them silently.
    const DEFAULT_CACHE_W: f32 = 1.0;
    const DEFAULT_LOAD_W: f32 = 0.7;

    fn fused_at_defaults(
        tree: Arc<HashTree>,
        registry: Arc<TokenizerRegistry>,
        oracle: Arc<BlockSizeOracle>,
    ) -> ScoredPolicy {
        ScoredPolicy::new(
            vec![],
            vec![
                Box::new(PrefixCacheScorer::new(
                    DEFAULT_CACHE_W,
                    tree,
                    registry,
                    oracle,
                )),
                Box::new(LoadScorer::new(DEFAULT_LOAD_W)),
            ],
            Box::new(ArgmaxSelector::new()),
        )
    }

    #[derive(Debug)]
    struct DropAll;
    impl Filter for DropAll {
        fn retain(&self, _ctx: &ScoreContext<'_>) -> Vec<Arc<Worker>> {
            Vec::new()
        }
    }

    /// Keeps every worker whose url is in the allowed list.
    #[derive(Debug)]
    struct KeepOnly(Vec<&'static str>);
    impl Filter for KeepOnly {
        fn retain(&self, ctx: &ScoreContext<'_>) -> Vec<Arc<Worker>> {
            ctx.candidates()
                .iter()
                .filter(|w| self.0.iter().any(|u| *u == w.url))
                .cloned()
                .collect()
        }
    }

    fn engagement_of(filter: Box<dyn Filter>, workers: &[Arc<Worker>]) -> FilterEngagement {
        let policy = ScoredPolicy::new(
            vec![],
            vec![Box::new(LoadScorer::new(1.0))],
            Box::new(ArgmaxSelector::new()),
        );
        let model = ModelId("m".into());
        let ctx = SelectionContext::new(&model, None);
        let sctx = ScoreContext::new(&ctx, workers);
        let retained = filter.retain(&sctx);
        policy.engagement(workers, &retained, &ctx, 0)
    }

    /// The cases the diagnostic exists to separate: a filter that narrowed
    /// nothing, one that cut a worker the scorers did not want, one that cut
    /// their first choice, and the near-tie in which `binding` undercounts
    /// because an equal-scoring twin survives.
    #[test]
    fn engagement_separates_a_filter_that_cut_from_one_that_bound() {
        // `LoadScorer` ranks these a > b > c (lower load is better), and in
        // `tied_top` a and b tie at the top with c out of the running.
        let ranked = vec![
            worker_with_load("a", 1),
            worker_with_load("b", 5),
            worker_with_load("c", 9),
        ];
        let tied_top = vec![
            worker_with_load("a", 1),
            worker_with_load("b", 1),
            worker_with_load("c", 9),
        ];

        #[rustfmt::skip]
        let cases = [
            (&ranked, vec!["a", "b", "c"], (0, false, false), "narrowing nothing is inert"),
            (&ranked, vec!["a", "b"], (1, false, false), "cutting a worker the scorers did not want is not binding"),
            (&ranked, vec!["b", "c"], (1, true, false), "cutting the top-scored worker is the pick-changing case"),
            (&tied_top, vec!["b", "c"], (1, false, true), "an equal-scoring twin keeps the score available, but the top set was cut into"),
            (&tied_top, vec!["a", "b"], (1, false, false), "the whole tied top set survived, so there is no undercount"),
        ];
        for (workers, keep, (dropped, binding, top_cut), why) in cases {
            assert_eq!(
                engagement_of(Box::new(KeepOnly(keep.clone())), workers),
                FilterEngagement {
                    dropped,
                    binding,
                    top_cut
                },
                "keeping {keep:?}: {why}",
            );
        }
    }

    /// Records every `on_selected` notification and how many candidates the
    /// context carried, so a test can assert both the winner's identity and that
    /// the hook sees the post-filter set. Scores flat, so the winner comes from
    /// the *other* scorer; the log is shared across clones.
    #[derive(Debug, Default, Clone)]
    struct RecordingScorer {
        seen: Arc<parking_lot::Mutex<Vec<(String, usize)>>>,
    }
    impl Scorer for RecordingScorer {
        fn score(&self, _worker: &Arc<Worker>, _ctx: &ScoreContext<'_>) -> f32 {
            1.0
        }
        fn weight(&self) -> f32 {
            0.0
        }
        fn on_selected(&self, worker: &Arc<Worker>, ctx: &ScoreContext<'_>) {
            self.seen
                .lock()
                .push((worker.url.clone(), ctx.candidates().len()));
        }
    }

    /// The feedback edge fires once per routed request, on every scorer, with
    /// the worker the *selector* returned — not the one this scorer preferred —
    /// and never at all when nothing was routed, so a stateful scorer cannot
    /// book a dispatch that did not happen.
    #[test]
    fn on_selected_reports_the_selected_worker_once_per_route() {
        let workers = vec![
            worker_with_load("http://a", 5),
            worker_with_load("http://b", 1),
            worker_with_load("http://c", 9),
        ];
        let recorder = RecordingScorer::default();
        let policy = ScoredPolicy::new(
            vec![],
            vec![Box::new(LoadScorer::new(1.0)), Box::new(recorder.clone())],
            Box::new(ArgmaxSelector::new()),
        );
        let model = ModelId("m".into());
        let ctx = SelectionContext::new(&model, None);

        policy.select(&workers, &ctx).unwrap();
        policy.select(&workers, &ctx).unwrap();
        // Nothing routed → nobody notified.
        assert!(policy.select(&[], &ctx).is_none());
        assert_eq!(
            *recorder.seen.lock(),
            vec![("http://b".to_string(), 3); 2],
            "one notification per routed select(), not per scored worker, naming \
             the selector's winner with the scored candidate set attached"
        );
    }

    /// Records the decision id every filter/scorer invocation was handed.
    #[derive(Debug, Default)]
    struct DecisionLog {
        scored: parking_lot::Mutex<Vec<u64>>,
        filtered: parking_lot::Mutex<Vec<u64>>,
    }
    #[derive(Debug)]
    struct TapScorer(Arc<DecisionLog>);
    impl Scorer for TapScorer {
        fn score(&self, _w: &Arc<Worker>, ctx: &ScoreContext<'_>) -> f32 {
            self.0.scored.lock().push(ctx.decision());
            1.0
        }
        fn weight(&self) -> f32 {
            1.0
        }
    }
    #[derive(Debug)]
    struct TapFilter(Arc<DecisionLog>);
    impl Filter for TapFilter {
        fn retain(&self, ctx: &ScoreContext<'_>) -> Vec<Arc<Worker>> {
            self.0.filtered.lock().push(ctx.decision());
            ctx.candidates().to_vec()
        }
    }

    /// One decision id per `select`, shared by every filter and scorer call
    /// inside it and different across calls — otherwise a diagnostic emitted
    /// per *candidate* cannot be regrouped into the decision that emitted it.
    #[test]
    fn decision_id_is_constant_within_a_select_and_increments_across_them() {
        let workers = vec![
            worker_with_load("http://a", 1),
            worker_with_load("http://b", 2),
        ];
        let log = Arc::new(DecisionLog::default());
        let policy = ScoredPolicy::new(
            vec![Box::new(TapFilter(Arc::clone(&log)))],
            vec![Box::new(TapScorer(Arc::clone(&log)))],
            Box::new(ArgmaxSelector::new()),
        );
        let model = ModelId("m".into());
        let ctx = SelectionContext::new(&model, None);
        policy.select(&workers, &ctx).unwrap();
        policy.select(&workers, &ctx).unwrap();

        assert_eq!(
            *log.scored.lock(),
            vec![0, 0, 1, 1],
            "both candidates of a decision share its id, and the next decision \
             advances by exactly 1"
        );
        assert_eq!(
            *log.filtered.lock(),
            vec![0, 1],
            "the filter of a decision sees the same id as its scorers"
        );
    }

    /// The fused trade-off, both directions on one fixture: a full-prefix holder
    /// `a` against an idle half-prefix holder `b`, with only `a`'s in-flight
    /// count moving. Re-prefilling half a prompt is real work, so a merely busy
    /// holder keeps the request and a near-saturated one gives it up. Load moving
    /// the decision on its own is what pins the load term as the cause.
    #[test]
    fn default_weights_give_up_a_held_prefix_only_near_saturation() {
        let registry = tiny_registry();
        let reference = load_scorer::DEFAULT_REFERENCE_LOAD;
        for (holder_load, expected) in [(10, "http://a"), (30, "http://b")] {
            let (tree, oracle, body) = split_prefix_fixture(&registry);
            let workers = vec![
                worker_with_load("http://a", holder_load),
                worker_with_load("http://b", 0),
            ];
            let policy = fused_at_defaults(tree, Arc::clone(&registry), oracle);
            let model = ModelId("tiny".into());
            let ctx = SelectionContext::new(&model, Some(&body));
            assert_eq!(
                policy.select(&workers, &ctx).unwrap().url,
                expected,
                "full-prefix holder at {holder_load} of {reference} in-flight",
            );
        }
    }

    /// At the shipped weights, spreading is confined to the no-information case.
    /// A uniformly idle fleet on a prefix nobody holds ties on *both* keys, so
    /// without the rotation every such request would land on one worker; once a
    /// worker really holds the prefix its lead is real and the rotation must stop,
    /// or this is round-robin with extra steps. `http://d` is the *highest* URL,
    /// so a URL-ranked tiebreak could not produce the second half by accident.
    #[test]
    fn default_weights_spread_a_cold_prefix_but_stick_to_a_holder() {
        use crate::policies::kv_events::{compute_block_hashes, tree::KvWorkerId};
        use crate::tokenizer::adapter;

        let registry = tiny_registry();
        let text = "hello world hello world";
        let ids = adapter::encode(&registry.get("tiny").unwrap(), text).unwrap();
        let hashes = compute_block_hashes(&ids, 4);
        // The tie must be a real `depth 0 / n` tie: an unhashable request would
        // tie at NEUTRAL and spread for the wrong reason.
        assert!(!hashes.is_empty(), "the request must be hashable");

        let tree = Arc::new(HashTree::new());
        let oracle = BlockSizeOracle::new();
        oracle.try_set(4).unwrap();
        let policy = fused_at_defaults(Arc::clone(&tree), registry, oracle);

        let workers: Vec<_> = ["http://a", "http://b", "http://c", "http://d"]
            .into_iter()
            .map(|u| worker_with_load(u, 0))
            .collect();
        let body = serde_json::to_vec(&serde_json::json!({ "prompt": text })).unwrap();
        let model = ModelId("tiny".into());
        let ctx = SelectionContext::new(&model, Some(&body));
        let pick_8 = || -> Vec<String> {
            (0..8)
                .map(|_| policy.select(&workers, &ctx).unwrap().url.clone())
                .collect()
        };

        let cold = pick_8();
        for w in &workers {
            assert_eq!(
                cold.iter().filter(|u| **u == w.url).count(),
                2,
                "at the defaults ({DEFAULT_CACHE_W}/{DEFAULT_LOAD_W}) eight cold \
                 requests over four idle workers must be even, got {cold:?}",
            );
        }

        tree.insert(&KvWorkerId::new("http://d".into(), 0), None, &hashes);
        assert_eq!(
            pick_8(),
            vec!["http://d".to_string(); 8],
            "a real cache lead must not be spread away",
        );
    }

    /// The two degenerate inputs: no workers at all cannot be routed, but a
    /// filter chain that removed everyone must still fall back to the full set
    /// rather than drop the request.
    #[test]
    fn no_workers_is_none_but_all_filtered_out_still_routes() {
        let workers = vec![worker_with_load("http://a", 2)];
        let policy = ScoredPolicy::new(
            vec![Box::new(DropAll)],
            vec![Box::new(LoadScorer::new(1.0))],
            Box::new(ArgmaxSelector::new()),
        );
        let model = ModelId("m".into());
        let ctx = SelectionContext::new(&model, None);
        assert!(policy.select(&[], &ctx).is_none());
        assert!(policy.select(&workers, &ctx).is_some());
    }
}
