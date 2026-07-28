// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::config::{Config, FusedSelectorConfig, ModelConfig, PolicyKind};
use crate::discovery::ModelId;
use crate::policies::{
    cache_aware_zmq::CacheAwareZmqPolicy,
    kv_events::{BlockSizeOracle, HashTree},
    load_based::LoadBasedPolicy,
    power_of_two::PowerOfTwoChoicesPolicy,
    random::RandomPolicy,
    round_robin::RoundRobinPolicy,
    scoring::{
        load_scorer::LoadScorer,
        pickers::{ArgmaxSelector, SoftmaxSelector},
        prefix_cache_scorer::PrefixCacheScorer,
        Filter, ScoredPolicy, Selector,
    },
    sticky::StickyPolicy,
    Policy, PolicyRegistry,
};
use crate::tokenizer::TokenizerRegistry;
use anyhow::Result;
use std::sync::Arc;
use std::time::Duration;

/// Build a dependency-free policy for use as the sticky-session fallback
/// (keyless requests + initial pin of a new key). `Cli::into_config`
/// validates `--sticky-fallback-policy` to one of these four, so the
/// `CacheAwareZmq`/`Sticky` arms are never reached in practice.
fn build_sticky_fallback(kind: PolicyKind) -> Arc<dyn Policy> {
    match kind {
        PolicyKind::RoundRobin => Arc::new(RoundRobinPolicy::new()),
        PolicyKind::Random => Arc::new(RandomPolicy::new()),
        PolicyKind::PowerOfTwo => Arc::new(PowerOfTwoChoicesPolicy::new()),
        PolicyKind::LoadBased => Arc::new(LoadBasedPolicy::new()),
        PolicyKind::CacheAwareZmq | PolicyKind::Sticky | PolicyKind::FusedScore => {
            unreachable!("sticky fallback is validated to be dependency-free in Cli::into_config")
        }
    }
}

/// Construct a [`StickyPolicy`] from a model's `sticky` config (or
/// defaults). Shared by `build_policy` and the test shim so the duration
/// conversion + fallback wiring live in one place.
fn build_sticky(model: &ModelConfig) -> Arc<dyn Policy> {
    let s = model.sticky.clone().unwrap_or_default();
    Arc::new(StickyPolicy::new(
        Duration::from_secs(s.idle_secs),
        Duration::from_secs(s.eviction_interval_secs),
        build_sticky_fallback(s.fallback_policy),
    ))
}

/// Construct a policy for a single model from its [`ModelConfig`] and the
/// process-shared `HashTree` + `TokenizerRegistry` + `BlockSizeOracle`.
///
/// The tree, tokenizer registry, and oracle are only consulted by the
/// cache-aware-zmq variant; other policies ignore them. Callers building
/// all policies for the same process pass the same instances to every
/// model.
pub fn build_policy(
    model: &ModelConfig,
    tree: Arc<HashTree>,
    tokenizers: Arc<TokenizerRegistry>,
    block_size_oracle: Arc<BlockSizeOracle>,
) -> Arc<dyn Policy> {
    match model.policy {
        PolicyKind::RoundRobin => Arc::new(RoundRobinPolicy::new()),
        PolicyKind::Random => Arc::new(RandomPolicy::new()),
        PolicyKind::PowerOfTwo => Arc::new(PowerOfTwoChoicesPolicy::new()),
        PolicyKind::LoadBased => Arc::new(LoadBasedPolicy::new()),
        PolicyKind::CacheAwareZmq => {
            let cache_cfg = model.cache_aware.unwrap_or_default();
            Arc::new(CacheAwareZmqPolicy::new(
                cache_cfg,
                tree,
                tokenizers,
                block_size_oracle,
            ))
        }
        PolicyKind::Sticky => build_sticky(model),
        PolicyKind::FusedScore => build_fused(model, tree, tokenizers, block_size_oracle),
    }
}

/// Assemble the fused Filter→Score→Select pipeline from a model's
/// `fused_score` config (or its defaults).
///
/// Default pipeline: **no filters**, continuous prefix-cache depth as the
/// primary term (weight 1.0), with inverted load as a lighter corrective term
/// (weight 0.7, reference 32) that can still flip the decision when the
/// best-cached worker is saturated, selected by argmax. Each of those numbers
/// is a `--fused-*` flag.
///
/// Values arriving here are already validated by
/// [`crate::config::cli::Cli::into_config`], so this does no re-checking —
/// same as the `cache_aware_zmq` arm above.
fn build_fused(
    model: &ModelConfig,
    tree: Arc<HashTree>,
    tokenizers: Arc<TokenizerRegistry>,
    block_size_oracle: Arc<BlockSizeOracle>,
) -> Arc<dyn Policy> {
    let cfg = model.fused_score.unwrap_or_default();
    let selector: Box<dyn Selector> = match cfg.selector {
        FusedSelectorConfig::Argmax => Box::new(ArgmaxSelector::new()),
        FusedSelectorConfig::Softmax { temperature } => Box::new(SoftmaxSelector::new(temperature)),
    };
    // The pipeline ships with zero filters; the `Filter` stage exists for
    // downstream policies to plug into, not because this one needs it.
    let filters: Vec<Box<dyn Filter>> = vec![];
    Arc::new(ScoredPolicy::new(
        filters,
        vec![
            Box::new(PrefixCacheScorer::new(
                cfg.cache_weight,
                tree,
                tokenizers,
                block_size_oracle,
            )),
            Box::new(LoadScorer::with_reference(
                cfg.load_weight,
                cfg.load_reference,
            )),
        ],
        selector,
    ))
}

/// Compatibility shim used by tests + non-cache-aware code paths. Builds
/// a policy without wiring the cache-aware dependencies; rejects
/// `CacheAwareZmq` to keep the call sites that don't have a `HashTree` /
/// `TokenizerRegistry` to hand from accidentally compiling.
#[cfg(test)]
pub fn build_policy_kind_only(kind: PolicyKind) -> Arc<dyn Policy> {
    match kind {
        PolicyKind::RoundRobin => Arc::new(RoundRobinPolicy::new()),
        PolicyKind::Random => Arc::new(RandomPolicy::new()),
        PolicyKind::PowerOfTwo => Arc::new(PowerOfTwoChoicesPolicy::new()),
        PolicyKind::LoadBased => Arc::new(LoadBasedPolicy::new()),
        PolicyKind::CacheAwareZmq => {
            // Provide an empty tree + empty tokenizer registry + fresh
            // oracle so the test policy is constructible. Production
            // callers go through `build_policy` with the real
            // process-shared instances.
            Arc::new(CacheAwareZmqPolicy::new(
                crate::config::CacheAwareConfig::default(),
                Arc::new(HashTree::new()),
                Arc::new(TokenizerRegistry::default()),
                BlockSizeOracle::new(),
            ))
        }
        PolicyKind::Sticky => {
            let s = crate::config::StickyConfig::default();
            Arc::new(StickyPolicy::new(
                Duration::from_secs(s.idle_secs),
                Duration::from_secs(s.eviction_interval_secs),
                build_sticky_fallback(s.fallback_policy),
            ))
        }
        PolicyKind::FusedScore => {
            // Empty tree + tokenizer + fresh oracle → the prefix term is
            // inert (neutral), so the test policy degrades to load-only.
            Arc::new(ScoredPolicy::new(
                vec![],
                vec![
                    Box::new(PrefixCacheScorer::new(
                        1.0,
                        Arc::new(HashTree::new()),
                        Arc::new(TokenizerRegistry::default()),
                        BlockSizeOracle::new(),
                    )),
                    Box::new(LoadScorer::new(0.7)),
                ],
                Box::new(ArgmaxSelector::new()),
            ))
        }
    }
}

pub fn build_registry(
    cfg: &Config,
    tree: Arc<HashTree>,
    tokenizers: Arc<TokenizerRegistry>,
    block_size_oracle: Arc<BlockSizeOracle>,
) -> Result<PolicyRegistry> {
    let reg = PolicyRegistry::default();
    let m = &cfg.model;
    reg.insert(
        ModelId(m.id.clone()),
        build_policy(
            m,
            Arc::clone(&tree),
            Arc::clone(&tokenizers),
            Arc::clone(&block_size_oracle),
        ),
    );
    Ok(reg)
}

/// Convenience for tests + non-cache-aware callers: builds a registry with
/// a fresh, empty `HashTree` and an empty `TokenizerRegistry`. The
/// cache-aware-zmq policy will then degrade to min-load (no tokenizer +
/// no worker-published block size → fallback) — which is exactly what
/// the legacy tests assume.
///
/// Production callers go through [`build_registry`] with the real
/// process-shared instances.
pub fn build_registry_with_defaults(cfg: &Config) -> Result<PolicyRegistry> {
    build_registry(
        cfg,
        Arc::new(HashTree::new()),
        Arc::new(TokenizerRegistry::default()),
        BlockSizeOracle::new(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        ActiveLoadConfig, Config, DiscoveryBackend, ModelConfig, ProxyConfig, ServerConfig,
        StaticUrlsDiscoveryConfig,
    };

    use crate::config::PolicyKind;

    fn cfg_with_model(id: &str, policy: PolicyKind) -> Config {
        Config {
            server: ServerConfig {
                host: "0".into(),
                port: 0,
            },
            observability: Default::default(),
            model: ModelConfig {
                id: id.into(),
                tokenizer_path: "/tmp/x".into(),
                policy,
                circuit_breaker: None,
                cache_aware: None,
                sticky: None,
                fused_score: None,
            },
            discovery: DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
                urls: vec!["http://placeholder:0".into()],
            }),
            proxy: ProxyConfig::default(),
            active_load: ActiveLoadConfig::default(),
        }
    }

    #[test]
    fn build_policy_kind_only_covers_all_variants() {
        // Trivially total — the match is exhaustive over `PolicyKind`.
        let _ = build_policy_kind_only(PolicyKind::RoundRobin);
        let _ = build_policy_kind_only(PolicyKind::Random);
        let _ = build_policy_kind_only(PolicyKind::PowerOfTwo);
        let _ = build_policy_kind_only(PolicyKind::LoadBased);
        let _ = build_policy_kind_only(PolicyKind::CacheAwareZmq);
        let _ = build_policy_kind_only(PolicyKind::Sticky);
        let _ = build_policy_kind_only(PolicyKind::FusedScore);
    }

    /// Every type the `scoring` module can place inside a built policy. Policy
    /// `Debug` reprs name their own type and the composite ones recurse into
    /// what they hold, so searching the rendered repr detects a scoring type
    /// anywhere in a policy tree — including one smuggled in as a sticky
    /// fallback.
    const SCORING_TYPE_NAMES: &[&str] = &[
        "ScoredPolicy",
        "PrefixCacheScorer",
        "LoadScorer",
        "ArgmaxSelector",
        "SoftmaxSelector",
    ];

    /// Types the *default* fused pipeline actually constructs. `SoftmaxSelector`
    /// is deliberately absent — it is selectable but not the default.
    const DEFAULT_FUSED_TYPE_NAMES: &[&str] = &[
        "ScoredPolicy",
        "PrefixCacheScorer",
        "LoadScorer",
        "ArgmaxSelector",
    ];

    /// Build through the production path with inert shared dependencies.
    fn build(kind: PolicyKind) -> Arc<dyn Policy> {
        let cfg = cfg_with_model("m", kind);
        build_policy(
            &cfg.model,
            Arc::new(HashTree::new()),
            Arc::new(TokenizerRegistry::default()),
            BlockSizeOracle::new(),
        )
    }

    /// **The additive claim.** The Filter→Score→Pick framework must be purely
    /// additive: selecting any pre-existing policy constructs nothing from the
    /// `scoring` module. Kinds are enumerated from `clap::ValueEnum` rather than
    /// hand-listed, so a policy added later is covered automatically.
    #[test]
    fn no_pre_existing_policy_constructs_anything_from_the_scoring_module() {
        let all: Vec<PolicyKind> = <PolicyKind as clap::ValueEnum>::value_variants().to_vec();
        assert!(
            all.contains(&PolicyKind::FusedScore) && all.len() >= 7,
            "expected the 6 pre-existing policies + fused_score, got {all:?}",
        );

        for kind in all.iter().copied().filter(|k| *k != PolicyKind::FusedScore) {
            let dbg = format!("{:?}", build(kind));
            for name in SCORING_TYPE_NAMES {
                assert!(
                    !dbg.contains(name),
                    "--policy {kind:?} constructed `{name}` from the scoring module; \
                     the plugin is supposed to be inert unless fused_score is selected. \
                     Debug repr: {dbg}",
                );
            }
        }

        // Positive control. Without this the test would also pass if `Debug`
        // stopped naming types at all, or if `build_policy` started returning
        // the same policy for every kind.
        let dbg = format!("{:?}", build(PolicyKind::FusedScore));
        for name in DEFAULT_FUSED_TYPE_NAMES {
            assert!(
                dbg.contains(name),
                "--policy fused_score must construct `{name}`, else the negative \
                 assertions above prove nothing. Debug repr: {dbg}",
            );
        }
    }

    /// The additive claim is about *behaviour*, not just construction: a
    /// pre-existing policy must still route exactly as it did. Goes through
    /// `build_policy`, the production path — `build_policy_kind_only` has its
    /// own `match`, so a leak in the real factory would not show up there.
    #[test]
    fn pre_existing_policy_routing_behaviour_is_unchanged() {
        use crate::policies::scoring::test_support::worker_with_load;
        use crate::policies::SelectionContext;

        let model = ModelId("m".into());
        let ctx = SelectionContext::new(&model, None);

        // round_robin still hands out workers in slice order, one per call,
        // and wraps — not "least loaded", not "lowest URL".
        let ws = vec![
            worker_with_load("http://a", 0),
            worker_with_load("http://b", 0),
            worker_with_load("http://c", 0),
        ];
        let rr = build(PolicyKind::RoundRobin);
        let seq: Vec<String> = (0..6)
            .map(|_| rr.select(&ws, &ctx).unwrap().url.clone())
            .collect();
        assert_eq!(
            seq,
            ["http://a", "http://b", "http://c", "http://a", "http://b", "http://c"],
            "round_robin must still cycle in slice order",
        );

        // round_robin must still ignore load entirely: the load tiebreak added
        // to `ArgmaxSelector` must not have leaked out of the scoring module.
        let skewed = vec![
            worker_with_load("http://a", 99),
            worker_with_load("http://b", 0),
        ];
        assert_eq!(
            build(PolicyKind::RoundRobin)
                .select(&skewed, &ctx)
                .unwrap()
                .url,
            "http://a",
            "round_robin must stay load-blind",
        );

        // load_based still picks the minimum-load worker.
        let mixed = vec![
            worker_with_load("http://a", 5),
            worker_with_load("http://b", 1),
            worker_with_load("http://c", 9),
        ];
        assert_eq!(
            build(PolicyKind::LoadBased)
                .select(&mixed, &ctx)
                .unwrap()
                .url,
            "http://b",
            "load_based must still select minimum load",
        );
    }

    #[test]
    fn registry_assigns_configured_model() {
        let cfg = cfg_with_model("qwen", PolicyKind::RoundRobin);
        let tree = Arc::new(HashTree::new());
        let tokenizers = Arc::new(TokenizerRegistry::default());
        let reg = build_registry(&cfg, tree, tokenizers, BlockSizeOracle::new()).unwrap();
        assert!(reg.get(&ModelId("qwen".into())).is_some());
        assert!(reg.get(&ModelId("missing".into())).is_none());
    }

    #[test]
    fn cache_aware_zmq_builds_via_factory() {
        let cfg = cfg_with_model("modelA", PolicyKind::CacheAwareZmq);
        let tree = Arc::new(HashTree::new());
        let tokenizers = Arc::new(TokenizerRegistry::default());
        let reg = build_registry(&cfg, tree, tokenizers, BlockSizeOracle::new()).unwrap();
        let p = reg.get(&ModelId("modelA".into())).unwrap();
        // Down-cast probe via Debug — cheaper than carrying a type-tag
        // on the trait. Pinning the debug repr is fine because the field
        // name is part of the file's public test surface.
        let dbg = format!("{p:?}");
        assert!(
            dbg.contains("CacheAwareZmqPolicy"),
            "expected CacheAwareZmqPolicy debug repr, got: {dbg}",
        );
    }

    #[test]
    fn load_based_builds_via_factory() {
        let cfg = cfg_with_model("modelA", PolicyKind::LoadBased);
        let tree = Arc::new(HashTree::new());
        let tokenizers = Arc::new(TokenizerRegistry::default());
        let reg = build_registry(&cfg, tree, tokenizers, BlockSizeOracle::new()).unwrap();
        let p = reg.get(&ModelId("modelA".into())).unwrap();
        let dbg = format!("{p:?}");
        assert!(
            dbg.contains("LoadBasedPolicy"),
            "expected LoadBasedPolicy debug repr, got: {dbg}",
        );
    }

    // ---- fused_score config reaches the built pipeline ------------------

    /// Build a `fused_score` policy from an explicit `FusedScoreConfig`,
    /// through the production `build_policy` path.
    fn build_fused_with(
        fused: Option<crate::config::FusedScoreConfig>,
        tree: Arc<HashTree>,
        registry: Arc<TokenizerRegistry>,
        oracle: Arc<BlockSizeOracle>,
    ) -> Arc<dyn Policy> {
        let mut cfg = cfg_with_model("tiny", PolicyKind::FusedScore);
        cfg.model.fused_score = fused;
        build_policy(&cfg.model, tree, registry, oracle)
    }

    /// **The `--fused-*` flags must change routing, not just parse.** A flag
    /// that reaches a struct but not the constructed scorer is a knob that
    /// parses, documents and does nothing, and a Debug-repr assertion cannot
    /// tell that apart from a working one.
    ///
    /// Same fixture in every arm — full-prefix holder `a` at 30 of 32 in-flight
    /// vs half-prefix idle `b` — so the only thing that moves is the config.
    #[test]
    fn fused_config_changes_the_routing_decision() {
        use crate::config::{FusedScoreConfig, FusedSelectorConfig};
        use crate::policies::scoring::test_support::{
            split_prefix_fixture, tiny_registry, worker_with_load,
        };
        use crate::policies::SelectionContext;

        let model = ModelId("tiny".into());
        let workers = vec![
            worker_with_load("http://a", 30),
            worker_with_load("http://b", 0),
        ];

        let pick = |fused: Option<FusedScoreConfig>| -> String {
            let registry = tiny_registry();
            let (tree, oracle, body) = split_prefix_fixture(&registry);
            let ctx = SelectionContext::new(&model, Some(&body));
            build_fused_with(fused, tree, registry, oracle)
                .select(&workers, &ctx)
                .unwrap()
                .url
                .clone()
        };

        // Baseline: shipped defaults. `a` is at 94 % of its reference load, so
        // the idle half-holder wins.
        assert_eq!(
            pick(None),
            "http://b",
            "at the shipped defaults the near-saturated full holder must lose",
        );
        // `None` and an explicit default must agree — otherwise
        // `unwrap_or_default()` in the factory is not the identity it claims.
        assert_eq!(pick(Some(FusedScoreConfig::default())), "http://b");

        // Knob 1: --fused-load-reference 128. Nothing else changes. 30
        // in-flight is now 23 % of the reference rather than 94 %, so the load
        // term no longer outweighs a full prefix and the decision flips back.
        assert_eq!(
            pick(Some(FusedScoreConfig {
                load_reference: 128,
                ..FusedScoreConfig::default()
            })),
            "http://a",
            "--fused-load-reference must scale how much a given in-flight count costs",
        );

        // Knob 2: --fused-load-weight 0. Pure cache affinity, load ignored
        // entirely — the same flip, reached by a different knob.
        assert_eq!(
            pick(Some(FusedScoreConfig {
                load_weight: 0.0,
                ..FusedScoreConfig::default()
            })),
            "http://a",
            "--fused-load-weight 0 must leave the cache term alone in charge",
        );

        // Knob 3 (opposite direction): --fused-cache-weight 0. Load alone
        // decides, so the busy full holder loses even though it holds
        // everything — pins that the cache weight is read, not hardcoded 1.0.
        assert_eq!(
            pick(Some(FusedScoreConfig {
                cache_weight: 0.0,
                ..FusedScoreConfig::default()
            })),
            "http://b",
            "--fused-cache-weight 0 must leave the load term alone in charge",
        );

        // Knob 4: the selector, and the temperature only it reads. Checked by
        // repr rather than by a selection, because asserting a sampler's output
        // would make the test depend on randomness. Matched as
        // `selector: <Type>` and not by bare substring: a `SoftmaxSelector`
        // *holds* an `ArgmaxSelector` as its degenerate fallback, so "contains
        // ArgmaxSelector" would be true under both configs.
        let repr = |fused: FusedScoreConfig| -> String {
            let registry = tiny_registry();
            let (tree, oracle, _) = split_prefix_fixture(&registry);
            format!(
                "{:?}",
                build_fused_with(Some(fused), tree, registry, oracle)
            )
        };
        let softmax = repr(FusedScoreConfig {
            selector: FusedSelectorConfig::Softmax { temperature: 0.25 },
            ..FusedScoreConfig::default()
        });
        assert!(
            softmax.contains("selector: SoftmaxSelector") && softmax.contains("temperature: 0.25"),
            "--fused-selector softmax must build a SoftmaxSelector carrying the \
             configured temperature, got: {softmax}",
        );
        let argmax = repr(FusedScoreConfig::default());
        assert!(
            argmax.contains("selector: ArgmaxSelector"),
            "the default selector must stay argmax, got: {argmax}",
        );
    }

    #[test]
    fn sticky_builds_via_factory() {
        let cfg = cfg_with_model("modelA", PolicyKind::Sticky);
        let tree = Arc::new(HashTree::new());
        let tokenizers = Arc::new(TokenizerRegistry::default());
        let reg = build_registry(&cfg, tree, tokenizers, BlockSizeOracle::new()).unwrap();
        let p = reg.get(&ModelId("modelA".into())).unwrap();
        let dbg = format!("{p:?}");
        assert!(
            dbg.contains("StickyPolicy"),
            "expected StickyPolicy debug repr, got: {dbg}",
        );
    }
}
