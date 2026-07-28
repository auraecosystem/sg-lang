// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! [`LoadScorer`] — prefer the least-loaded worker.
//!
//! Maps `Worker::active_load()` (in-flight request count) onto `[0, 1]` against
//! an **absolute reference load**, so lower load scores higher. The reference is
//! absolute rather than the candidate set's own `[min, max]` because a
//! set-relative normalization is scale-free: loads `[7, 8]` would score like
//! `[0, 100]`, so one extra in-flight request spends the *entire* load weight
//! and overrides substantial cache affinity.
//!
//! Beyond the reference the score saturates at 0 rather than going negative, so
//! two workers past their limit tie here and
//! [`ArgmaxSelector`](super::pickers::ArgmaxSelector) resolves that tie by
//! `active_load()`. Distinguishing *degrees* of overload is an eligibility
//! question (a `Filter`), not a desirability one.

use super::{ScoreContext, Scorer};
use crate::workers::Worker;
use std::sync::Arc;

/// In-flight requests at which a worker scores 0, where this term saturates and
/// the pick falls through to the cache term. Deliberately *not* the engine's
/// `--max-running-requests`: lowering the reference toward the admission limit
/// saturates the term sooner, multiplying ties rather than sharpening the load
/// signal. Sweep it per deployment (`--fused-load-reference`).
pub const DEFAULT_REFERENCE_LOAD: usize = 32;

/// Scores workers by inverted in-flight load against an absolute reference.
#[derive(Debug, Clone)]
pub struct LoadScorer {
    weight: f32,
    reference: f32,
}

impl LoadScorer {
    pub fn new(weight: f32) -> Self {
        Self::with_reference(weight, DEFAULT_REFERENCE_LOAD)
    }

    /// As [`Self::new`], with an explicit reference load. Clamped to ≥ 1: a
    /// reference of 0 would divide by zero.
    pub fn with_reference(weight: f32, reference: usize) -> Self {
        Self {
            weight,
            reference: reference.max(1) as f32,
        }
    }
}

impl Scorer for LoadScorer {
    fn score(&self, worker: &Arc<Worker>, _ctx: &ScoreContext<'_>) -> f32 {
        // `active_load()` excludes the request being placed, but including it
        // would add the same amount to every candidate and not change the rank.
        let occupancy = worker.active_load() as f32 / self.reference;
        (1.0 - occupancy).clamp(0.0, 1.0)
    }

    fn weight(&self) -> f32 {
        self.weight
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::worker_with_load;
    use super::super::ScoreContext;
    use super::*;
    use crate::discovery::ModelId;
    use crate::policies::SelectionContext;

    fn score_all(scorer: &LoadScorer, workers: &[Arc<Worker>]) -> Vec<f32> {
        let model = ModelId("m".into());
        let sel = SelectionContext::new(&model, None);
        let ctx = ScoreContext::new(&sel, workers);
        workers.iter().map(|w| scorer.score(w, &ctx)).collect()
    }

    /// Occupancy maps linearly onto `[0, 1]` and then saturates: past the
    /// reference the score stays at 0 rather than going negative, so two
    /// overloaded workers tie here and `ArgmaxSelector`'s load tiebreak is what
    /// still separates them. A reference of 0 clamps to 1 instead of dividing by
    /// zero.
    #[test]
    fn load_maps_onto_the_unit_range_and_saturates() {
        for (reference, load, expected) in [
            (10, 0, 1.0),
            (10, 5, 0.5),
            (10, 10, 0.0),
            (32, 500, 0.0),
            (0, 1, 0.0),
        ] {
            let workers = vec![worker_with_load("http://a", load)];
            let got = score_all(&LoadScorer::with_reference(1.0, reference), &workers)[0];
            assert!(
                (got - expected).abs() < 1e-6 && got.is_finite(),
                "load {load} of reference {reference} → {expected}, got {got}"
            );
        }
    }

    #[test]
    fn weight_is_reported() {
        assert_eq!(LoadScorer::new(2.5).weight(), 2.5);
    }

    /// The load term must have an absolute scale: a spread of one request must
    /// not score like a spread of a hundred, or one in-flight request spends the
    /// entire load weight and swamps the cache term.
    #[test]
    fn load_score_has_an_absolute_scale() {
        let scorer = LoadScorer::new(0.7); // reference DEFAULT_REFERENCE_LOAD
        let tight = score_all(
            &scorer,
            &[
                worker_with_load("http://a", 7),
                worker_with_load("http://b", 8),
            ],
        );
        let wide = score_all(
            &scorer,
            &[
                worker_with_load("http://a", 0),
                worker_with_load("http://b", 100),
            ],
        );
        assert!(
            (tight[0] - tight[1]).abs() < 0.05,
            "one extra request must cost ~1/{DEFAULT_REFERENCE_LOAD} of the range, got {tight:?}"
        );
        assert_eq!(wide, vec![1.0, 0.0], "0 vs 100 still spans the full range");
    }
}
