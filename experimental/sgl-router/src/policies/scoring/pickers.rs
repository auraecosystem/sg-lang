// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! [`Selector`] implementations: [`ArgmaxSelector`] (argmax) and
//! [`SoftmaxSelector`] (temperature-controlled weighted-random). Both are
//! total: a non-empty input always yields `Some`.

use super::Selector;
use crate::workers::Worker;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::cmp::Ordering;
use std::sync::atomic::{AtomicUsize, Ordering as MemOrdering};
use std::sync::Arc;

/// Relative tolerance below which two aggregated scores count as **tied**.
/// Exact `==` is the wrong test: two workers at the same prefix depth under the
/// same load can differ in the last ulp purely from summation order.
pub const SCORE_TIE_EPS: f32 = 1e-6;

/// Whether `s` is close enough to `best` to carry no routing information.
/// NaN is never tied, so a NaN score can never win a selection.
fn ties_with_best(s: f32, best: f32) -> bool {
    if s.is_nan() || best.is_nan() {
        return false;
    }
    if s >= best {
        return true;
    }
    let scale = s.abs().max(best.abs()).max(1.0);
    (best - s) <= SCORE_TIE_EPS * scale
}

/// Order among workers already known to be tied on score. Worker URLs are
/// unique, so this is a strict total order: the minimum does not depend on
/// slice ordering.
fn tie_order(a: &(Arc<Worker>, f32), b: &(Arc<Worker>, f32)) -> Ordering {
    a.0.active_load()
        .cmp(&b.0.active_load())
        .then_with(|| a.0.url.cmp(&b.0.url))
}

/// Argmax selector: returns the worker with the highest aggregated score.
///
/// Resolution order, most significant first:
///
/// 1. **Score.** Anything more than [`SCORE_TIE_EPS`] below the best is out.
/// 2. **In-flight load.** Among score-tied workers, only the least loaded
///    survive. A genuine score advantage is never overridden by load.
/// 3. **Rotation.** Workers that tie on *both* of the above are
///    indistinguishable to every scorer, so successive requests go to each of
///    them in turn (in URL order) instead of being ranked.
///
/// Step 3 is why a rank-ordered last-resort key ("lowest URL wins") is not
/// enough: it would send *every* indistinguishable decision to the same worker,
/// and on a prefix nobody holds over a uniformly loaded fleet both scorers are
/// flat, so that is every cold request.
///
/// Two router replicas agree on steps 1 and 2 — the cases where one worker
/// really is the right answer. They may disagree on step 3, which only fires
/// when the candidates are interchangeable and there is nothing to agree about.
#[derive(Debug, Default)]
pub struct ArgmaxSelector {
    /// Cursor over the indistinguishable set. Starts at 0, so a fresh
    /// selector's first decision is still the lowest-URL worker.
    rotation: AtomicUsize,
}

impl Clone for ArgmaxSelector {
    /// A clone starts its own rotation at 0 rather than sharing the original's
    /// cursor: two selectors are two independent decision streams.
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl ArgmaxSelector {
    pub fn new() -> Self {
        Self {
            rotation: AtomicUsize::new(0),
        }
    }
}

impl Selector for ArgmaxSelector {
    fn select_one(&self, scored: &[(Arc<Worker>, f32)]) -> Option<Arc<Worker>> {
        if scored.is_empty() {
            return None;
        }
        // Pass 1: best non-NaN score.
        let best = scored
            .iter()
            .map(|(_, s)| *s)
            .filter(|s| !s.is_nan())
            .fold(f32::NEG_INFINITY, f32::max);
        // Pass 2: everything tied with `best`. Comparing against the single
        // `best` pivot rather than pairwise is what keeps this order-independent
        // — an epsilon "equality" is not transitive, so a pairwise comparator
        // could rank a > b > c > a and favour whichever order the slice had.
        let mut tied: Vec<&(Arc<Worker>, f32)> = scored
            .iter()
            .filter(|(_, s)| ties_with_best(*s, best))
            .collect();
        if tied.is_empty() {
            // Degenerate: every score was NaN, so nothing tied with `best`.
            // Stay total — fall through on load/URL alone.
            tied = scored.iter().collect();
        }

        // Pass 3: the least loaded of the score-tied set.
        let min_load =
            tied.iter().map(|(w, _)| w.active_load()).min().expect(
                "tied is non-empty: scored is non-empty and the NaN branch takes everything",
            );
        tied.retain(|(w, _)| w.active_load() == min_load);
        if tied.len() == 1 {
            return Some(tied[0].0.clone());
        }

        // Pass 4: the survivors are indistinguishable. Sorting into a canonical
        // order first (URLs are unique) is what makes the *sequence* of
        // decisions independent of the order workers arrive in.
        tied.sort_unstable_by(|a, b| tie_order(a, b));
        let idx = self.rotation.fetch_add(1, MemOrdering::Relaxed) % tied.len();
        Some(tied[idx].0.clone())
    }
}

/// Temperature-controlled softmax weighted-random selector: worker `i` is picked
/// with probability `exp(s_i / τ) / Σ_j exp(s_j / τ)`. As `τ → 0` this collapses
/// to argmax; larger `τ` flattens it toward uniform, spreading load.
#[derive(Debug, Clone)]
pub struct SoftmaxSelector {
    temperature: f32,
    /// Owned rather than constructed per call so the degenerate-config fallback
    /// inherits a *persistent* rotation: a fresh `ArgmaxSelector` per call would
    /// restart the cursor at 0 and reintroduce the herd on `temperature <= 0`.
    fallback: ArgmaxSelector,
}

impl SoftmaxSelector {
    /// `temperature` must be > 0. A non-positive temperature degenerates to
    /// argmax (equivalent to [`ArgmaxSelector`]) to keep the selector total.
    pub fn new(temperature: f32) -> Self {
        Self {
            temperature,
            fallback: ArgmaxSelector::new(),
        }
    }

    /// Deterministic core used by tests: sample with a caller-supplied RNG.
    /// [`Selector::select_one`] wraps this with a freshly-seeded thread RNG.
    pub fn select_with_rng<R: Rng>(
        &self,
        scored: &[(Arc<Worker>, f32)],
        rng: &mut R,
    ) -> Option<Arc<Worker>> {
        if scored.is_empty() {
            return None;
        }
        // Non-positive temperature → argmax fallback (keeps the selector total).
        if self.temperature <= 0.0 || !self.temperature.is_finite() {
            return self.fallback.select_one(scored);
        }
        // Numerical stability: subtract max score before exponentiating.
        let max = scored
            .iter()
            .map(|(_, s)| *s)
            .fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scored
            .iter()
            .map(|(_, s)| ((s - max) / self.temperature).exp())
            .collect();
        let total: f32 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            // Degenerate (all -inf / NaN) → argmax fallback.
            return self.fallback.select_one(scored);
        }
        let mut threshold = rng.gen::<f32>() * total;
        for (i, w) in weights.iter().enumerate() {
            threshold -= w;
            if threshold <= 0.0 {
                return Some(scored[i].0.clone());
            }
        }
        // Floating-point residue: fall through to the last candidate.
        Some(scored[scored.len() - 1].0.clone())
    }
}

impl Selector for SoftmaxSelector {
    fn select_one(&self, scored: &[(Arc<Worker>, f32)]) -> Option<Arc<Worker>> {
        let mut rng = StdRng::from_entropy();
        self.select_with_rng(scored, &mut rng)
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::worker_with_load;
    use super::*;

    fn scored(pairs: &[(&str, f32)]) -> Vec<(Arc<Worker>, f32)> {
        pairs
            .iter()
            .map(|(url, s)| (worker_with_load(url, 0), *s))
            .collect()
    }

    /// `(url, score, in-flight load)`, for the tests where load is under test.
    fn scored_loaded(triples: &[(&str, f32, usize)]) -> Vec<(Arc<Worker>, f32)> {
        triples
            .iter()
            .map(|(url, s, load)| (worker_with_load(url, *load), *s))
            .collect()
    }

    fn pick_n(sel: &ArgmaxSelector, scored: &[(Arc<Worker>, f32)], n: usize) -> Vec<String> {
        (0..n)
            .map(|_| sel.select_one(scored).unwrap().url.clone())
            .collect()
    }

    /// Workers that tie on score *and* on load are indistinguishable to every
    /// scorer, and a rank-ordered last-resort key ("lowest URL") would send every
    /// such request to the same worker forever. A fresh selector's first pick is
    /// still the lowest URL, so single-shot behaviour stays reproducible; it is
    /// the repeat that must not.
    #[test]
    fn argmax_indistinguishable_set_rotates_rather_than_ranking() {
        let s = scored_loaded(&[
            ("http://d", 0.7, 0),
            ("http://b", 0.7, 0),
            ("http://a", 0.7, 0),
            ("http://c", 0.7, 0),
        ]);
        let picks = pick_n(&ArgmaxSelector::new(), &s, 8);
        assert_eq!(
            picks,
            [["http://a", "http://b", "http://c", "http://d"]; 2].concat(),
            "an indistinguishable set must be handed out in turn, not ranked"
        );
        assert_eq!(
            picks[0], "http://a",
            "the first pick is still the lowest URL"
        );
    }

    /// Guard: rotation is the *last* key, not a replacement for load. A worker
    /// that is genuinely busier must never enter the rotation.
    #[test]
    fn argmax_rotation_never_escapes_the_least_loaded_set() {
        let s = scored_loaded(&[
            ("http://a", 0.7, 0),
            ("http://b", 0.7, 5), // busy — must never be picked
            ("http://c", 0.7, 0),
        ]);
        let sel = ArgmaxSelector::new();
        let picks = pick_n(&sel, &s, 6);
        assert_eq!(
            picks,
            [["http://a", "http://c"]; 3].concat(),
            "the busy worker must stay out of the rotation"
        );
    }

    /// Determinism across router replicas: neither the winner of a near-tie nor
    /// the *sequence* of rotation picks may depend on the order workers arrive in
    /// the candidate slice.
    #[test]
    fn argmax_is_order_independent() {
        // A score tie the load key narrows to {b, c}, so `a` never appears and
        // the two survivors rotate. Then a fully indistinguishable set, where the
        // whole rotation sequence must agree.
        for (entries, expected) in [
            (
                [
                    ("http://a", 0.5, 4),
                    ("http://b", 0.5, 1),
                    ("http://c", 0.5, 1),
                ],
                [["http://b", "http://c"]; 3].concat(),
            ),
            (
                [
                    ("http://a", 0.5, 0),
                    ("http://b", 0.5, 0),
                    ("http://c", 0.5, 0),
                ],
                [["http://a", "http://b", "http://c"]; 2].concat(),
            ),
        ] {
            for rot in 0..entries.len() {
                let mut rotated = entries.to_vec();
                rotated.rotate_left(rot);
                assert_eq!(
                    pick_n(&ArgmaxSelector::new(), &scored_loaded(&rotated), 6),
                    expected,
                    "rotation {rot} must produce the same sequence"
                );
            }
        }
    }

    /// The score key and the epsilon that defines it. An exact tie, and a gap
    /// below the epsilon, both carry no routing information and fall through to
    /// load — not to the lowest URL. A gap above it is a real difference that the
    /// load key must not override, or this silently becomes load-based routing.
    /// `http://a` is the lowest URL *and* the busiest, so neither a URL rank nor a
    /// load preference alone could produce all three answers.
    #[test]
    fn argmax_resolves_ties_by_load_and_real_gaps_by_score() {
        for (b_score, expected, why) in [
            (1.0, "http://b", "an exact tie falls through to load"),
            (
                1.0 - 1e-8,
                "http://b",
                "a gap below SCORE_TIE_EPS is still a tie",
            ),
            (
                1.0 - 1e-3,
                "http://a",
                "a gap above SCORE_TIE_EPS is a real lead",
            ),
        ] {
            let s = scored_loaded(&[("http://a", 1.0, 9), ("http://b", b_score, 0)]);
            assert_eq!(
                ArgmaxSelector::new().select_one(&s).unwrap().url,
                expected,
                "b at {b_score}: {why}"
            );
        }
    }

    /// A real score lead must hold across repeats, so the rotation never gets a
    /// say on a worker the scorers actually separated.
    #[test]
    fn argmax_real_score_advantage_beats_load() {
        let s = scored_loaded(&[("http://a", 0.9, 100), ("http://b", 0.5, 0)]);
        assert_eq!(
            pick_n(&ArgmaxSelector::new(), &s, 10),
            vec!["http://a"; 10],
            "a real score advantage must win every time, however loaded"
        );
    }

    /// Totality guard: a NaN score must never win, and an all-NaN input must
    /// still return a worker (deterministically) rather than `None`.
    #[test]
    fn argmax_nan_never_wins_and_all_nan_stays_total() {
        let s = scored_loaded(&[("http://a", f32::NAN, 0), ("http://b", 0.1, 5)]);
        assert_eq!(
            ArgmaxSelector::new().select_one(&s).unwrap().url,
            "http://b",
            "NaN must not win over a real score"
        );
        let all_nan = scored_loaded(&[("http://a", f32::NAN, 9), ("http://b", f32::NAN, 0)]);
        assert_eq!(
            ArgmaxSelector::new().select_one(&all_nan).unwrap().url,
            "http://b",
            "all-NaN degenerates to the load/URL order, still total"
        );
    }

    /// The one input that yields `None`, for both selectors.
    #[test]
    fn empty_input_is_none() {
        assert!(ArgmaxSelector::new().select_one(&[]).is_none());
        let mut rng = StdRng::seed_from_u64(1);
        assert!(SoftmaxSelector::new(1.0)
            .select_with_rng(&[], &mut rng)
            .is_none());
    }

    /// The temperature is the knob it claims to be: a low one collapses toward
    /// argmax, a high one flattens toward uniform.
    #[test]
    fn softmax_temperature_trades_argmax_for_spread() {
        let s = scored(&[("http://a", 0.0), ("http://b", 1.0)]);
        let hits = |temperature: f32| {
            let picker = SoftmaxSelector::new(temperature);
            let mut rng = StdRng::seed_from_u64(7);
            let mut b = 0;
            for _ in 0..1000 {
                if picker.select_with_rng(&s, &mut rng).unwrap().url == "http://b" {
                    b += 1;
                }
            }
            b
        };
        let low = hits(0.05);
        assert!(low > 950, "low-T should pick best ~always, got {low}/1000");
        let high = hits(100.0);
        assert!(
            (300..=700).contains(&high),
            "high-T should spread, got {high}/1000 on the best worker"
        );
    }

    #[test]
    fn softmax_nonpositive_temperature_is_argmax() {
        let s = scored(&[("http://a", 0.2), ("http://b", 0.9)]);
        let mut rng = StdRng::seed_from_u64(1);
        let picker = SoftmaxSelector::new(0.0);
        assert_eq!(
            picker.select_with_rng(&s, &mut rng).unwrap().url,
            "http://b"
        );
    }
}
