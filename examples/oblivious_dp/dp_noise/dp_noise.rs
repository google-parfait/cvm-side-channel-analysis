// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Truncated discrete Laplace noise and a release threshold for noisy counts.
//!
//! The setting is a histogram where each user contributes one item, under
//! **replacement** differential privacy: neighboring datasets differ in the
//! item of one user, so up to two counts change by 1 each.
//!
//! [`calibrate`] turns `(epsilon, delta)` into the noise rate, the truncation
//! bound `tail` and the release threshold:
//!
//! * `rate = exp(-epsilon / 2)`, because the L1 sensitivity is 2;
//! * `tail = ceil(ln(2 / delta) / (epsilon / 2))`, which makes the probability that a count of 1 is
//!   released at most `delta / 2` for each of the two counts that can change;
//! * `threshold = tail + 1`: a count is released iff `count + noise >= threshold`.
//!
//! [`DLapSampler`] draws noise from the discrete Laplace distribution with
//! that rate, truncated to `[-tail, tail]` (Definition 8 of Balle et al.,
//! "Hash-Prune-Invert", IACR ePrint 2024/2024), by inversion sampling
//! (Section 5.3 of the same paper). Building the sampler uses floating point,
//! but its inputs are public. Each sample takes one secret 64-bit random word,
//! and its instructions and memory accesses do not depend on that word.

use oblivious_primitives::ConstantTimeInt;
use std::fmt;

/// Largest supported `tail`. The sampler's table has `tail + 1` entries and
/// every sample reads all of them.
pub const MAX_TAIL: u64 = 1 << 16;

/// Privacy parameters for replacement differential privacy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DpParams {
    pub epsilon: f64,
    pub delta: f64,
}

/// Noise and release parameters derived from [`DpParams`] by [`calibrate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Calibration {
    /// Rate of the discrete Laplace distribution: `P(noise = k)` is
    /// proportional to `rate^|k|`.
    pub rate: f64,
    /// Truncation bound; see the module documentation.
    pub tail: u64,
    /// Release threshold; see the module documentation.
    pub threshold: i64,
}

/// Why [`DpParams`] or sampler parameters were rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpParamsError {
    /// `epsilon` must be finite and positive.
    InvalidEpsilon,
    /// `delta` must lie strictly between 0 and 1.
    InvalidDelta,
    /// The rate must lie strictly between 0 and 1.
    InvalidRate,
    /// The required `tail` exceeds [`MAX_TAIL`].
    TailTooLarge,
}

impl fmt::Display for DpParamsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            DpParamsError::InvalidEpsilon => "epsilon must be finite and positive",
            DpParamsError::InvalidDelta => "delta must lie strictly between 0 and 1",
            DpParamsError::InvalidRate => "rate must lie strictly between 0 and 1",
            DpParamsError::TailTooLarge => "tail exceeds MAX_TAIL",
        };
        f.write_str(message)
    }
}

impl std::error::Error for DpParamsError {}

/// Derives the noise rate, truncation bound and release threshold for
/// replacement differential privacy. See the module documentation.
pub fn calibrate(params: &DpParams) -> Result<Calibration, DpParamsError> {
    let DpParams { epsilon, delta } = *params;
    if !(epsilon.is_finite() && epsilon > 0.0) {
        return Err(DpParamsError::InvalidEpsilon);
    }
    if !(delta > 0.0 && delta < 1.0) {
        return Err(DpParamsError::InvalidDelta);
    }
    let half_epsilon = epsilon / 2.0;
    let tail = ((2.0 / delta).ln() / half_epsilon).ceil();
    if tail > MAX_TAIL as f64 {
        return Err(DpParamsError::TailTooLarge);
    }
    let tail = tail as u64;
    Ok(Calibration { rate: (-half_epsilon).exp(), tail, threshold: tail as i64 + 1 })
}

/// Number of fractional bits in the sampler's fixed-point table.
const PRECISION_BITS: u32 = 63;
/// `2^PRECISION_BITS`, the fixed-point value of probability 1.
const ONE: u64 = 1 << PRECISION_BITS;

/// Samples truncated discrete Laplace noise in constant time.
#[derive(Clone, Debug)]
pub struct DLapSampler {
    rate: f64,
    tail: u64,
    /// `cdf[k]` is `P(|noise| <= k)` as a `PRECISION_BITS`-bit fixed-point
    /// value; `cdf[tail] == ONE`.
    cdf: Vec<u64>,
}

impl DLapSampler {
    /// Builds the sampler from `rate` and `tail` (see [`Calibration`]).
    pub fn new(rate: f64, tail: u64) -> Result<DLapSampler, DpParamsError> {
        if !(rate > 0.0 && rate < 1.0) {
            return Err(DpParamsError::InvalidRate);
        }
        if tail > MAX_TAIL {
            return Err(DpParamsError::TailTooLarge);
        }
        // `weights[k]` is the unnormalized probability of `|noise| = k`.
        let weights: Vec<f64> =
            (0..=tail).map(|k| if k == 0 { 1.0 } else { 2.0 * rate.powi(k as i32) }).collect();
        let total: f64 = weights.iter().sum();
        let mut cdf = Vec::with_capacity(weights.len());
        let mut cumulative = 0.0;
        let mut previous = 0u64;
        for weight in &weights {
            cumulative += weight;
            let entry = ((cumulative / total) * ONE as f64).round().min(ONE as f64) as u64;
            // Clamp `previous` so rounding cannot make `cdf` decrease.
            previous = previous.max(entry);
            cdf.push(previous);
        }
        cdf[tail as usize] = ONE;
        Ok(DLapSampler { rate, tail, cdf })
    }

    /// Builds the sampler for a [`Calibration`].
    pub fn from_calibration(calibration: &Calibration) -> Result<DLapSampler, DpParamsError> {
        DLapSampler::new(calibration.rate, calibration.tail)
    }

    /// Rate of the distribution.
    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// Truncation bound of the distribution.
    pub fn tail(&self) -> u64 {
        self.tail
    }

    /// Exact probability of `noise = k` under the truncated distribution.
    pub fn probability(&self, k: i64) -> f64 {
        if k.unsigned_abs() > self.tail {
            return 0.0;
        }
        let normalizer = 1.0 + 2.0 * (1..=self.tail).map(|j| self.rate.powi(j as i32)).sum::<f64>();
        self.rate.powi(k.unsigned_abs() as i32) / normalizer
    }

    /// Returns one noise value, using `word` as the source of randomness.
    /// `word` must be uniformly random and secret. The low bit chooses the
    /// sign and the other 63 bits the magnitude.
    #[inline]
    pub fn sample(&self, word: u64) -> i64 {
        self.sample_observed(word, |_| {})
    }

    /// [`DLapSampler::sample`], calling `observe` with the index of each `cdf`
    /// entry read.
    #[inline(always)]
    fn sample_observed(&self, word: u64, mut observe: impl FnMut(usize)) -> i64 {
        let uniform = word >> 1;
        // `magnitude` counts `self.cdf` entries `<= uniform`, since `self.cdf`
        // is nondecreasing.
        let mut magnitude = 0i64;
        for (index, &entry) in self.cdf.iter().enumerate() {
            observe(index);
            magnitude += uniform.ct_ge(entry).to_bit() as i64;
        }
        let negative = (word & 1).ct_eq(1);
        i64::ct_select(negative, -magnitude, magnitude)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SplitMix64, a small deterministic generator for test inputs.
    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    fn sampler_for(epsilon: f64, delta: f64) -> DLapSampler {
        let calibration = calibrate(&DpParams { epsilon, delta }).unwrap();
        DLapSampler::from_calibration(&calibration).unwrap()
    }

    #[test]
    fn calibrate_matches_hand_computed_values() {
        for (epsilon, delta, tail) in [
            (1.0, 1e-9, 43), // 42.83
            (2.0, 1e-6, 15), // 14.51
            (0.5, 1e-9, 86), // 85.67
            (1.0, 0.5, 3),   // 2.77
        ] {
            let calibration = calibrate(&DpParams { epsilon, delta }).unwrap();
            assert_eq!(calibration.tail, tail, "epsilon={epsilon}, delta={delta}");
            assert_eq!(calibration.threshold, tail as i64 + 1);
            assert_eq!(calibration.rate, (-epsilon / 2.0).exp());
        }
    }

    #[test]
    fn calibrate_rejects_invalid_parameters() {
        let check = |epsilon, delta| calibrate(&DpParams { epsilon, delta });
        assert_eq!(check(0.0, 1e-9), Err(DpParamsError::InvalidEpsilon));
        assert_eq!(check(-1.0, 1e-9), Err(DpParamsError::InvalidEpsilon));
        assert_eq!(check(f64::INFINITY, 1e-9), Err(DpParamsError::InvalidEpsilon));
        assert_eq!(check(f64::NAN, 1e-9), Err(DpParamsError::InvalidEpsilon));
        assert_eq!(check(1.0, 0.0), Err(DpParamsError::InvalidDelta));
        assert_eq!(check(1.0, 1.0), Err(DpParamsError::InvalidDelta));
        assert_eq!(check(1.0, f64::NAN), Err(DpParamsError::InvalidDelta));
        assert_eq!(check(1e-6, 1e-9), Err(DpParamsError::TailTooLarge));
    }

    #[test]
    fn new_rejects_invalid_parameters() {
        assert_eq!(DLapSampler::new(0.0, 5).unwrap_err(), DpParamsError::InvalidRate);
        assert_eq!(DLapSampler::new(1.0, 5).unwrap_err(), DpParamsError::InvalidRate);
        assert_eq!(DLapSampler::new(0.5, MAX_TAIL + 1).unwrap_err(), DpParamsError::TailTooLarge);
    }

    #[test]
    fn table_is_nondecreasing_and_ends_at_one() {
        let sampler = sampler_for(1.0, 1e-9);
        assert_eq!(sampler.cdf.len() as u64, sampler.tail + 1);
        assert!(sampler.cdf.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(*sampler.cdf.last().unwrap(), ONE);
    }

    #[test]
    fn magnitude_changes_exactly_at_table_entries() {
        let sampler = sampler_for(1.0, 1e-9);
        for k in 0..sampler.tail as usize {
            let entry = sampler.cdf[k];
            // Leave the sign bit 0 (see `DLapSampler::sample`).
            if entry > 0 && sampler.cdf[..k].iter().all(|&e| e < entry) {
                assert_eq!(sampler.sample((entry - 1) << 1), k as i64, "just below cdf[{k}]");
            }
            if entry < ONE {
                assert!(sampler.sample(entry << 1) > k as i64, "at cdf[{k}]");
            }
        }
        assert_eq!(sampler.sample(0), 0);
        assert_eq!(sampler.sample(u64::MAX - 1), sampler.tail as i64);
    }

    #[test]
    fn samples_are_bounded_and_symmetric() {
        let sampler = sampler_for(1.0, 1e-9);
        let tail = sampler.tail as i64;
        let mut rng = SplitMix64(7);
        for _ in 0..100_000 {
            let word = rng.next_u64();
            let positive = sampler.sample(word & !1);
            let negative = sampler.sample(word | 1);
            assert!((0..=tail).contains(&positive));
            assert_eq!(negative, -positive);
        }
    }

    #[test]
    fn samples_follow_the_distribution() {
        let sampler = sampler_for(1.0, 1e-9);
        let tail = sampler.tail as i64;
        let trials = 1_000_000u32;
        let mut counts = vec![0u32; (2 * tail + 1) as usize];
        let mut rng = SplitMix64(42);
        for _ in 0..trials {
            counts[(sampler.sample(rng.next_u64()) + tail) as usize] += 1;
        }
        // Pearson chi-square over values whose expected count is at least 5,
        // with the remaining values pooled into one bin.
        let mut chi_square = 0.0;
        let mut bins = 0;
        let (mut pooled_observed, mut pooled_expected) = (0.0, 0.0);
        for k in -tail..=tail {
            let observed = f64::from(counts[(k + tail) as usize]);
            let expected = f64::from(trials) * sampler.probability(k);
            if expected >= 5.0 {
                chi_square += (observed - expected).powi(2) / expected;
                bins += 1;
            } else {
                pooled_observed += observed;
                pooled_expected += expected;
            }
        }
        if pooled_expected > 0.0 {
            chi_square += (pooled_observed - pooled_expected).powi(2) / pooled_expected;
            bins += 1;
        }
        let degrees = f64::from(bins - 1);
        // Chi-square has mean `degrees` and standard deviation
        // `sqrt(2 * degrees)`. The seed is fixed, so this check is
        // deterministic.
        assert!(
            chi_square < degrees + 6.0 * (2.0 * degrees).sqrt(),
            "chi_square={chi_square}, degrees={degrees}"
        );
    }

    #[test]
    fn probabilities_sum_to_one() {
        let sampler = sampler_for(1.0, 1e-9);
        let tail = sampler.tail as i64;
        let total: f64 = (-tail..=tail).map(|k| sampler.probability(k)).sum();
        assert!((total - 1.0).abs() < 1e-12);
        assert_eq!(sampler.probability(tail + 1), 0.0);
    }

    #[test]
    fn every_sample_reads_the_whole_table() {
        let sampler = sampler_for(1.0, 1e-9);
        let expected: Vec<usize> = (0..sampler.cdf.len()).collect();
        let mut rng = SplitMix64(3);
        for word in [0, 1, u64::MAX, u64::MAX - 1, rng.next_u64(), rng.next_u64()] {
            let mut reads = Vec::new();
            sampler.sample_observed(word, |index| reads.push(index));
            assert_eq!(reads, expected, "word={word:#x}");
        }
    }
}
