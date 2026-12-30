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

//! An example differentially private histogram implementation that uses
//! a `HashMap` to store counts. Its memory accesses depend on the data.
//!
//! With `max_len` fixed, `n` calls to `accumulate` take O(n) expected time.

use crate::item::{decode, encoded_width, Item};
use crate::{os_seeded_rng, HistogramError, HistogramParams};
use dp_noise::{Calibration, DLapSampler};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use std::collections::HashMap;

/// Counts strings in a `HashMap` keyed by the output of
/// `Item::encode_into` and releases noisy counts. See the crate documentation
/// for the release rule.
pub struct HashHistogram {
    max_len: usize,
    calibration: Calibration,
    sampler: DLapSampler,
    rng: ChaCha20Rng,
    counts: HashMap<Vec<u64>, u64>,
}

impl HashHistogram {
    /// Builds an empty histogram for `(epsilon, delta)` replacement DP that
    /// counts the first `max_len` bytes of each item, with noise drawn from a
    /// generator seeded by the operating system.
    pub fn new(epsilon: f64, delta: f64, max_len: usize) -> Result<HashHistogram, HistogramError> {
        let params = HistogramParams::new(epsilon, delta, max_len)?;
        Ok(HashHistogram::with_rng(&params, os_seeded_rng()))
    }

    /// Builds an empty histogram for `params`, with noise drawn from a
    /// ChaCha20 generator seeded by `seed`.
    pub fn with_params(params: &HistogramParams, seed: [u8; 32]) -> HashHistogram {
        HashHistogram::with_rng(params, ChaCha20Rng::from_seed(seed))
    }

    fn with_rng(params: &HistogramParams, rng: ChaCha20Rng) -> HashHistogram {
        let HistogramParams { max_len, calibration, sampler } = params.clone();
        HashHistogram { max_len, calibration, sampler, rng, counts: HashMap::new() }
    }

    /// Adds one occurrence of the first `min(len, max_len)` bytes of `item`.
    pub fn accumulate(&mut self, item: &Item) {
        let mut encoded = vec![0; encoded_width(self.max_len)];
        item.encode_into(self.max_len, &mut encoded);
        *self.counts.entry(encoded).or_insert(0) += 1;
    }

    /// Adds noise to the count of every distinct string and returns the
    /// `(string, noisy count)` pairs that reach the threshold, sorted by
    /// string.
    pub fn report(self) -> Vec<(Vec<u8>, i64)> {
        let HashHistogram { max_len, calibration, sampler, mut rng, counts } = self;
        let mut released: Vec<(Vec<u8>, i64)> = counts
            .into_iter()
            .filter_map(|(encoded, count)| {
                let noisy = count as i64 + sampler.sample(rng.next_u64());
                (noisy >= calibration.threshold).then(|| (decode(&encoded, max_len), noisy))
            })
            .collect();
        released.sort();
        released
    }
}

#[cfg(test)]
impl HashHistogram {
    /// A histogram whose noise is reproducible from `seed`.
    pub(crate) fn with_seed(
        epsilon: f64,
        delta: f64,
        max_len: usize,
        seed: u64,
    ) -> Result<HashHistogram, HistogramError> {
        let params = HistogramParams::new(epsilon, delta, max_len)?;
        Ok(HashHistogram::with_rng(&params, ChaCha20Rng::seed_from_u64(seed)))
    }

    /// The counts before noise, sorted by string.
    pub(crate) fn exact_counts(&self) -> Vec<(Vec<u8>, u64)> {
        let mut counts: Vec<(Vec<u8>, u64)> = self
            .counts
            .iter()
            .map(|(encoded, &count)| (decode(encoded, self.max_len), count))
            .collect();
        counts.sort();
        counts
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::ITEM_CAPACITY;

    /// With epsilon = 50 and delta = 0.5, `tail` is 1, the threshold is 2,
    /// and noise is nonzero with probability about `2 exp(-25)`, so noisy
    /// counts equal true counts for fixed seeds.
    pub(crate) const EXACT_EPSILON: f64 = 50.0;
    pub(crate) const EXACT_DELTA: f64 = 0.5;

    fn accumulate_all(histogram: &mut HashHistogram, strings: &[&[u8]]) {
        for string in strings {
            histogram.accumulate(&Item::from_slice(string));
        }
    }

    #[test]
    fn new_checks_parameters() {
        assert!(HashHistogram::new(1.0, 1e-6, ITEM_CAPACITY).is_ok());
        assert_eq!(
            HashHistogram::new(1.0, 1e-6, ITEM_CAPACITY + 1).err(),
            Some(HistogramError::MaxLenTooLarge)
        );
        assert!(matches!(HashHistogram::new(-1.0, 1e-6, 8), Err(HistogramError::InvalidParams(_))));
    }

    #[test]
    fn with_params_is_reproducible_from_seed() {
        let params = HistogramParams::new(1.0, 1e-6, 8).unwrap();
        let reports: Vec<Vec<(Vec<u8>, i64)>> = (0..2)
            .map(|_| {
                let mut histogram = HashHistogram::with_params(&params, [7; 32]);
                accumulate_all(&mut histogram, &[&b"a"[..]; 200]);
                histogram.report()
            })
            .collect();
        assert!(!reports[0].is_empty());
        assert_eq!(reports[0], reports[1]);
    }

    #[test]
    fn accumulate_counts_truncated_strings() {
        let mut histogram = HashHistogram::with_seed(1.0, 1e-6, 4, 0).unwrap();
        accumulate_all(&mut histogram, &[b"", b"", b"ab", b"ab\0", b"abcd", b"abcdef", b"abcdxy"]);
        // Bytes past `len` are ignored.
        let mut bytes = [b'z'; ITEM_CAPACITY];
        bytes[..2].copy_from_slice(b"ab");
        histogram.accumulate(&Item::new(bytes, 2));
        assert_eq!(
            histogram.exact_counts(),
            vec![
                (b"".to_vec(), 2),
                (b"ab".to_vec(), 2),
                (b"ab\0".to_vec(), 1),
                (b"abcd".to_vec(), 3),
            ]
        );
    }

    #[test]
    fn report_of_empty_histogram_is_empty() {
        assert!(HashHistogram::with_seed(1.0, 1e-6, 8, 0).unwrap().report().is_empty());
    }

    #[test]
    fn report_releases_exact_counts_when_noise_is_negligible() {
        let mut histogram = HashHistogram::with_seed(EXACT_EPSILON, EXACT_DELTA, 8, 1).unwrap();
        accumulate_all(&mut histogram, &[b"b", b"a", b"b", b"c", b"a", b"b", b"ab", b"ab"]);
        // "c" has count 1, below the threshold of 2.
        assert_eq!(
            histogram.report(),
            vec![(b"a".to_vec(), 2), (b"ab".to_vec(), 2), (b"b".to_vec(), 3)]
        );
    }

    #[test]
    fn report_applies_threshold_and_bounds_noise() {
        let (epsilon, delta) = (1.0, 1e-6);
        for seed in 0..20 {
            let mut histogram = HashHistogram::with_seed(epsilon, delta, 8, seed).unwrap();
            let tail = histogram.calibration.tail as i64;
            let threshold = histogram.calibration.threshold;
            // Count threshold + tail is released for every noise value.
            let frequent = (threshold + tail) as usize;
            for _ in 0..frequent {
                histogram.accumulate(&Item::from_slice(b"frequent"));
            }
            // A count of 1 is released with probability at most delta / 2.
            for i in 0..100u8 {
                histogram.accumulate(&Item::from_slice(&[b'r', i]));
            }
            let released = histogram.report();
            assert_eq!(released.len(), 1, "seed={seed}");
            let (string, noisy) = &released[0];
            assert_eq!(string, b"frequent");
            assert!((noisy - frequent as i64).abs() <= tail, "seed={seed}, noisy={noisy}");
        }
    }

    #[test]
    fn report_is_sorted_by_string() {
        let strings: Vec<Vec<u8>> = (0..50u8).rev().map(|i| vec![i % 7, i]).collect();
        let mut histogram = HashHistogram::with_seed(EXACT_EPSILON, EXACT_DELTA, 8, 2).unwrap();
        for string in &strings {
            for _ in 0..3 {
                histogram.accumulate(&Item::from_slice(string));
            }
        }
        let released: Vec<Vec<u8>> =
            histogram.report().into_iter().map(|(string, _)| string).collect();
        let mut expected = strings;
        expected.sort();
        assert_eq!(released, expected);
    }
}
