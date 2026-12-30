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

//! A differentially private histogram whose instructions and memory accesses
//! depend only on `max_len`, the privacy parameters, the number of
//! `accumulate` calls and the released pairs.
//!
//! The histogram is a flat array of slots, each holding an encoded string
//! (see `Item::encode_into`), a count and an occupied flag. Every
//! `accumulate` reads and writes every slot, and `report` sorts all slots with
//! [`bitonic_sort`]. The number of distinct strings is never used in a branch
//! or as an index.
//!
//! With `max_len` fixed, `n` calls to `accumulate` take O(n^2) time. Sub-quadratic
//! time is possible with a more advanced construction that targets differential
//! obliviousness: see https://eprint.iacr.org/2026/2065.

use crate::item::{decode, encoded_width, Item};
use crate::{os_seeded_rng, HistogramError, HistogramParams};
use dp_noise::{Calibration, DLapSampler};
use oblivious_primitives::{bitonic_sort, declassify_u64, declassify_words, ConstantTimeInt, Mask};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// Number of slots before the first `accumulate`. A power of two, as
/// [`bitonic_sort`] requires.
pub const INITIAL_CAPACITY: usize = 128;

/// Counts strings in a flat array scanned in full by every operation, and
/// releases noisy counts. See the crate documentation for the release rule.
pub struct ObliviousHistogram {
    max_len: usize,
    /// `encoded_width(max_len)`: words per encoded string.
    width: usize,
    calibration: Calibration,
    sampler: DLapSampler,
    rng: ChaCha20Rng,
    /// Number of `accumulate` calls so far.
    accumulated: usize,
    /// Number of slots. It doubles when `accumulated` reaches it.
    capacity: usize,
    /// Slot `i`'s encoded string is `keys[i * width..(i + 1) * width]`.
    keys: Vec<u64>,
    counts: Vec<u64>,
    /// 1 if the slot holds a string, 0 otherwise.
    occupied: Vec<u64>,
}

impl ObliviousHistogram {
    /// Builds an empty histogram for `(epsilon, delta)` replacement DP that
    /// counts the first `max_len` bytes of each item, with noise drawn from a
    /// generator seeded by the operating system.
    pub fn new(
        epsilon: f64,
        delta: f64,
        max_len: usize,
    ) -> Result<ObliviousHistogram, HistogramError> {
        let params = HistogramParams::new(epsilon, delta, max_len)?;
        Ok(ObliviousHistogram::with_rng(&params, os_seeded_rng()))
    }

    /// Builds an empty histogram for `params`, with noise drawn from a
    /// ChaCha20 generator seeded by `seed`.
    pub fn with_params(params: &HistogramParams, seed: [u8; 32]) -> ObliviousHistogram {
        ObliviousHistogram::with_rng(params, ChaCha20Rng::from_seed(seed))
    }

    fn with_rng(params: &HistogramParams, rng: ChaCha20Rng) -> ObliviousHistogram {
        let HistogramParams { max_len, calibration, sampler } = params.clone();
        let width = encoded_width(max_len);
        ObliviousHistogram {
            max_len,
            width,
            calibration,
            sampler,
            rng,
            accumulated: 0,
            capacity: INITIAL_CAPACITY,
            keys: vec![0; INITIAL_CAPACITY * width],
            counts: vec![0; INITIAL_CAPACITY],
            occupied: vec![0; INITIAL_CAPACITY],
        }
    }

    /// Adds one occurrence of the first `min(len, max_len)` bytes of `item`.
    pub fn accumulate(&mut self, item: &Item) {
        self.accumulate_observed(item, |_| {});
    }

    /// [`ObliviousHistogram::accumulate`], calling `observe` with the index of
    /// each slot visited, so tests can check that the visits do not depend on
    /// the items.
    #[inline(always)]
    fn accumulate_observed(&mut self, item: &Item, mut observe: impl FnMut(usize)) {
        if self.accumulated == self.capacity {
            self.grow();
        }
        self.accumulated += 1;
        let mut encoded = vec![0; self.width];
        item.encode_into(self.max_len, &mut encoded);
        // One pass either increments a matching slot or, failing that, fills the first empty one.
        let mut done = Mask::FALSE;
        for slot in 0..self.capacity {
            observe(slot);
            let key = &mut self.keys[slot * self.width..(slot + 1) * self.width];
            let occupied = self.occupied[slot].ct_eq(1);
            let mut equal = Mask::TRUE;
            for (&word, &target) in key.iter().zip(&encoded) {
                equal = equal & word.ct_eq(target);
            }
            let matched = occupied & equal;
            let insert = !occupied & !done;
            for (word, &target) in key.iter_mut().zip(&encoded) {
                *word = u64::ct_select(insert, target, *word);
            }
            self.counts[slot] += (matched | insert).to_bit();
            self.occupied[slot] |= insert.to_bit();
            done = done | matched | insert;
        }
    }

    /// Doubles the number of slots. `Vec::resize` copies every existing slot
    /// whatever it holds.
    fn grow(&mut self) {
        self.capacity *= 2;
        self.keys.resize(self.capacity * self.width, 0);
        self.counts.resize(self.capacity, 0);
        self.occupied.resize(self.capacity, 0);
    }

    /// Adds noise to the count of every distinct string and returns the
    /// `(string, noisy count)` pairs that reach the threshold, sorted by
    /// string.
    pub fn report(mut self) -> Vec<(Vec<u8>, i64)> {
        let (mut records, released) = self.oblivious_release(|_| {});
        // `non_oblivious_post_processing` branches and accesses memory based on
        // the DP output. Marking that output as public here keeps tools that
        // verify obliviousness from reporting those branches and accesses.
        let released = declassify_u64(released) as usize;
        let released_records = &mut records[..released * self.record_width()];
        declassify_words(released_records);
        self.non_oblivious_post_processing(released_records)
    }

    /// Words per record built by [`ObliviousHistogram::oblivious_release`]. Each
    /// record is `[!keep, encoded string, noisy count]`.
    fn record_width(&self) -> usize {
        self.width + 2
    }

    /// Adds noise to the count of every slot and sorts all slots so that the
    /// `(string, noisy count)` pairs to be released come first, ordered by string.
    /// Returns the sorted records and an integer `released`. The prefix of
    /// length `released` is the output of the DP mechanism. Instructions and
    /// memory accesses depend only on `capacity`, `max_len` and the privacy
    /// parameters. Calls `observe` with the index of each slot visited before
    /// the sort, so tests can check that the visits do not depend on the items.
    #[inline(always)]
    fn oblivious_release(&mut self, mut observe: impl FnMut(usize)) -> (Vec<u64>, u64) {
        let width = self.width;
        let record_width = self.record_width();
        let mut records = vec![0; self.capacity * record_width];
        let mut released = 0;
        for slot in 0..self.capacity {
            observe(slot);
            let noisy = self.counts[slot] as i64 + self.sampler.sample(self.rng.next_u64());
            let keep = self.occupied[slot].ct_eq(1) & noisy.ct_ge(self.calibration.threshold);
            released += keep.to_bit();
            let record = &mut records[slot * record_width..(slot + 1) * record_width];
            record[0] = (!keep).to_bit();
            record[1..=width].copy_from_slice(&self.keys[slot * width..(slot + 1) * width]);
            record[width + 1] = noisy as u64;
        }
        // Sorting on the first `width + 1` words puts slots with `keep` set
        // first, and orders each group by string.
        bitonic_sort(&mut records, record_width, width + 1);
        (records, released)
    }

    /// Decodes `released_records`, the records output by the DP mechanism, into
    /// `(string, noisy count)` pairs. Even though branches and memory access
    /// depend on the number of these records and on their strings, those are
    /// already public by virtue of being the output of the DP mechanism.
    fn non_oblivious_post_processing(&self, released_records: &[u64]) -> Vec<(Vec<u8>, i64)> {
        let width = self.width;
        released_records
            .chunks_exact(self.record_width())
            .map(|record| (decode(&record[1..=width], self.max_len), record[width + 1] as i64))
            .collect()
    }
}

#[cfg(test)]
impl ObliviousHistogram {
    /// A histogram whose noise is reproducible from `seed`.
    pub(crate) fn with_seed(
        epsilon: f64,
        delta: f64,
        max_len: usize,
        seed: u64,
    ) -> Result<ObliviousHistogram, HistogramError> {
        let params = HistogramParams::new(epsilon, delta, max_len)?;
        Ok(ObliviousHistogram::with_rng(&params, ChaCha20Rng::seed_from_u64(seed)))
    }

    /// The counts before noise, sorted by string.
    pub(crate) fn exact_counts(&self) -> Vec<(Vec<u8>, u64)> {
        let mut counts: Vec<(Vec<u8>, u64)> = (0..self.capacity)
            .filter(|&slot| self.occupied[slot] == 1)
            .map(|slot| {
                let key = &self.keys[slot * self.width..(slot + 1) * self.width];
                (decode(key, self.max_len), self.counts[slot])
            })
            .collect();
        counts.sort();
        counts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash_histogram::tests::{EXACT_DELTA, EXACT_EPSILON};
    use crate::{HashHistogram, ITEM_CAPACITY};
    use rand::SeedableRng;

    /// `n` strings of length up to `max_len + 2` over the bytes `0`, `a`,
    /// `b`, so that the stream has repeats, prefixes, embedded zero bytes and
    /// strings longer than `max_len`.
    fn random_strings(n: usize, max_len: usize, seed: u64) -> Vec<Vec<u8>> {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let alphabet = [0, b'a', b'b'];
        (0..n)
            .map(|_| {
                let len = (rng.next_u64() % (max_len as u64 + 3)) as usize;
                (0..len).map(|_| alphabet[(rng.next_u64() % 3) as usize]).collect()
            })
            .collect()
    }

    fn accumulate_all(histogram: &mut ObliviousHistogram, strings: &[Vec<u8>]) {
        for string in strings {
            histogram.accumulate(&Item::from_slice(string));
        }
    }

    #[test]
    fn new_checks_parameters() {
        assert!(ObliviousHistogram::new(1.0, 1e-6, ITEM_CAPACITY).is_ok());
        assert_eq!(
            ObliviousHistogram::new(1.0, 1e-6, ITEM_CAPACITY + 1).err(),
            Some(HistogramError::MaxLenTooLarge)
        );
        assert!(matches!(
            ObliviousHistogram::new(-1.0, 1e-6, 8),
            Err(HistogramError::InvalidParams(_))
        ));
    }

    #[test]
    fn with_params_is_reproducible_from_seed() {
        let params = HistogramParams::new(1.0, 1e-6, 8).unwrap();
        let reports: Vec<Vec<(Vec<u8>, i64)>> = (0..2)
            .map(|_| {
                let mut histogram = ObliviousHistogram::with_params(&params, [7; 32]);
                accumulate_all(&mut histogram, &vec![b"a".to_vec(); 200]);
                histogram.report()
            })
            .collect();
        assert!(!reports[0].is_empty());
        assert_eq!(reports[0], reports[1]);
    }

    #[test]
    fn capacity_depends_only_on_number_of_accumulates() {
        for n in [0usize, 1, 127, 128, 129, 256, 257, 600] {
            let expected = n.next_power_of_two().max(INITIAL_CAPACITY);
            for strings in [vec![b"same".to_vec(); n], random_strings(n, 9, n as u64)] {
                let mut histogram = ObliviousHistogram::with_seed(1.0, 1e-6, 9, 0).unwrap();
                accumulate_all(&mut histogram, &strings);
                assert_eq!(histogram.capacity, expected, "n={n}");
            }
        }
    }

    #[test]
    fn exact_counts_match_hash_histogram() {
        // max_len = 9 makes encoded strings span two words.
        for max_len in [0, 9, ITEM_CAPACITY] {
            let strings = random_strings(700, max_len.min(20), max_len as u64);
            let mut oblivious = ObliviousHistogram::with_seed(1.0, 1e-6, max_len, 0).unwrap();
            let mut hash = HashHistogram::with_seed(1.0, 1e-6, max_len, 0).unwrap();
            for string in &strings {
                oblivious.accumulate(&Item::from_slice(string));
                hash.accumulate(&Item::from_slice(string));
            }
            assert_eq!(oblivious.exact_counts(), hash.exact_counts(), "max_len={max_len}");
        }
    }

    #[test]
    fn report_of_empty_histogram_is_empty() {
        assert!(ObliviousHistogram::with_seed(1.0, 1e-6, 8, 0).unwrap().report().is_empty());
    }

    #[test]
    fn report_matches_hash_histogram_when_noise_is_negligible() {
        let max_len = 9;
        let strings = random_strings(700, max_len, 3);
        let mut oblivious =
            ObliviousHistogram::with_seed(EXACT_EPSILON, EXACT_DELTA, max_len, 4).unwrap();
        let mut hash = HashHistogram::with_seed(EXACT_EPSILON, EXACT_DELTA, max_len, 5).unwrap();
        for string in &strings {
            oblivious.accumulate(&Item::from_slice(string));
            hash.accumulate(&Item::from_slice(string));
        }
        let released = oblivious.report();
        assert!(!released.is_empty());
        assert_eq!(released, hash.report());
    }

    #[test]
    fn report_applies_threshold_and_bounds_noise() {
        let (epsilon, delta) = (1.0, 1e-6);
        for seed in 0..20 {
            let mut histogram = ObliviousHistogram::with_seed(epsilon, delta, 8, seed).unwrap();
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
    fn slot_visits_do_not_depend_on_items() {
        // 300 accumulates cross two doublings.
        let n = 300;
        let streams = [vec![b"same".to_vec(); n], random_strings(n, 9, 6)];
        let visits: Vec<(Vec<usize>, Vec<usize>)> = streams
            .iter()
            .map(|strings| {
                let mut histogram = ObliviousHistogram::with_seed(1.0, 1e-6, 9, 0).unwrap();
                let mut accumulate_visits = Vec::new();
                for string in strings {
                    histogram.accumulate_observed(&Item::from_slice(string), |slot| {
                        accumulate_visits.push(slot)
                    });
                }
                let mut release_visits = Vec::new();
                histogram.oblivious_release(|slot| release_visits.push(slot));
                (accumulate_visits, release_visits)
            })
            .collect();
        assert_eq!(visits[0], visits[1]);
    }
}
