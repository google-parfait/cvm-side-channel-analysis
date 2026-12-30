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

//! Constant-time conditional swap and a bitonic sorting network.
//!
//! [`bitonic_sort`] performs a sequence of compare-and-swap steps that depends
//! only on the number and width of the records, so its instructions and memory
//! accesses do not depend on their contents. It costs `O(n log^2 n)`
//! compare-and-swaps for `n` records (Batcher, "Sorting networks and their
//! applications", AFIPS 1968).

use crate::ct::{ConstantTimeInt, Mask};

/// Swaps `*a` and `*b` if `mask` holds, and leaves them unchanged otherwise.
/// Both values are read and written in either case.
#[inline(always)]
pub fn ct_swap<T: ConstantTimeInt>(mask: Mask, a: &mut T, b: &mut T) {
    let (x, y) = (*a, *b);
    *a = T::ct_select(mask, y, x);
    *b = T::ct_select(mask, x, y);
}

/// Sorts fixed-width records into ascending order of key. `records` holds
/// consecutive records of `width` words each; the first `key_width` words of
/// a record are its key, compared lexicographically (word 0 most
/// significant), and the remaining words move with the key. The order of
/// records with equal keys is unspecified.
///
/// # Panics
///
/// If `key_width` is 0 or exceeds `width`, if `records.len()` is not a
/// multiple of `width`, or if the number of records is neither 0 nor a power
/// of two. All of these are public.
pub fn bitonic_sort(records: &mut [u64], width: usize, key_width: usize) {
    bitonic_sort_observed(records, width, key_width, |_, _| {});
}

/// [`bitonic_sort`], calling `observe(i, j)` before each compare-and-swap of
/// records `i < j`, so tests can check that the sequence of compare-and-swaps
/// does not depend on the input.
#[inline(always)]
fn bitonic_sort_observed(
    records: &mut [u64],
    width: usize,
    key_width: usize,
    mut observe: impl FnMut(usize, usize),
) {
    assert!(
        0 < key_width && key_width <= width,
        "key_width must satisfy 0 < key_width <= width, got key_width={key_width}, width={width}"
    );
    assert_eq!(records.len() % width, 0, "records length must be a multiple of width");
    let n = records.len() / width;
    assert!(
        n == 0 || n.is_power_of_two(),
        "number of records must be 0 or a power of two, got {n}"
    );
    // `block` is the length of the bitonic sequences being merged and
    // `stride` the distance between compared records. Branches below depend
    // only on these and on record indices, all of which are public.
    let mut block = 2;
    while block <= n {
        let mut stride = block / 2;
        while stride > 0 {
            for i in 0..n {
                let j = i ^ stride;
                if j > i {
                    observe(i, j);
                    let ascending = i & block == 0;
                    compare_and_swap(records, width, key_width, i, j, ascending);
                }
            }
            stride /= 2;
        }
        block *= 2;
    }
}

/// Returns whether key `a` precedes key `b` lexicographically, reading every
/// word of both.
#[inline(always)]
fn key_lt(a: &[u64], b: &[u64]) -> Mask {
    let mut less = Mask::FALSE;
    let mut equal_so_far = Mask::TRUE;
    for (&x, &y) in a.iter().zip(b) {
        less = less | (equal_so_far & x.ct_lt(y));
        equal_so_far = equal_so_far & x.ct_eq(y);
    }
    less
}

/// Puts records `i < j` into ascending order of key if `ascending`, and into
/// descending order otherwise.
#[inline(always)]
fn compare_and_swap(
    records: &mut [u64],
    width: usize,
    key_width: usize,
    i: usize,
    j: usize,
    ascending: bool,
) {
    let (low, high) = records.split_at_mut(j * width);
    let a = &mut low[i * width..(i + 1) * width];
    let b = &mut high[..width];
    let swap = if ascending {
        key_lt(&b[..key_width], &a[..key_width])
    } else {
        key_lt(&a[..key_width], &b[..key_width])
    };
    for (x, y) in a.iter_mut().zip(b.iter_mut()) {
        ct_swap(swap, x, y);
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

    /// Appends `width - key.len()` payload words computed from `key`, so
    /// records with equal keys are identical and each payload identifies its
    /// key.
    fn pad_to_width(key: &[u64], width: usize) -> Vec<u64> {
        let digest = key.iter().fold(0u64, |h, &k| h.rotate_left(17) ^ k);
        let payload = (key.len()..width).map(|w| digest.wrapping_mul(w as u64 + 3) ^ w as u64);
        key.iter().copied().chain(payload).collect()
    }

    /// Keys of `n` records: ascending, descending, all equal, few distinct
    /// values per word (so later words break ties), and random.
    fn key_sets(n: usize, key_width: usize, rng: &mut SplitMix64) -> Vec<Vec<Vec<u64>>> {
        let ascending: Vec<Vec<u64>> = (0..n as u64).map(|i| vec![i; key_width]).collect();
        let descending = ascending.iter().rev().cloned().collect();
        let equal = vec![vec![7; key_width]; n];
        let mut random_keys = |modulus: u64| -> Vec<Vec<u64>> {
            (0..n).map(|_| (0..key_width).map(|_| rng.next_u64() % modulus).collect()).collect()
        };
        let few = random_keys(3);
        let random = random_keys(u64::MAX);
        vec![ascending, descending, equal, few, random]
    }

    fn flatten(keys: &[Vec<u64>], width: usize) -> Vec<u64> {
        keys.iter().flat_map(|key| pad_to_width(key, width)).collect()
    }

    #[test]
    fn ct_swap_swaps_iff_mask_holds() {
        let (mut a, mut b) = (3u64, u64::MAX);
        ct_swap(Mask::FALSE, &mut a, &mut b);
        assert_eq!((a, b), (3, u64::MAX));
        ct_swap(Mask::TRUE, &mut a, &mut b);
        assert_eq!((a, b), (u64::MAX, 3));

        let (mut c, mut d) = (i64::MIN, -1i64);
        ct_swap(Mask::FALSE, &mut c, &mut d);
        assert_eq!((c, d), (i64::MIN, -1));
        ct_swap(Mask::TRUE, &mut c, &mut d);
        assert_eq!((c, d), (-1, i64::MIN));
    }

    #[test]
    fn key_lt_is_lexicographic() {
        let cases: [(&[u64], &[u64], bool); 7] = [
            (&[0, 5], &[1, 0], true),
            (&[1, 0], &[0, 5], false),
            (&[1, 2], &[1, 3], true),
            (&[1, 3], &[1, 2], false),
            (&[1, 2], &[1, 2], false),
            (&[u64::MAX - 1, u64::MAX], &[u64::MAX, 0], true),
            (&[4], &[9], true),
        ];
        for (a, b, expected) in cases {
            assert_eq!(key_lt(a, b).declassify(), expected, "key_lt({a:?}, {b:?})");
        }
    }

    #[test]
    fn sort_matches_std_sort_and_keeps_payloads_with_keys() {
        let mut rng = SplitMix64(11);
        for log_n in 0..=8 {
            let n = 1usize << log_n;
            for key_width in 1..=3 {
                for payload_width in [0, 1, 3] {
                    let width = key_width + payload_width;
                    for mut keys in key_sets(n, key_width, &mut rng) {
                        let mut records = flatten(&keys, width);
                        bitonic_sort(&mut records, width, key_width);
                        keys.sort_unstable();
                        assert_eq!(
                            records,
                            flatten(&keys, width),
                            "n={n}, key_width={key_width}, width={width}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sort_accepts_no_records() {
        bitonic_sort(&mut [], 4, 2);
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn sort_rejects_record_count_that_is_not_a_power_of_two() {
        bitonic_sort(&mut [3, 1, 2], 1, 1);
    }

    #[test]
    #[should_panic(expected = "multiple of width")]
    fn sort_rejects_partial_record() {
        bitonic_sort(&mut [3, 1, 2], 2, 1);
    }

    #[test]
    #[should_panic(expected = "key_width")]
    fn sort_rejects_key_wider_than_record() {
        bitonic_sort(&mut [3, 1], 1, 2);
    }

    #[test]
    #[should_panic(expected = "key_width")]
    fn sort_rejects_empty_key() {
        bitonic_sort(&mut [3, 1], 1, 0);
    }

    #[test]
    fn compare_and_swap_sequence_does_not_depend_on_input() {
        let mut rng = SplitMix64(5);
        let (key_width, width) = (2, 4);
        for log_n in 0..=7 {
            let n = 1usize << log_n;
            let mut sequences = key_sets(n, key_width, &mut rng).into_iter().map(|keys| {
                let mut records = flatten(&keys, width);
                let mut pairs = Vec::new();
                bitonic_sort_observed(&mut records, width, key_width, |i, j| pairs.push((i, j)));
                pairs
            });
            let first = sequences.next().unwrap();
            assert_eq!(first.len(), n / 2 * log_n * (log_n + 1) / 2, "n={n}");
            for other in sequences {
                assert_eq!(other, first, "n={n}");
            }
        }
    }
}
