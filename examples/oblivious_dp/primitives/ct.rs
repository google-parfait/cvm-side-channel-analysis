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

//! Constant-time comparison and selection for 64-bit integers.
//!
//! Each operation executes the same instructions and memory accesses whatever
//! its operands. Comparisons return a [`Mask`] instead of a `bool`, so that a
//! result can feed [`ConstantTimeInt::ct_select`] without a branch.
//!
//! Selection uses the `cmov` crate, whose conditional moves are inline
//! assembly that the compiler cannot turn back into branches. Ordering uses
//! the borrow-bit formula from BoringSSL's `constant_time_lt_w`, and
//! [`value_barrier`] hides the resulting bit from the optimizer for the same
//! reason.

use cmov::{Cmov, CmovEq};
use std::ops::{BitAnd, BitOr, Not};

/// The result of a constant-time comparison: all ones if the condition holds,
/// all zeros otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mask(u64);

impl Mask {
    /// The mask of a condition that holds.
    pub const TRUE: Mask = Mask(u64::MAX);
    /// The mask of a condition that does not hold.
    pub const FALSE: Mask = Mask(0);

    /// Builds a mask from a bit that is 0 or 1.
    #[inline(always)]
    fn from_bit(bit: u64) -> Mask {
        Mask(value_barrier(bit).wrapping_neg())
    }

    /// Returns 1 if the condition holds and 0 otherwise, without branching.
    #[inline(always)]
    pub fn to_bit(self) -> u64 {
        self.0 & 1
    }

    /// Returns the condition as a `bool`. Branching on the result reveals it,
    /// so call this only on conditions that may be public.
    pub fn declassify(self) -> bool {
        self.0 != 0
    }
}

impl BitAnd for Mask {
    type Output = Mask;

    #[inline(always)]
    fn bitand(self, rhs: Mask) -> Mask {
        Mask(self.0 & rhs.0)
    }
}

impl BitOr for Mask {
    type Output = Mask;

    #[inline(always)]
    fn bitor(self, rhs: Mask) -> Mask {
        Mask(self.0 | rhs.0)
    }
}

impl Not for Mask {
    type Output = Mask;

    #[inline(always)]
    fn not(self) -> Mask {
        Mask(!self.0)
    }
}

/// Constant-time comparison and selection.
pub trait ConstantTimeInt: Copy {
    /// Returns whether `self == other`.
    fn ct_eq(self, other: Self) -> Mask;

    /// Returns whether `self < other`.
    fn ct_lt(self, other: Self) -> Mask;

    /// Returns whether `self >= other`.
    #[inline(always)]
    fn ct_ge(self, other: Self) -> Mask {
        !self.ct_lt(other)
    }

    /// Returns `if_true` if `mask` is [`Mask::TRUE`] and `if_false` if it is
    /// [`Mask::FALSE`].
    fn ct_select(mask: Mask, if_true: Self, if_false: Self) -> Self;
}

impl ConstantTimeInt for u64 {
    #[inline(always)]
    fn ct_eq(self, other: u64) -> Mask {
        let mut equal = 0u8;
        self.cmoveq(&other, 1, &mut equal);
        Mask::from_bit(u64::from(equal))
    }

    #[inline(always)]
    fn ct_lt(self, other: u64) -> Mask {
        // The top bit of this expression is the borrow out of `self - other`.
        let borrow = self ^ ((self ^ other) | (self.wrapping_sub(other) ^ self));
        Mask::from_bit(borrow >> 63)
    }

    #[inline(always)]
    fn ct_select(mask: Mask, if_true: u64, if_false: u64) -> u64 {
        let mut result = if_false;
        // `Mask::TRUE` truncates to 0xff, `Mask::FALSE` to 0.
        result.cmovnz(&if_true, mask.0 as u8);
        result
    }
}

/// Flipping the sign bit maps `i64` order onto `u64` order.
const SIGN_BIT: u64 = 1 << 63;

impl ConstantTimeInt for i64 {
    #[inline(always)]
    fn ct_eq(self, other: i64) -> Mask {
        (self as u64).ct_eq(other as u64)
    }

    #[inline(always)]
    fn ct_lt(self, other: i64) -> Mask {
        ((self as u64) ^ SIGN_BIT).ct_lt((other as u64) ^ SIGN_BIT)
    }

    #[inline(always)]
    fn ct_select(mask: Mask, if_true: i64, if_false: i64) -> i64 {
        let mut result = if_false;
        result.cmovnz(&if_true, mask.0 as u8);
        result
    }
}

/// Returns `x` unchanged, through an empty assembly block that the optimizer
/// cannot see into. This stops it from proving that `x` is a single bit and
/// rewriting the mask arithmetic that follows into a branch.
#[inline(always)]
fn value_barrier(mut x: u64) -> u64 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    // SAFETY: the assembly is empty; it reads and writes only the register
    // holding `x`, and touches no memory, stack or flags.
    unsafe {
        std::arch::asm!("/* {0} */", inout(reg) x, options(nomem, nostack, preserves_flags));
    }
    x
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

    fn mask_of(condition: bool) -> Mask {
        if condition {
            Mask::TRUE
        } else {
            Mask::FALSE
        }
    }

    const U64_EDGES: [u64; 7] = [0, 1, 2, u64::MAX / 2, u64::MAX / 2 + 1, u64::MAX - 1, u64::MAX];
    const I64_EDGES: [i64; 7] = [i64::MIN, i64::MIN + 1, -2, -1, 0, 1, i64::MAX];

    /// Pairs of edge values, plus random pairs, including equal operands.
    fn u64_pairs() -> Vec<(u64, u64)> {
        let mut pairs: Vec<(u64, u64)> =
            U64_EDGES.iter().flat_map(|&a| U64_EDGES.iter().map(move |&b| (a, b))).collect();
        let mut rng = SplitMix64(1);
        for _ in 0..10_000 {
            let a = rng.next_u64();
            let b = rng.next_u64();
            pairs.extend([(a, b), (a, a), (a, a.wrapping_add(1))]);
        }
        pairs
    }

    fn i64_pairs() -> Vec<(i64, i64)> {
        let mut pairs: Vec<(i64, i64)> =
            I64_EDGES.iter().flat_map(|&a| I64_EDGES.iter().map(move |&b| (a, b))).collect();
        pairs.extend(u64_pairs().into_iter().map(|(a, b)| (a as i64, b as i64)));
        pairs
    }

    #[test]
    fn u64_comparisons_match_operators() {
        for (a, b) in u64_pairs() {
            assert_eq!(a.ct_eq(b), mask_of(a == b), "ct_eq({a}, {b})");
            assert_eq!(a.ct_lt(b), mask_of(a < b), "ct_lt({a}, {b})");
            assert_eq!(a.ct_ge(b), mask_of(a >= b), "ct_ge({a}, {b})");
        }
    }

    #[test]
    fn i64_comparisons_match_operators() {
        for (a, b) in i64_pairs() {
            assert_eq!(a.ct_eq(b), mask_of(a == b), "ct_eq({a}, {b})");
            assert_eq!(a.ct_lt(b), mask_of(a < b), "ct_lt({a}, {b})");
            assert_eq!(a.ct_ge(b), mask_of(a >= b), "ct_ge({a}, {b})");
        }
    }

    #[test]
    fn select_matches_if_else() {
        for (a, b) in u64_pairs() {
            for condition in [false, true] {
                let mask = mask_of(condition);
                let expected = if condition { a } else { b };
                assert_eq!(u64::ct_select(mask, a, b), expected);
                assert_eq!(i64::ct_select(mask, a as i64, b as i64), expected as i64);
            }
        }
    }

    #[test]
    fn mask_logic_matches_bool_logic() {
        for x in [false, true] {
            assert_eq!(!mask_of(x), mask_of(!x));
            assert_eq!(mask_of(x).to_bit(), u64::from(x));
            assert_eq!(mask_of(x).declassify(), x);
            for y in [false, true] {
                assert_eq!(mask_of(x) & mask_of(y), mask_of(x && y));
                assert_eq!(mask_of(x) | mask_of(y), mask_of(x || y));
            }
        }
    }
}
