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

//! Markers for the points where a value derived from secrets may become
//! public, for example because it is part of a differentially private
//! release.
//!
//! At run time, [`declassify_u64`] and [`declassify_words`] leave their input
//! unchanged. Each calls a function with an unmangled symbol name that is
//! never inlined, so a tool checking a compiled binary for data obliviousness
//! can find the calls and treat their outputs as public. The symbol names
//! and C signatures of these functions are therefore part of this module's
//! contract.

/// Returns `x`, marking it as allowed to be public from here on. Callers
/// must use the returned value rather than `x`.
#[inline]
pub fn declassify_u64(x: u64) -> u64 {
    oblivious_primitives_declassify_u64(x)
}

/// Leaves `words` unchanged, marking its contents as allowed to be public
/// from here on.
#[inline]
pub fn declassify_words(words: &mut [u64]) {
    oblivious_primitives_declassify_words(words.as_mut_ptr(), words.len());
}

// `black_box` keeps the compiler from assuming that these functions return
// their argument or leave memory unchanged, so callers read the values after
// the call.

#[inline(never)]
#[unsafe(no_mangle)]
extern "C" fn oblivious_primitives_declassify_u64(x: u64) -> u64 {
    std::hint::black_box(x)
}

#[inline(never)]
#[unsafe(no_mangle)]
extern "C" fn oblivious_primitives_declassify_words(ptr: *mut u64, len: usize) {
    std::hint::black_box((ptr, len));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ends of the `u64` range and the values on either side of the top
    /// bit.
    const VALUES: [u64; 4] = [0, (1 << 63) - 1, 1 << 63, u64::MAX];

    #[test]
    fn declassify_u64_returns_input() {
        for x in VALUES {
            assert_eq!(declassify_u64(x), x);
        }
    }

    #[test]
    fn declassify_words_leaves_words_unchanged() {
        for len in 0..=VALUES.len() {
            let mut words = VALUES[..len].to_vec();
            declassify_words(&mut words);
            assert_eq!(words, VALUES[..len], "len={len}");
        }
    }
}
