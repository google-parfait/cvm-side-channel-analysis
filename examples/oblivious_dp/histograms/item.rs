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

//! The input type of the histograms, and its encoding as words.

use oblivious_primitives::ConstantTimeInt;

/// Size of every [`Item`] buffer, and the largest supported `max_len`.
pub const ITEM_CAPACITY: usize = 255;

/// A byte string of length `len` stored in the first `len` bytes of a
/// fixed-size buffer. Bytes at positions `>= len` are ignored.
///
/// Every `Item` occupies the same memory whatever the string's length, so a
/// histogram can read a fixed set of addresses from it.
#[derive(Clone)]
pub struct Item {
    bytes: [u8; ITEM_CAPACITY],
    len: u8,
}

impl Item {
    /// Wraps a buffer whose first `len` bytes hold the string. Does no work
    /// that depends on `len` or the contents.
    pub fn new(bytes: [u8; ITEM_CAPACITY], len: u8) -> Item {
        Item { bytes, len }
    }

    /// Copies `s`, truncated to [`ITEM_CAPACITY`] bytes, into a zeroed buffer.
    /// The copy reads `s.len()` bytes, so this reveals the length of `s`;
    /// callers that must hide it should fill a buffer themselves and use
    /// [`Item::new`].
    pub fn from_slice(s: &[u8]) -> Item {
        let len = s.len().min(ITEM_CAPACITY);
        let mut bytes = [0; ITEM_CAPACITY];
        bytes[..len].copy_from_slice(&s[..len]);
        Item { bytes, len: len as u8 }
    }

    /// Writes the string a histogram with bound `max_len` counts (the first
    /// `min(len, max_len)` bytes) into `out`, which must have length
    /// [`encoded_width`]`(max_len)`.
    ///
    /// Storing and comparing the string as a variable-length byte array would
    /// reveal its length. A fixed-length `u64` array suffices, because `ct_eq`
    /// and `ct_lt` compare such arrays in time independent of their contents.
    /// The array also holds the string's length, since the bytes alone cannot
    /// distinguish strings that differ only in trailing zero bytes. Both parts
    /// are zero-padded to fixed positions, so the layout and the work do not
    /// depend on the length. Reads `len` and `bytes[..max_len]`; no branch or
    /// index depends on them.
    ///
    /// # Panics
    ///
    /// If `max_len > ITEM_CAPACITY` or `out` has the wrong length.
    pub(crate) fn encode_into(&self, max_len: usize, out: &mut [u64]) {
        self.encode_into_observed(max_len, out, |_| {});
    }

    /// [`Item::encode_into`], calling `observe` with the position of each byte
    /// of `bytes` read, so tests can check that the positions do not depend on
    /// the item.
    ///
    /// Byte `position < max_len` of the string goes in word `position / 8`,
    /// most significant byte first, and the length goes at byte position
    /// `max_len`. Comparing outputs word by word therefore orders strings as
    /// `Vec<u8>` does.
    #[inline(always)]
    fn encode_into_observed(
        &self,
        max_len: usize,
        out: &mut [u64],
        mut observe: impl FnMut(usize),
    ) {
        assert!(max_len <= ITEM_CAPACITY, "max_len exceeds ITEM_CAPACITY");
        assert_eq!(
            out.len(),
            encoded_width(max_len),
            "out must have length encoded_width(max_len)"
        );
        let len = u64::from(self.len);
        let max_len_u64 = max_len as u64;
        let stored_len = u64::ct_select(len.ct_lt(max_len_u64), len, max_len_u64);
        out.fill(0);
        for (position, &byte) in self.bytes[..max_len].iter().enumerate() {
            observe(position);
            let kept = u64::ct_select((position as u64).ct_lt(stored_len), u64::from(byte), 0);
            out[position / 8] |= kept << byte_shift(position);
        }
        out[max_len / 8] |= stored_len << byte_shift(max_len);
    }
}

/// Number of words written by [`Item::encode_into`] for `max_len`:
/// `ceil((max_len + 1) / 8)`.
pub(crate) fn encoded_width(max_len: usize) -> usize {
    max_len / 8 + 1
}

/// Recovers the string from the output of [`Item::encode_into`]. Its memory
/// accesses depend on the string's length, so call it only on strings that
/// are released.
///
/// # Panics
///
/// If `words` has the wrong length or is not the output of
/// [`Item::encode_into`] with the same `max_len`.
pub(crate) fn decode(words: &[u64], max_len: usize) -> Vec<u8> {
    assert_eq!(
        words.len(),
        encoded_width(max_len),
        "words must have length encoded_width(max_len)"
    );
    let byte_at = |position: usize| (words[position / 8] >> byte_shift(position)) as u8;
    let len = usize::from(byte_at(max_len));
    assert!(len <= max_len, "encoded length exceeds max_len");
    (0..len).map(byte_at).collect()
}

/// Left shift that places a byte at `position` within its word, most
/// significant byte first.
fn byte_shift(position: usize) -> u32 {
    56 - 8 * (position % 8) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(item: &Item, max_len: usize) -> Vec<u64> {
        let mut out = vec![u64::MAX; encoded_width(max_len)];
        item.encode_into(max_len, &mut out);
        out
    }

    const MAX_LENS: [usize; 6] = [0, 1, 7, 8, 9, ITEM_CAPACITY];

    #[test]
    fn from_slice_copies_and_truncates() {
        let item = Item::from_slice(b"abc");
        assert_eq!(item.len, 3);
        assert_eq!(&item.bytes[..4], b"abc\0");

        let long: Vec<u8> = (0..300u32).map(|i| i as u8).collect();
        let item = Item::from_slice(&long);
        assert_eq!(usize::from(item.len), ITEM_CAPACITY);
        assert_eq!(&item.bytes[..], &long[..ITEM_CAPACITY]);
    }

    #[test]
    fn encoded_width_fits_max_len_bytes_and_a_length_byte() {
        for (max_len, width) in [(0, 1), (7, 1), (8, 2), (15, 2), (16, 3), (ITEM_CAPACITY, 32)] {
            assert_eq!(encoded_width(max_len), width, "max_len={max_len}");
        }
    }

    #[test]
    fn decode_inverts_encode_after_truncation() {
        let long: Vec<u8> = (0..ITEM_CAPACITY as u32).map(|i| (i * 37 + 1) as u8).collect();
        for max_len in MAX_LENS {
            for len in [0, 1, 7, 8, 9, 100, ITEM_CAPACITY] {
                let item = Item::from_slice(&long[..len]);
                let expected = &long[..len.min(max_len)];
                assert_eq!(
                    decode(&encode(&item, max_len), max_len),
                    expected,
                    "max_len={max_len}, len={len}"
                );
            }
        }
    }

    #[test]
    fn encode_ignores_bytes_past_len() {
        let mut junk = [b'x'; ITEM_CAPACITY];
        junk[..2].copy_from_slice(b"ab");
        for max_len in MAX_LENS {
            assert_eq!(
                encode(&Item::new(junk, 2), max_len),
                encode(&Item::from_slice(b"ab"), max_len),
                "max_len={max_len}"
            );
        }
    }

    #[test]
    fn encoded_order_matches_byte_string_order() {
        let strings: Vec<Vec<u8>> = [
            &b""[..],
            b"\0",
            b"\0\0",
            b"a",
            b"a\0",
            b"a\0b",
            b"ab",
            b"abcdefgh",
            b"abcdefgh\0",
            b"abcdefghi",
            b"b",
            b"\xff",
            b"\xff\xff\xff\xff\xff\xff\xff\xff\xff",
        ]
        .iter()
        .map(|s| s.to_vec())
        .collect();
        for max_len in [9, 16, ITEM_CAPACITY] {
            let fitting: Vec<Vec<u8>> =
                strings.iter().filter(|s| s.len() <= max_len).cloned().collect();
            let mut by_encoding = fitting.clone();
            by_encoding.sort_by_key(|s| encode(&Item::from_slice(s), max_len));
            let mut by_bytes = fitting;
            by_bytes.sort();
            assert_eq!(by_encoding, by_bytes, "max_len={max_len}");
        }
    }

    #[test]
    fn encode_reads_the_same_positions_for_every_length() {
        let bytes = [7u8; ITEM_CAPACITY];
        for max_len in MAX_LENS {
            let expected: Vec<usize> = (0..max_len).collect();
            for len in [0u8, 1, max_len as u8, u8::MAX] {
                let mut positions = Vec::new();
                let mut out = vec![0; encoded_width(max_len)];
                Item::new(bytes, len)
                    .encode_into_observed(max_len, &mut out, |p| positions.push(p));
                assert_eq!(positions, expected, "max_len={max_len}, len={len}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "encoded_width")]
    fn encode_rejects_output_of_wrong_length() {
        Item::from_slice(b"ab").encode_into(8, &mut [0; 1]);
    }
}
