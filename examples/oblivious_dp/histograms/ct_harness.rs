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

//! Runs one histogram on secret inputs, for a constant-time check of the
//! compiled binary with BINSEC (`ct_check/checkct.ini`).
//!
//! Usage: `ct_harness oblivious|hash`.
//!
//! The analysis starts from a core dump taken at `ct_begin`
//! (`ct_check/make_core.gdb`) and ends at `ct_end`. Between them,
//! `ct_secret_input` marks the noise seed and the items as secret. Everything
//! else (the number of items, `MAX_LEN` and the privacy parameters) is public.

use dp_histograms::{HashHistogram, HistogramParams, Item, ObliviousHistogram, ITEM_CAPACITY};
use std::collections::HashMap;
use std::hint::black_box;

/// Number of `accumulate` calls.
const N: usize = 4;

/// Bytes counted per item; encoded strings span two words.
const MAX_LEN: usize = 9;

enum Mode {
    Oblivious,
    Hash,
}

// Each of the three functions below has a body unlike any other function's, so
// the linker cannot merge it with another (identical code folding) and it keeps
// an address of its own for the BINSEC script to refer to.

/// Does nothing at run time. The BINSEC script replaces it with code that
/// makes the `len` bytes at `ptr` secret.
#[inline(never)]
#[unsafe(no_mangle)]
extern "C" fn ct_secret_input(ptr: *mut u8, len: usize) {
    black_box((ptr, len, 0u8));
}

/// Marks where the core dump is taken.
#[inline(never)]
#[unsafe(no_mangle)]
extern "C" fn ct_begin() {
    black_box(1u8);
}

/// Marks where the analysis stops.
#[inline(never)]
#[unsafe(no_mangle)]
extern "C" fn ct_end() {
    black_box(2u8);
}

fn main() {
    let mode = match std::env::args().nth(1).as_deref() {
        Some("oblivious") => Mode::Oblivious,
        Some("hash") => Mode::Hash,
        _ => {
            eprintln!("usage: ct_harness oblivious|hash");
            std::process::exit(2);
        }
    };
    // Construction uses floating point, which BINSEC cannot execute, so it
    // happens before the core dump.
    let params = HistogramParams::new(1.0, 1e-6, MAX_LEN).expect("valid parameters");
    // The first `HashMap::new` in a thread fetches hashing keys from the
    // operating system, a system call BINSEC cannot execute.
    black_box(HashMap::<u64, u64>::new());
    let mut seed = [0u8; 32];
    let mut items: Vec<Item> = (0..N).map(|_| Item::new([0; ITEM_CAPACITY], 0)).collect();

    ct_begin();
    ct_secret_input(seed.as_mut_ptr(), seed.len());
    for item in &mut items {
        ct_secret_input((item as *mut Item).cast(), size_of::<Item>());
    }
    let released = match mode {
        Mode::Oblivious => {
            let mut histogram = ObliviousHistogram::with_params(&params, seed);
            for item in &items {
                histogram.accumulate(item);
            }
            histogram.report()
        }
        Mode::Hash => {
            let mut histogram = HashHistogram::with_params(&params, seed);
            for item in &items {
                histogram.accumulate(item);
            }
            histogram.report()
        }
    };
    ct_end();
    black_box(released);
}
