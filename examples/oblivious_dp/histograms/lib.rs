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

//! Differentially private histograms of short byte strings.
//!
//! Each call to `accumulate` adds one user's single item, matching the
//! replacement-DP setting of [`dp_noise`]. `report` adds truncated discrete
//! Laplace noise to the count of every distinct string and releases the
//! strings whose noisy count reaches the threshold from [`dp_noise::calibrate`].
//! Released pairs are sorted by string, an order that depends only on the
//! released set.

pub mod hash_histogram;
pub mod item;
pub mod oblivious_histogram;

pub use hash_histogram::HashHistogram;
pub use item::{Item, ITEM_CAPACITY};
pub use oblivious_histogram::ObliviousHistogram;

use dp_noise::{calibrate, Calibration, DLapSampler, DpParams, DpParamsError};
use rand::rngs::SysRng;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use std::fmt;

/// Why a histogram could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistogramError {
    /// `max_len` exceeds [`ITEM_CAPACITY`].
    MaxLenTooLarge,
    /// [`dp_noise::calibrate`] or [`DLapSampler::new`] rejected the privacy
    /// parameters.
    InvalidParams(DpParamsError),
}

impl fmt::Display for HistogramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HistogramError::MaxLenTooLarge => write!(f, "max_len exceeds {ITEM_CAPACITY}"),
            HistogramError::InvalidParams(error) => {
                write!(f, "invalid privacy parameters: {error}")
            }
        }
    }
}

impl std::error::Error for HistogramError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            HistogramError::MaxLenTooLarge => None,
            HistogramError::InvalidParams(error) => Some(error),
        }
    }
}

impl From<DpParamsError> for HistogramError {
    fn from(error: DpParamsError) -> HistogramError {
        HistogramError::InvalidParams(error)
    }
}

/// The parameters a histogram is built from: `max_len`, and the release
/// threshold and noise sampler for `(epsilon, delta)`.
#[derive(Clone, Debug)]
pub struct HistogramParams {
    pub(crate) max_len: usize,
    pub(crate) calibration: Calibration,
    pub(crate) sampler: DLapSampler,
}

impl HistogramParams {
    /// Checks `max_len` and derives the release threshold and noise sampler
    /// for `(epsilon, delta)` replacement DP.
    pub fn new(
        epsilon: f64,
        delta: f64,
        max_len: usize,
    ) -> Result<HistogramParams, HistogramError> {
        if max_len > ITEM_CAPACITY {
            return Err(HistogramError::MaxLenTooLarge);
        }
        let calibration = calibrate(&DpParams { epsilon, delta })?;
        let sampler = DLapSampler::from_calibration(&calibration)?;
        Ok(HistogramParams { max_len, calibration, sampler })
    }
}

/// A ChaCha20 generator seeded from the operating system.
///
/// # Panics
///
/// If the operating system cannot supply randomness.
pub(crate) fn os_seeded_rng() -> ChaCha20Rng {
    ChaCha20Rng::try_from_rng(&mut SysRng).expect("operating system randomness is unavailable")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_params_checks_max_len_and_params() {
        assert!(HistogramParams::new(1.0, 1e-6, ITEM_CAPACITY).is_ok());
        assert_eq!(
            HistogramParams::new(1.0, 1e-6, ITEM_CAPACITY + 1).unwrap_err(),
            HistogramError::MaxLenTooLarge
        );
        assert_eq!(
            HistogramParams::new(0.0, 1e-6, 8).unwrap_err(),
            HistogramError::InvalidParams(DpParamsError::InvalidEpsilon)
        );
        assert_eq!(
            HistogramParams::new(1.0, 1.0, 8).unwrap_err(),
            HistogramError::InvalidParams(DpParamsError::InvalidDelta)
        );
    }
}
