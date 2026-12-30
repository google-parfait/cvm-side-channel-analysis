# Oblivious DP examples

Rust examples and building blocks for **data-oblivious** differentially private
(DP) computations: code whose instruction sequence and memory accesses do not
depend on secret data. A host that observes software and microarchitectural
side-channels will have a reduced surface for attack.

## Scope

Only the operations themselves are covered: the compiled code of each function
does the same work for all inputs. Callers must still keep secret values out of
branch conditions and array indices.

Deterministic memory encryption, as in AMD SEV-SNP, still reveals whether a
written value changed. The oblivious primitives in this library do not hide that.

Note that we may include non-oblivious counterparts as baselines for comparison.

## Crates

| Directory     | Crate                  | Contents                                                                                                 |
| ------------- | ---------------------- | -------------------------------------------------------------------------------------------------------- |
| `primitives/` | `oblivious_primitives` | Constant-time comparison (`ct_eq`, `ct_lt`, `ct_ge`), selection (`ct_select`), bitonic sort, declassify  |
| `dp_noise/`   | `dp_noise`             | Calibration of truncated discrete Laplace noise and a release threshold for counts under **replacement** DP (one item per user), plus a constant-time sampler |
| `histograms/` | `dp_histograms`        | Differentially private histograms of short byte strings: data-oblivious `ObliviousHistogram` and non-oblivious `HashHistogram` baseline |

## Building and testing

From `examples/oblivious_dp/`:

```bash
bazel test //...
```
