# Constant-time check of the histograms

[BINSEC](https://github.com/binsec/binsec)'s relational symbolic execution
(`binsec -sse -checkct`) reports any branch or memory address in a compiled
binary that can differ between two runs with the same public inputs and
different secrets. This directory applies it to `ObliviousHistogram`, which
should be reported secure, and to `HashHistogram`, a non-oblivious baseline that
should be reported insecure.

## How it works

`ct_harness` ([`../ct_harness.rs`](../ct_harness.rs)) runs one histogram, chosen
on the command line, on 4 items with `max_len` 9.
[`make_core.gdb`](make_core.gdb) writes a core dump at `ct_begin`, after two
steps that BINSEC cannot execute: calibrating the noise, which uses
floating-point arithmetic (BINSEC's x86-64 decoder does not translate
floating-point arithmetic into its intermediate language), and the first
`HashMap` construction, which fetches hashing keys from the operating system
through a system call.

[`checkct.ini`](checkct.ini) configures the analysis that starts from that dump:

-   make the noise seed and the items secret through `ct_secret_input`. Without
    this, nothing is secret and every check passes trivially.
-   make the CPU report no optional instruction sets. Without this step, the
    `rand_chacha` library would invoke AVX2 code on a CPU that supports it.
    BINSEC's x86-64 decoder does not translate many AVX and AVX2 instructions
    into its intermediate language, so the analysis would risk stopping on one
    and being unable to report `secure`. With this step, `rand_chacha` runs its
    SSE code instead.
-   stop the analysis at the first
    [declassification marker](../../primitives/declassify.rs) or at `ct_end`.
    For `ObliviousHistogram`, the marker comes right after `oblivious_release`,
    so the check covers `with_params`, `accumulate` and `oblivious_release`.
    `non_oblivious_post_processing` operates only on the released pairs, which
    are public, and is not checked. `HashHistogram` has no marker.

## Running the check

Requirements: `gdb`, and BINSEC 0.10 or later with `unisim_archisec` and an SMT
solver (see BINSEC's
[installation instructions](https://github.com/binsec/binsec/blob/master/INSTALL.md)).

### Build

As stated previously, BINSEC's x86-64 decoder does not translate many AVX
instructions, such as the `vbroadcastf128` that `HashMap` hashing compiles to by
default; BINSEC stops a path at such an instruction and cannot report `secure`.
From `examples/oblivious_dp/`, build the harness without AVX instructions:

```shell
bazel build -c opt \
  --copt=-march=westmere \
  --@rules_rust//rust/settings:extra_rustc_flag=-Ctarget-cpu=westmere \
  --@rules_rust//rust/settings:extra_rustc_flag=-Ctarget-feature=-avx \
  --@rules_rust//rust/settings:extra_rustc_flag=-Ctarget-feature=-avx2 \
  //histograms:ct_harness
```

#### Build details and troubleshooting

The two scripts, `checkct.ini` and `make_core.gdb` (next section), refer to four
functions by name. Double-check that they have four different addresses, since
the linker may merge functions with identical code:

```shell
nm bazel-bin/histograms/ct_harness \
  | grep -E ' (ct_begin|ct_end|ct_secret_input|oblivious_primitives_declassify_u64)$'
```

### Run

From `examples/oblivious_dp/`, write a core dump for one histogram. Below, we
show how to test `ObliviousHistogram`:

```shell
gdb -batch \
  -x histograms/ct_check/make_core.gdb \
  -ex 'generate-core-file /tmp/core.oblivious' \
  -ex kill \
  --args bazel-bin/histograms/ct_harness oblivious
```

Assuming `binsec` is in your `PATH`,[^1] run the check on it:

[^1]: If you installed `binsec` in a local opam switch, activate the switch first, e.g. `eval $(opam env --switch=<path to your binsec checkout> --set-switch)`.

```shell
binsec -sse -checkct -sse-no-screen \
  -sse-script histograms/ct_check/checkct.ini \
  -sse-depth 10000000 \
  -sse-timeout 120 \
  /tmp/core.oblivious \
  2>&1 | tee -i /tmp/oblivious.log
```

This check explores a single path and should print out `[checkct:result] Program
status is : secure` within seconds.

To test `HashHistogram`, replace `oblivious` in the above commands with `hash`.
It should report leaks within seconds, but its paths multiply at every branch on
secret data and it would run for hours; `-sse-timeout` ends it, and the status
is `insecure` once any leak has been found. `tee -i` keeps logging if the run is
interrupted with Ctrl-C, so BINSEC's summary is not lost.
