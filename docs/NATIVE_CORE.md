# Native C++20 Core — Architecture & Parity Contract

**Status:** Phases 0–4 complete (`libpaudit` + nanobind extension + standalone CLI).

## Overview

The audit engine is implemented as a C++20 library (`libpaudit` under [`native/`](../native/)) that powers two shipped front ends (with a prebuilt-binary GitHub Action planned):

1. **`predictive-audit` standalone binary.** A single native executable with no Python runtime. It reads CSV/TSV and preserves all CLI flags, TOML configs, report formats, and `0`/`1`/`2` exit codes.
2. **The Python package (`predictive_audit._native`).** `from predictive_audit import audit, batch_audit, report` dispatches through a thin nanobind extension while keeping the pure-Python implementation in-tree as a **reference oracle** (`PREDICTIVE_AUDIT_BACKEND=auto|native|python`).

## Key Architectural Decisions

| Area | Choice | Rationale |
|---|---|---|
| Language / standard | C++20 | `std::span`, concepts, `<bit>`; supported by GCC 12+, Clang 15+, MSVC 19.3x. |
| Python bindings | **nanobind** | Smaller, faster-compiling, and lower-overhead than pybind11; zero-copy `ndarray` → `std::span<const double>` with GIL released around kernels. |
| Build & wheels | CMake ≥ 3.24 + **scikit-build-core** + **cibuildwheel** | One CMake project builds the standalone CLI, Catch2 tests, and platform wheels (Linux x86_64/aarch64, macOS arm64/x86_64, Windows x64; CPython 3.10–3.13). |
| Threading | Fixed in-house thread pool (`std::jthread`) | Avoids OpenMP (no `libomp` on Apple Clang by default); fork-safe; deterministic work partitioning. |
| RNG | **Bit-exact NumPy** `SeedSequence` + `PCG64` + `Generator.integers` (Lemire) | Same seed produces identical draws to `np.random.default_rng`, so bootstrap CIs match the Python reference bit for bit. |
| FFT | **pocketfft** (header-only C++) | Matches NumPy's own FFT backend to ~1e-15 for Politis–White and season estimation. |
| Linear algebra | LU with partial pivoting (LAPACK `dgesv` equivalent) | Ridge AR systems are small (`(p+1) × (p+1)`); singular systems fall back to NumPy least squares. |
| Student-$t$ tail | Regularized incomplete beta (Lentz continued fraction + Stirling-differenced log-beta) | Matches `scipy.stats.t.sf` to `< 2e-9` relative over df `1..5e7` without a Boost dependency. |
| CSV/TSV reader | In-house tokenizer + parallel column conversion + pandas float converters | Matches `pd.read_csv` bit for bit across pandas 2.x, 3.0 (`precise_xstrtod`), and ≥ 3.1 (`fast_float`). |
| CLI & TOML | Hand-written argparse-compatible parser + **toml++** | Preserves prefix abbreviations, negative-number values, two-pass TOML defaults, and exact error messages. |
| JSON | Hand-written strict RFC 8259 writer | Reproduces `json.dumps(indent=2)` layout, ASCII escapes, `NaN`/`Inf` → `null`, and shortest round-trip Python `repr` floats. |
| Testing | **Catch2** + Hypothesis parity tests + golden CLI fixtures | Native unit tests, ASan/UBSan/TSan CI jobs, and cross-OS golden verification in `tests/golden/`. |

## Implemented Phases

### Phase 0 — Scaffolding
- CMake C++20 project with strict warnings (`PAUDIT_WERROR`), pinned `clang-format` 19.1.7, `clang-tidy`, and sanitizer presets (`address,undefined` and `thread`).
- `scikit-build-core` + nanobind extension (`predictive_audit._native`) and `_backend.py` runtime switch.
- Cross-OS CI (Linux/macOS/Windows) running native builds, Catch2, sanitizers, and the full pytest suite on both backends.

### Phase 1 — Hot-Path Kernels
- `compute` / `score` / `table` for all 9 additive and confusion-matrix metrics (NumPy pairwise summation order).
- Interleaved prefix-sum Circular Block Bootstrap (`_is_aligned_panel`, `_group_circular_layout`, parallel draw evaluation), `estimate_block_length` (Politis–White via pocketfft), `diebold_mariano`, `benjamini_hochberg`, `holm_bonferroni`, and `np.percentile`-exact linear interpolation.
- `-ffp-contract=off` on GCC/Clang to prevent FMA drift against NumPy across CPUs.
- **Measured speedup:** 3–11× faster bootstrap kernels (bit-identical to NumPy; up to ~4× thread scaling on memory-bound 1M-row F1).

### Phase 2 — Baselines, Rank Metrics & Rank Bootstrap
- Group-aware `lag_target`, `persistence`, `seasonal_naive`, pandas-exact Kahan `moving_average` (bit-identical), `ewma` (following installed pandas major version), parallel per-group Ridge `linear_ar`, and pooled FFT `estimate_season`.
- Bit-identical scikit-learn `roc_auc`, `pr_auc`, $O(n \log n)$ `optimal_threshold`, and single-sort $O(n)$ weighted-sweep rank-metric bootstrap.
- **Measured speedup:** 71× faster Ridge AR(5), 130–170× faster ROC/PR bootstraps, **17.4×** faster full 785-series panel audit (`3.62 s → 0.21 s`).

### Phase 3 — Full Pipeline in C++
- Columnar `AuditColumns` extraction, stable sort + group indexing with $O(n)$ already-sorted fast path, all six checks with verbatim summary formatting, and parallel `audit_each_series` for `batch_audit`.
- SciPy and scikit-learn moved to the optional `[reference]` extra (imported lazily only on the Python backend), cutting package import time from **0.70 s → 0.18 s**.
- **Measured speedup:** 3.4–8.3× faster 10k-row `audit()`, **27×** faster 785-series panel audit, **34×** faster 785-series `batch_audit`.

### Phase 4 — Standalone CLI
- Standalone `predictive-audit` executable (`native/src/cli.cpp`, `csv.cpp`, `report.cpp`) with `--wide`, `--threads`, TOML config, and bit-exact `pd.read_csv` float parsing across pandas 2.x / 3.0 / 3.1.
- The Python console script delegates to `_native.cli_main(argv)` and falls back cleanly to pandas only for Parquet, Feather, compressed files, or unsupported edge cases.
- Verified across 11 golden CLI fixtures (`tests/golden/`), 8,000 generated CSV parity tests, and 300 randomized CLI parity runs.
- **Measured speedup:** CLI startup **4.7 ms** vs. 246 ms; 10,000-row CLI audit **7.3 ms** vs. 744 ms (**100×**); 785 × 1,000 panel CSV **0.30 s** vs. 1.04 s.

## Determinism Contract

- Identical inputs, flags, and `--seed` produce identical reports on every OS and at any `--threads` count.
- Bootstrap block starts are drawn sequentially from one NumPy-identical PCG64 stream in bounded chunks (≤ 4M starts) and evaluated in parallel into fixed output slots.
- Floating-point reductions use fixed pairwise order—never thread completion order.

## Roadmap (Next)

- **Distribution:** publish static standalone binaries (Linux musl x86_64/aarch64, macOS universal2, Windows x64) with SHA-256 checksums on GitHub Releases and wire `action.yml` to fetch the prebuilt binary directly.
- **Optional:** Arrow-backed native Parquet/Feather reader behind `PAUDIT_WITH_ARROW=ON`.
