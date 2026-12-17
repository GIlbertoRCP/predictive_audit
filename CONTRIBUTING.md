# Contributing to predictive-audit

Contributions are welcome—whether adding new forecasting baselines, leakage checks, benchmarks, or audited case studies.

## Local setup

You need a C++20 compiler (GCC 12+, Clang 15+/Apple Clang 15+, or MSVC 2022) and CMake ≥ 3.24.

```bash
uv sync --group dev   # builds the native extension (predictive_audit._native) via scikit-build-core
make check            # ruff + mypy + pytest coverage gate + native C++ unit tests
```

`uv sync` / `uv run` rebuild the extension automatically when files under `native/` change.

## Native engine and backends

The audit engine runs in C++20 (`native/`); see [docs/NATIVE_CORE.md](docs/NATIVE_CORE.md) for architecture and parity guarantees.
The pure-Python code paths stay as the reference oracle, and `PREDICTIVE_AUDIT_BACKEND` picks one:

```bash
make test-both            # full suite on the native engine and on the Python reference
make native-test          # standalone CMake build: library, predictive-audit binary, Catch2 tests
make native-asan          # same, with AddressSanitizer + UndefinedBehaviorSanitizer
make native-tsan          # same, with ThreadSanitizer (the bootstrap runs on a thread pool)
make bench-native         # Python reference vs native kernels -> benchmarks/native_kernels.json
make format               # clang-format (pinned 19.1.7) on native/
make golden-check         # the standalone binary vs the golden CLI outputs in tests/golden/
make golden               # re-record those outputs from the pure-Python CLI (review the diff)
```

New native kernels keep the existing Python signature and dispatch on `_backend.native` at call
time, so every kernel gets a parity test in `tests/test_native_parity.py` that runs identical
inputs through both backends. Where NumPy's evaluation order is defined (pairwise `np.sum`,
`np.cumsum`, `np.percentile`, `default_rng` draws), native results must be **bit-identical**;
reproduce NumPy's order rather than loosening a tolerance. The two documented exceptions are
results that come from LAPACK/BLAS (Ridge AR solves, dot products), and pandas' EWMA, whose own
arm64 build fuses multiply-adds. Parity tests scale their tolerance to the problem in those cases.

The CLI has two more kinds of parity checks:
- **The CSV reader** (`tests/test_native_csv.py`) must give exactly the `pandas.read_csv` columns, floats bit for bit, on generated files. pandas' float parser differs between 2.x, 3.0 and 3.1, so the reader follows the installed pandas.
- **The CLI** (`tests/test_native_cli.py`, `tests/golden/`) must match the Python CLI's exit codes and stderr exactly, and its text/Markdown output byte for byte. The exception is a BLAS-computed number that sits exactly on a rounding boundary: it may print one unit apart. JSON must match up to the BLAS-bound digits. The golden files are exact.

When a pandas behaviour is a bug rather than a rule (bare-CR line endings, for example), the reader raises `Unsupported` so pandas handles that input; it does not copy the bug.

Native kernels use all cores by default; set `PREDICTIVE_AUDIT_THREADS=N` (or call
`predictive_audit._native.set_num_threads(N)`) to limit them. Results never depend on the
thread count.

## Adding a new case study

1. Never commit third-party datasets or weights unless explicitly licensed; fetch them at a pinned commit with SHA-256 verification via `cases/_fetch.py`.
2. Document every preprocessing detail, reproduction check, and caveat (including caveats that cut against the finding) in `cases/<nn>_<name>/README.md`.
3. Keep reproduction scripts runnable via `uv run --group cases python cases/<nn>_<name>/run.py`.

## Pull request checklist

- All new code includes PEP 484 type annotations (`make typecheck`).
- Code passes `ruff check` (`make lint`).
- Unit and invariant tests cover new checks, metrics, or baselines (`make test`).
- Native changes pass `make native-test` and `make native-asan`, are clang-formatted (`make format`), and add a native-vs-Python parity test.
