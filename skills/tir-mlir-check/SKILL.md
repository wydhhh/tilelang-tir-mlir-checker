---
name: tir-mlir-check
description: Check local TileLang TIR and MLIR traces with official verifiers and compare independently compiled 03/04 RV64 outputs. Use when diagnosing TileLang lowering or inspecting original IR lines.
---

1. For an existing trace, run `tir-mlir-check check --trace TRACE --out OUT_DIR`. To request official checks, add `--tir-backend tvm --mlir-backend official --mlir-opt /path/to/bin/mlir-opt`. Use an environment with matching TVM and MLIR bindings. To run the same stages through buddy-mlir's own driver, add `--opt-backend buddy --buddy-opt /path/to/buddy-opt` (companion `mlir-translate`/`clang` still come from `--llvm-root`); the default `mlir` backend uses `mlir-opt`.
2. For numerical evidence on RV64 Linux, add `--case CASE.py` pointing to trusted cases with independent references. To compile and capture a new trace, use `tir-mlir-check export --adapter ADAPTER.py --out TRACE` or `tir-mlir-check run --adapter ADAPTER.py --out OUT_DIR` to also check 03, 04, and the final artifact. Add `--static-only` to `run` when only export and structural checks are needed.
3. Inspect each result separately: official structural checks, `03_native`, `04_native`, and (for `run`) `final_native`. Exit 1 means a tested numerical difference; exit 2 is an input error, 3 a verification/tool failure, and 4 an unsupported request. Exit 0 covers only the requested checks and cases. Record the first observed difference without assuming which pass caused it.
4. Use `tir-mlir-check show --trace TRACE --stage 03 --start 62 --end 68` to cite the original IR line range. Link the Markdown record and evidence ZIP when reporting findings.
5. For a native mismatch, run `tir-mlir-check diagnose --trace TRACE --case CASE.py --out OUT_DIR` with the same seed and toolchain. Read `diagnosis.md` and the one-case adapter; if 03 already fails, use its slice rather than bisecting 03→04.
   If the prefix evidence is inconclusive, report that boundary without naming a culprit. A slice lists candidate operations; use `show` to verify original lines.

Edit local IR in place without refreshing its manifest. Reusing a dedicated output directory replaces its contents.
