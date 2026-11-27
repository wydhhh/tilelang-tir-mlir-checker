---
name: tir-mlir-check
description: Check local TileLang TIR and MLIR traces with official verifiers and compare independently compiled 03/04 RV64 outputs. Use when diagnosing TileLang lowering or inspecting original IR lines.
---

1. For an existing trace, run `tir-mlir-check check --trace TRACE --out NEW_DIR`. To request official checks, add `--tir-backend tvm --mlir-backend official --mlir-opt /path/to/bin/mlir-opt`. Use an environment with matching TVM and MLIR bindings.
2. For numerical evidence on RV64 Linux, add `--case CASE.py` pointing to trusted cases with independent references. To compile and capture a new trace, use `tir-mlir-check export --adapter ADAPTER.py --out TRACE` or `tir-mlir-check run --adapter ADAPTER.py --out NEW_DIR` to also check 03, 04, and the final artifact. Add `--static-only` to `run` when only export and structural checks are needed.
3. Inspect each result separately: official structural checks, `03_native`, `04_native`, and (for `run`) `final_native`. Exit 1 means a tested numerical difference; exit 2 is an input error, 3 a verification/tool failure, and 4 an unsupported request. Exit 0 covers only the requested checks and cases. Record the first observed difference without assuming which pass caused it.
4. Use `tir-mlir-check show --trace TRACE --stage 03 --start 62 --end 68` to cite the original IR line range. Link the Markdown record and evidence ZIP when reporting findings.
