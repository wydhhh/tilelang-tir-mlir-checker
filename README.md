# TileLang TIR → MLIR Checker

本地 CLI：导出 TileLang 编译的五阶段 Trace，逐阶段做官方结构校验，在 RV64 Linux 上独立编译并执行 03/04，对照测试用例的参考输出。发现差异后，用 `show` 回查原始 IR 行号。

`export` 和真机执行需要本机 RV64 Linux 及匹配的 TileLang/TVM、Buddy LLVM 工具链。已有 Trace 的文本观察和 `show` 可离线运行；显式选择官方后端时，本机还需安装匹配的绑定。请求的后端或工具链不可用时会明确报错，不切换执行路径。

```sh
python -m pip install '.[execution]'
```

| 命令 | 用途 |
| --- | --- |
| `export --adapter ADAPTER --out TRACE` | 执行真实编译，保存 00–04 原始文本及 `manifest.json`。 |
| `run --adapter ADAPTER --out RUN` | 导出并对照 `03_native`、`04_native`、`final_native`。加 `--static-only` 时仍编译导出，但不执行产物。 |
| `check --trace TRACE [--case CASE] [--out REPORT]` | 有 `--case` 时独立编译执行 03/04；省略时仅做静态检查和所请求的官方结构校验。 |
| `show --trace TRACE --stage 03 --start 62 --end 68` | 校验 Trace 后返回带原始行号的闭区间文本。 |

```sh
tir-mlir-check check --trace ./trace --case ./reference_cases.py --out ./check-result \
  --tir-backend tvm --mlir-backend official --mlir-opt /path/to/bin/mlir-opt
tir-mlir-check show --trace ./trace --stage 03 --start 62 --end 68
```

`run` 和 `check` 可通过 `--timeout`、`--seed` 控制隔离子进程预算和用例种子。需要不同的官方前端 Python 时可传 `--ir-python`；单独配置 TVM 用 `--tir-python`。原生工具链可通过 `--llvm-root`、`--mlir-translate`、`--clang` 指定。命令的完整选项见 `--help`。

编译适配器提供 `make_kernel()`；数值用例由可信本地 Python 文件中的 `make_cases(seed)` 提供，返回 `tir_mlir_checker.cases.TestCase`，包含实参、输出位置、独立参考和比较策略。`run` 使用同一适配器提供这两项入口。

报告分别记录 TVM 的 SSA/良构校验、MLIR 官方解析和 verifier、外部 `mlir-opt` 结果，以及各原生阶段的数值结论。03 和 04 从各自快照独立降级，03 不重跑 03→04 优化；两阶段执行隔离在各自的子进程。只有 `run` 覆盖完整编译产物 `final_native`。数值通过仅覆盖已运行的用例，结构校验通过不能推出语义等价；阶段差异也不能单独归因到某个 Pass。

标准输出为 JSON；检查产出 Markdown 和证据 ZIP，包含 Trace、原始诊断和可用的原生执行记录。退出码：`0` 请求的检查完成，`1` 数值差异，`2` 输入错误，`3` 验证/工具故障（含崩溃与超时），`4` 不支持。
