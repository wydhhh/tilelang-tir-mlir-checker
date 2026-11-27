# TileLang TIR → MLIR Checker

本地 CLI：导出 TileLang 编译的五阶段 Trace，逐阶段做官方结构校验，在 RV64 Linux 上独立编译并执行 03/04，对照测试用例的参考输出。发现差异后，用 `show` 回查原始 IR 行号。

`export` 和真机执行需要本机 RV64 Linux 及匹配的 TileLang/TVM、Buddy LLVM 工具链。已有 Trace 的文本观察和 `show` 可离线运行；显式选择官方后端时，本机还需安装匹配的绑定。请求的后端或工具链不可用时会明确报错，不切换执行路径。

```sh
git clone https://github.com/wyleeyuan/tilelang-tir-mlir-checker.git
cd tilelang-tir-mlir-checker
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init third_party/MutaKernel_v2
python -m pip install -e '.[execution]'
```

| 命令 | 用途 |
| --- | --- |
| `export --adapter ADAPTER --out TRACE` | 执行真实编译，保存 00–04 原始文本及 `manifest.json`。 |
| `run --adapter ADAPTER --out RUN` | 导出并对照 `03_native`、`04_native`、`final_native`。加 `--static-only` 时仍编译导出，但不执行产物。 |
| `check --trace TRACE [--case CASE] [--out REPORT]` | 有 `--case` 时独立编译执行 03/04；省略时仅做静态检查和所请求的官方结构校验。 |
| `show --trace TRACE --stage 03 --start 62 --end 68` | 读取当前阶段文件，返回带行号的闭区间文本。 |

```sh
tir-mlir-check check --trace ./trace --case ./reference_cases.py --out ./check-result \
  --tir-backend tvm --mlir-backend official --mlir-opt /path/to/bin/mlir-opt
tir-mlir-check show --trace ./trace --stage 03 --start 62 --end 68
```

可直接编辑阶段 IR 再跑 `check`、`diagnose` 或 `show`；`manifest.json` 只提供可选元数据，无需更新旧指纹。`--out` 可以重用本工具创建的目录；未标记的非空目录拒绝覆盖。请使用专用输出目录，避免与输入 Trace 重叠或包含适配器。

`run` 和 `check` 可通过 `--timeout`、`--seed` 控制隔离子进程预算和用例种子。需要不同的官方前端 Python 时可传 `--ir-python`；单独配置 TVM 用 `--tir-python`。原生工具链可通过 `--llvm-root`、`--mlir-translate`、`--clang` 指定。命令的完整选项见 `--help`。

编译适配器提供 `make_kernel()`；数值用例由可信本地 Python 文件中的 `make_cases(seed)` 提供，返回 `tir_mlir_checker.cases.TestCase`，包含实参、输出位置、独立参考和比较策略。`run` 使用同一适配器提供这两项入口。

报告分别记录 TVM 的 SSA/良构校验、MLIR 官方解析和 verifier、外部 `mlir-opt` 结果，以及各原生阶段的数值结论。03 和 04 从各自快照独立降级，03 不重跑 03→04 优化；两阶段执行隔离在各自的子进程。Clang 默认 `-O2`，与上游一致；可用 `TILELANG_RISCV_CLANG_OPT_LEVEL=0` 指定 `-O0`，原生结果记录实际级别。只有 `run` 覆盖完整编译产物 `final_native`。数值通过仅覆盖已运行的用例，结构校验通过不能推出语义等价；阶段差异也不能单独归因到某个 Pass。

标准输出为 JSON；检查产出 Markdown 和证据 ZIP，包含 Trace、原始诊断和可用的原生执行记录。退出码：`0` 请求的检查完成，`1` 数值差异，`2` 输入错误，`3` 验证/工具故障（含崩溃与超时），`4` 不支持。

### 离线冻结压力用例

默认在 SG2044 本机，用已有的 CPU PyTorch 环境生成冻结包，再在同一台机器运行 `check`、`diagnose` 和 `show`。生成器读取本地 MutaKernel_v2 压力策略，并记录可查到的 Git 提交，不需要 CUDA 或 LLM。支持已审核入口签名的 `Where`、`MatmulF32`、`Sum`，不会为任意 Trace 推测参考公式。

```sh
python tools/mutakernel_casegen.py \
  --operator Where --trace tests/fixtures/official_tir/where --seed 20261127 \
  --out /tmp/where-frozen
```

目标板无 PyTorch 时，也可在其他主机生成后把冻结包目录和对应 Trace 拷上板。`--mutakernel-root` 优先于环境变量；两者均省略时使用仓库的 `third_party/MutaKernel_v2`。Python 生成入口为 `tir_mlir_checker.stress.generate_stress_cases()`；默认 `policies="auto"` 选用多种浮点策略及整数/布尔边界。对索引等受约束输入用 `mutable_slots` 或 `domain_fn` 限定合法域；`metadata` 可记录被拒绝的非有限参考用例。它使用同一套上游策略，需要 CPU PyTorch，缺少依赖时会直接报错。包中的 `adapter.py` 直接提供 `make_cases(seed)`；数据已经冻结，执行时的种子不会重生成输入。加载器只使用标准库、NumPy，以及恢复低精度位型时所需的 `ml_dtypes`，不加载生成器、PyTorch 或 MutaKernel_v2。

```sh
tir-mlir-check check --trace /path/to/where-trace --case /path/to/where-frozen/adapter.py \
  --out /path/to/check-result --tir-backend tvm --mlir-backend official \
  --mlir-opt /path/to/bin/mlir-opt
```

Torch 仅用于生成；`check` 的官方 TIR 子进程加载匹配 Trace 的独立 TVM 和 TileLang C++ 类型注册，不初始化 TileLang Python。官方后端不可用时仍报错。完整 TileLang 编译（`export` / `run`）的上游依赖另计。

格式 v1 由 `cases.json`、`cases.npz` 和适配器组成。JSON 记录来源、种子、策略、参数、输出槽和比较规则；加载禁用 pickle。BF16 和 FP8 分别以 `uint16` 和 `uint8` 保存原始位型。每包最多 32 条、合计 64 MiB、单数组最多 100 万元素；非 C 连续输入直接拒绝。

生成器只变异只读入槽，每条用例独立重算 NumPy 参考。为限定有限值域，`near_overflow` 探针取正幅度并对 Matmul、Sum 分别缩放 (2^{-5})、(2^{-6})；消去探针另外保留符号，并使用 1/32 网格限制归约顺序的舍入影响。比较仍沿用对应参考用例的规则，两阶段各自与参考比对。

真机检出数值差异后，运行 `tir-mlir-check diagnose --trace TRACE --case CASE.py --out NEW_DIR`。退出码沿用 `check`：0 无差异、1 检出差异（含无法定位 Pass）、2 输入错误、3 工具故障、4 不支持。
`diagnosis.json` / `diagnosis.md` 记录首个反例或内核运行信号、阶段和静态切片。诊断仅覆盖 03/04；完整产物 `final_native` 另用 `run` 验证。只有 03 通过且 04 失败才尝试 Pass 前缀复跑（可用 `--passes` 指定），并在证据一致时导出前后 IR 与 diff。Pass 结论只覆盖该反例和实测的相邻前缀；二分假定前缀结果单调，不扫描其他跃迁。

自定义算子无需编辑生成器：在自己的适配器中提供独立参考，例如
`generate_stress_cases((x,), lambda a: np.square(a), mutable_slots=(0,), seed=seed)`，
其中 `x` 可采用该 Trace 的任意合法尺寸。需要把压力生成与真机进程隔开时，
先用 `save_frozen_cases()` 导出，再用生成的 `adapter.py` 执行。
