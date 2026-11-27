# TileLang TIR→MLIR Checker

检查 TileLang 从 TIR 到结构化 MLIR（Linalg）的降级语义。独立编译 03/04 并在 RV64 上快速对照数值；出现差异时，可用 TIR/MLIR 解释器及原始 IR 行号溯源。

![TileLang → MLIR 双引擎语义检查全景流](docs/architecture-flow.svg)

```text
TileLang 算子 + 适配文件
          |
          v
export: 真实编译，截取 5 阶段 IR
  00_tir_initial -> 01_tir_legalized -> 02_tir_optimized
                                             |
                                             v  (主检查边界: 02 -> 03)
                        03_mlir_linalg -> 04_mlir_final
          |
          v
check: 文件校验 + 基础规则 + 官方结构验证(可选)
  ir: 各阶段独立数值模拟
  native: 03/04 独立编译与真机对照
  hybrid: 真机发现数值差异时回放首个反例
          |
          v
诊断 + 首个反例 + 原始 IR + 数组证据
          |
          v
show 回查行号 -> Agent 溯源分析 -> 三段式人类报告

run = export + check
```

五份快照均取自 LLVM 后端生成机器码之前；支持 **CLI 独立运行**、**Python API** 以及 **零依赖 MCP `stdio` 服务**（配合配套 [Agent Skill](skills/tir-mlir-check/SKILL.md) 使用）。

---

## 当前能力与验证基线

- **SG2044 真机普查（520 份正式快照，487 个唯一五阶段指纹）：** 04 独立编译、ELF 校验并加载 **520/520（100.0%）**，03 **519/520（99.8%）**，双阶段具备可调用 ABI **515/520（99.0%）**。形状确定且实际执行的 **372/372** 份全部正常返回，03/04 同输入输出逐位一致，零崩溃、零超时。同输入跨阶段一致不等于独立公式验证。
- **真机速度（SG2044）：** 全量普查中，每阶段 345 个去重调用的内核耗时中位约 **0.53 ms**；冷启动专项的 7 个算子、14 个阶段中，隔离执行子进程墙钟中位 **1.14 s**（含加载、调用和结果比对）。
- **Python 对象解释器预检（同一批 520 份正式快照）：**
  - **03 / 04 · MLIR**：`519 / 520`（**99.8%**，仅余 1 份多 `func.func` 入口限制），官方结构校验 `520 / 520` 通过；
  - **02 · TIR**：`346 / 520`（**66.5%**）；
  - **02 + 03 + 04 全链**：`345 / 520`（**66.3%**）。
- **回归测试：** SG2044 真实 TVM / MLIR 对象全套 `pytest` **445 通过 / 3 预期跳过 / 0 失败**（另 90 个子测试通过）。Phase 3 的 19 项端到端回归零退化，6 项注入反例全检出。
- **核心支持范围：**
  - **标量与位运算**：浮点数学函数（`erf / log2 / log1p / sin / cos / pow / fma / frcp` 等）、整数位运算/移位/`clz`/`popcount`、`bitcast`、`fptosi / fptoui`；
  - **TileOp 与归约**：`fill`、`async/tma_copy`、`gemm / gemm_py / wgmma_gemm`、8 种 `tl.tileop.reduce`、`cumsum`、`linalg.matmul` 及转置变体；
  - **视图、布局与有界指针**：`memref.reinterpret_cast`、`tl.local_var_init`、安全连续行主序 `layout_map`、受控 `address_of` 与 `tvm_access_ptr`；
  - **控制流与受控外部调用**：`scf.while` + `scf.condition`、串行 `break_loop`、`tvm_tuple`、受控 `call_extern`（`__fdividef / __float2half_rz`）；
  - **受控线程协作重放**：单线程及顶层一致分相 `tvm_storage_sync`、受控静态完整 Warp Shuffle（`shfl_* / tvm_warp_shuffle*`）串行重放。
- **主动保留的拒绝红线（显式返回退出码 `4`，不做猜测性模拟）：** 条件分支内不可证明一致到达的同步与 shuffle、多线程原子操作、`local.fragment`、复杂 swizzle 布局、未建模裸指针逃逸以及多入口 MLIR 模块。

---

## MCP 服务接入与 Agent Skill

本包使用 Python 标准库实现了零外部依赖的 MCP `stdio` 服务（`tir-mlir-mcp` / `python -m tir_mlir_checker.mcp_server`，支持 `2024-11-05` 与 `2025-03-26` 协议），无需常驻守护进程，客户端连接时按需启动、关闭 `stdin` 后自动退出。

配套工作流规范见：**[skills/tir-mlir-check/SKILL.md](skills/tir-mlir-check/SKILL.md)**（可直接安装或引用到 Agent 中，规范化编排适配、检查、溯源和三段式报告）。

### 暴露的 4 个 MCP 工具

| 工具名称 | 用途 | 核心输入 |
| --- | --- | --- |
| `run_operator` | 编译导出五阶段；可对照 03、04 和完整编译产物的真机输出 | `adapter`、`execution_mode`、`out_dir`、`operator_name`、`static_only` 等 |
| `check_trace` | 校验已有 Trace；可选择 IR 模拟、独立编译 03/04 后真机执行，或真机发现差异后回放 IR | `trace_dir`、`execution_mode`、`case`、`dynamic`、`tir_backend`、`mlir_backend` 等 |
| `show_ir` | 校验 manifest 指纹后按阶段（`00`–`04`）和行号返回原始 IR 片段 | `trace_dir`、`stage`、`start`、`end` |
| `export_trace` | 在兼容 TileLang RISC-V 环境中真实编译适配器，导出五阶段快照 | `adapter`、`out_dir`、`timeout` |

> **响应约定：** 工具响应同时在 `content[0].text`（JSON 文本）和 `structuredContent` 返回完整结构化字段；退出码 `0`（完成）、`1`（检出数值差异）、`4`（能力不支持）均属于正常检查结论（`isError: false`），仅 `2`（输入错误）或 `3`（工具异常/超时）标为 `isError: true`。工具执行期间 `sys.stdout` 自动重定向至 `sys.stderr`，确保 MCP 协议流零杂讯污染。

### 客户端接入配置样例

**方式一：本机通过 SSH 按需远程拉起服务器 MCP（推荐）**

在 SG2044 部署目录中，将可执行的 [run-tir-mlir-mcp.sh](scripts/run-tir-mlir-mcp.sh) 与 `tir_mlir_checker/` 放在同一级。脚本加载 `$HOME/sg2044-tilelang-riscv/checker/env.sh` 中既有的 TileLang、TVM 和 Buddy LLVM 环境，默认使用 `tvm/official`、该环境的 Python 和 `mlir-opt`，真机编译使用 Clang `-O0`，产物默认写入部署目录下的 `runs/`。两种接入方式共用这份脚本。

在本机先配置可非交互认证且已核验主机密钥的 SSH 别名，用实际别名替换 `<sg2044-host>`：

```json
{
  "mcpServers": {
    "tir-mlir-checker": {
      "command": "ssh",
      "args": ["-T", "<sg2044-host>", "/path/to/tir-mlir-checker-deploy/run-tir-mlir-mcp.sh"]
    }
  }
}
```

**方式二：Agent 在 SG2044 本机直接启动**

```json
{
  "mcpServers": {
    "tir-mlir-checker": {
      "command": "/path/to/tir-mlir-checker-deploy/run-tir-mlir-mcp.sh",
      "args": []
    }
  }
}
```

> 两种接入方式的 `trace_dir`、`adapter`、`case` 和产物路径都在 SG2044 上。省略 `out_dir` 时服务会在 `TIR_MLIR_DEFAULT_OUT_ROOT` 下分配新目录；显式工具入参优先于后端和工具链环境默认值。

---

## 快速上手：5 分钟跑通 Where 示例

### 安装与运行（本机轻量模式）

需要 Python 3.10+，在本仓库根目录执行（纯静态与 MCP 协议仅依赖标准库；动态数值模拟需安装 `execution` 可选依赖）：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[execution]'
tir-mlir-check --version

# 使用仓库内置的真实五阶段 IR 和独立 NumPy 参考；每次输出到新目录
where_run="$(mktemp -d "${TMPDIR:-/tmp}/where-check.XXXXXX")"
tir-mlir-check check --trace tests/fixtures/traces/十算子-2026-11-11/Where \
  --operator Where --dynamic --case tests/adapters/where_case.py \
  --out "$where_run/normal"

# 回查参与条件判断的原始 MLIR 行号
tir-mlir-check show --trace tests/fixtures/traces/十算子-2026-11-11/Where \
  --stage 03 --start 160 --end 174
```

打开 `$where_run/normal/Where 自动检查记录.md` 查看三段式摘要，完整数组、IR 与诊断信息保存在同目录 `Where 检查证据.zip`。

### 正常算子 vs 条件反转 Bug 对比效果

`Where` 计算 `out = np.where(cond != 0, x, y)`（`cond: uint8[2048]`、`x/y: float32[2048]`，9 组用例）：

- **正常版**：9 组输入 × 5 阶段共 **45/45 次逐位一致**，最大有限误差 `0`（退出码 `0`）。
- **注入条件反转 Bug 版**：仅将临时副本 `03_mlir_linalg.mlir` 第 167 行 `arith.cmpi ne` 改为 `eq` 并更新 manifest 指纹。官方结构校验依然通过，但 Checker 精确检出 Stage 03 全部 `9/9` 组失败（退出码 `1`，其余 4 阶段 `36/36` 通过）：
  - 诊断：`03_mlir_linalg.mlir:226: error: 实际输出与独立参考不一致 [NUM-OUTPUT-DIFFERENCE; mismatch]`；
  - 首个反例：`zero` 用例 `out[0]` 实际 `0.25`，参考 `-4096.5`；
  - Agent 调用 `show` 沿第 226 行写回值回溯到第 167 行即可定位条件反转根因。

---

## CLI 速查与运行模式

### 核心命令

| 命令 | 输入与用途 |
| --- | --- |
| `export --adapter ... --out ...` | 在兼容 TileLang RISC-V 环境中真实编译并截取五阶段快照与对象 JSON |
| `run --adapter ... --operator ... --out ...` | `export → check`，默认包含 IR 动态对照；`--static-only` 仅静态检查；`--execution-mode native\|hybrid` 运行 RV64 |
| `check --trace ...` | `--dynamic --case ...` 启用 IR 数值模拟与有限符号检查；`--execution-mode native\|hybrid --case ...` 从 03/04 各自编译并在真机验证 |
| `show --trace ... --stage 03 --start 60 --end 85` | 校验输入完整性后返回原始 IR 片段、指纹与行号 |

命令不在 `PATH` 时可用 `python -m tir_mlir_checker`；Python API 为 `tir_mlir_checker.check()`。常用参数包括 `--operator`、`--out`、`--tir-backend ast|tvm`、`--mlir-backend text|official`、`--mlir-opt`、`--ir-python`、`--seed`、`--timeout`（`export/run` 默认 600s，`check` 默认 120s，范围 1–3600s）、`--max-steps`（默认 2,000,000）及 `--translation`。

### 轻量模式与官方增强模式

| 模式 | 结构解析与验证 | 数值模拟 |
| --- | --- | --- |
| **轻量模式（默认 `ast/text`）** | TIR 用 Python AST，MLIR 用受限文本解析；静态检查零外部依赖 | 内置 Python 解释器（NumPy / ml_dtypes） |
| **官方增强模式（`tvm/official`）** | `tvm`：`ir.load_json` / TVMScript + `verify_ssa/verify_well_formed`；`official`：`Module.parse/verify()`；`--mlir-opt` 独立校验 03/04 | 直接解释真实 TIR 对象节点与 MLIR SSA/Attributes/Regions；**版本或依赖不兼容时不静默回退** |

官方增强模式示例：

```bash
tir-mlir-check check --trace /path/to/trace --operator Where \
  --tir-backend tvm --mlir-backend official \
  --mlir-opt /path/to/mlir-opt --ir-python /path/to/compatible/python \
  --dynamic --case /path/to/adapter.py --out /tmp/where-official-001
```

### 选择 `execution_mode`

| 模式 | 行为 | 适用场景 |
| --- | --- | --- |
| `ir`（默认） | 用 TIR/MLIR 解释器检查已有快照；`check` / `check_trace` 可指定 `dynamic` 与 `case` | 在任意具备 Python 依赖的本机离线检查已有快照，或显式追踪 IR 语义 |
| `native` | 03 与 04 独立编译，在隔离进程里运行同一组用例；`run` / `run_operator` 另记录完整编译产物 `final_native` | SG2044 批量真机筛查 |
| `hybrid` | 先跑真机；全通过时跳过 IR 数值模拟；真机返回 `1` 时自动用解释器回放首个反例，并提供行号证据 | 两种 SG2044 MCP 接入方式的首选 |

真机编译与执行，以及本项目的 TileLang RISC-V 编译导出，需在配置好工具链的 RISC-V Linux 主机运行。已有快照的 `ir`（轻量后端）和 `show` 可在本机离线使用。官方结构验证可与真机证据分别记录。

### SG2044 真机执行

在 SG2044 加载匹配的 TileLang、MLIR Python 和 RISC-V 工具链后，从 Checker 目录运行：

```bash
run="$(mktemp -d)"
python -m tir_mlir_checker run --execution-mode native \
  --adapter "$PWD/tests/adapters/native_add_one.py" --out "$run/result" \
  --tir-backend tvm --mlir-backend official

# 已有 Trace：分别编译 03 和 04，无需 make_kernel()
python -m tir_mlir_checker check --execution-mode hybrid \
  --trace /path/to/trace --case /path/to/case.py --out "$run/check" \
  --tir-backend tvm --mlir-backend official
```

连接运行此版本的 SG2044 MCP 服务时，可发送同等请求（适配文件为服务端路径）：

```json
{
  "name": "run_operator",
  "arguments": {
    "adapter": "/path/to/deployed/checker/tests/adapters/native_add_one.py",
    "execution_mode": "hybrid"
  }
}
```

两条命令都默认使用 `ir`。选择 `native` 时，先核对清单 SHA-256，再分别把原始 03/04 降级成 `stage03_native.so` / `stage04_native.so`；03 只先展开 Linalg，没有执行 03→04 的 `canonicalize/cse`。两个子进程使用同一份冻结的测试输入，并在 `native_execution.stages` 单列结果；`run` 还保留 TileLang 完整产物的 `final_native`。每份结果包含编译命令、耗时、ELF SHA-256、逐元素统计和首个差异。可以用 `--mlir-opt`、`--mlir-translate`、`--clang`、`--llvm-root` 显式配置，或设置同名的 `TIR_MLIR_*` 环境变量；默认从 `mlir-opt` 同目录推导编译器、在工具链根目录的 `lib/` 查找运行库。

选择 `hybrid` 时，只有真机检出数值差异才回放 IR。真机仍跑所有用例，IR 只回放最早失败阶段的首个反例；结果和行号在 `ir_check`，并标注回放用例与快照是否绑定。官方结构验证单列在 `official_verification`。单纯的真机终值对照定位到检查边界，不证明写覆盖，也不能单独给出根因行。真机进程超时或因信号退出返回 `3`；缺少所需工具或目标不是 riscv64 Linux 返回 `4`，不回退 QEMU 或解释器。

03/04 支持单入口、零返回值、连续的 ranked MemRef 与受支持的标量混合参数；动态形状与 stride 须能用 manifest 绑定的 00 TIR 对象核验。完整编译产物入口目前只接受静态连续 MemRef。CLI 与 MCP 只应处理可信 Trace 和 Python 适配文件；进程隔离用于处理崩溃和控制超时。

### 退出码与交付产物

| 退出码 | 含义 | 主要产出物 |
| --- | --- | --- |
| `0` | 请求完成（仍须结合 `dynamic_status` 与 `semantic_conclusion` 读取结论） | 五阶段 IR、`*_object.json`、`manifest.json`（`export/run` 产生） |
| `1` | 检查发现具体数值差异（`mismatch`） | `<算子名称> 自动检查记录.md`（Python 自动生成三段式记录） |
| `2` | 输入错误（缺失文件、指纹不匹配或非法参数） | `<算子名称> 检查证据.zip`（含 `result.json`、`facts.json`、`diagnostics.txt`、数组与证据） |
| `3` | 工具错误或执行超时 | stdout JSON（返回 `tool_status`、`artifacts` 与摘要） |
| `4` | 遇到显式不支持的操作或超出当前安全契约 | `<算子名称> 单算子完整检查报告.md`（由 Agent 复核并补充根因后另写） |

---

<details>
<summary>支持范围与证据严谨性细节说明</summary>

1. **证据分别报告：** 官方结构验证、解释器预检准入、IR 有限用例模拟、Agent 翻译补执行与机器码实测各有独立结论；`03_native`、`04_native`、`final_native` 也须分别记录。`agent_translation` 不会覆盖或升级主退出码。
2. **指纹与行号：** SHA-256 绑定文件与对象打印一致性；当 TIR `original_span` 或 MLIR `loc` 指向 DSL 源码而非 Trace 行号时保留节点路径，不混淆两者。
3. **数值与舍入契约：** 标量运算、归约次序与低精度转换保留原位宽与语义；`f32↔bf16/f16` 默认 RNE；`--seed` 默认 `0`，不可为求通过而放宽容差、忽略未知操作或跳过屏障/同步。
4. **安全边界：** `case`、`TVMScript` 与 `--translation` 在隔离子进程运行普通 Python，仅应用于可信输入。

</details>
