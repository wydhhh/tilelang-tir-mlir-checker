---
name: tir-mlir-check
description: 使用 tir-mlir-checker 的 MCP 或 CLI 检查 TileLang 的 TIR→MLIR 降级与优化。适用于导出五阶段快照、在 SG2044 上对照 RV64 真机结果、离线模拟已有 IR、沿原始 IR 溯源数值差异，以及撰写三段式单算子检查报告。
---

# TileLang TIR→MLIR 语义检查 Skill

## 核心原则与证据边界

严格区分以下五类证据，绝不混淆或替代：
1. **官方结构验证**（`tir_verification`、`mlir_python_verification`、`mlir_verification`）：仅证明 IR 语法、SSA 与注册方言约束合法，**不证明**跨阶段数值等价。
2. **解释器预检准入**（`support_inventory`）：仅证明操作子集位于当前已建模范围内，**不证明**具体用例计算正确。
3. **IR 解释器有限输入对照**（`semantic_conclusion=bounded_checks_passed`）：只覆盖已测用例、形状与解释器模型，不是机器码结果。真机触发的诊断回放另读 `ir_check`。
4. **Agent 翻译补执行**（`--translation`）：单列记录于 `agent_translation`，**绝不得覆盖或升级**底层原有的 `unsupported`（`4`）、`mismatch`（`1`）结论与主退出码。
5. **RV64 真机实测**（`native_execution.stages`）：分别记录由 03、04 独立编译的 `03_native`、`04_native`；`run_operator` 另有完整 TileLang 编译产物 `final_native`。区分编译加载成功、实际执行及与独立参考比较，同输入 03/04 一致不能代替独立参考。

严格红线：
- **禁止**在显式指定官方前端（`tvm` / `official` / `mlir_opt`）时静默回退到轻量 AST / 文本模式。
- 真机编译与导出需在配置好工具链的 RISC-V Linux 上运行。真机不支持时报告阻塞，不使用 QEMU 或将 IR 模拟冒充真机结果。
- **禁止**为获得退出码 `0` 而放宽比较容差、跳过未知操作，或绕过 `tvm_storage_sync` / Warp Shuffle / 指针边界校验。
- **禁止**伪造、篡改或覆盖原始五阶段 Trace 文件及 `manifest.json` 以掩盖报错。

---

## MCP 工具与退出码语义

连接 `tir-mlir-checker` MCP 服务时优先调用以下工具。SG2044 可由本机 Agent 用 `ssh -T` 启动，也可由服务器上的 Agent 直接启动；两种方式的输入和产物路径都指服务器文件系统。配置见 [README 接入样例](../../README.md#客户端接入配置样例)。

| MCP 工具 | 对应 CLI 命令 | 用途 |
| --- | --- | --- |
| `run_operator` | `tir-mlir-check run` | 用 `adapter` 编译导出五阶段，再按 `execution_mode` 检查；真机模式另保留 `final_native`。 |
| `check_trace` | `tir-mlir-check check` | 校验现有 Trace 指纹，按 `execution_mode` 选择 IR 模拟、03/04 真机执行或差异回放。 |
| `show_ir` | `tir-mlir-check show` | 校验文件指纹后，按阶段（`stage`: `"00"`–`"04"`）与行号区间（`start`、`end`）读取原始 IR 片段用于溯源。 |
| `export_trace` | `tir-mlir-check export` | 在兼容 TileLang RISC-V 环境中真实编译 `adapter`，导出五阶段 IR、TIR 对象 JSON 与 SHA-256 `manifest.json`。 |

### 退出码与 `isError` 解读

| `exit_code` | MCP `isError` | 含义与 Agent 必须采取的动作 |
| --- | --- | --- |
| `0` | `false` | 请求正常完成。按模式核对 `semantic_conclusion`、`official_verification` 和各真机阶段，或 `dynamic_status` 和 IR 证据，再下通过结论。 |
| `1` | `false` | **检出数值差异或契约违背**（如 `NUM-OUTPUT-DIFFERENCE`）。从表象写回行出发，使用 `show_ir` 逆向追溯至真正根因行。 |
| `4` | `false` | **遇到显式不支持的操作或超出安全契约**（如条件内并发同步、多线程原子、`local.fragment`）。如实报告阻塞项；仅在确定性串行语义明确时，按需补充 `--translation`。 |
| `2` | `true` | 输入错误（路径不存在、SHA-256 指纹失配、适配器非法或 `out_dir` 已存在）。修正输入与路径，始终使用全新 `out_dir`。 |
| `3` | `true` | 工具异常、后端崩溃或执行超时。排查 stderr、诊断信息与 `timeout`/`max_steps`，绝不可误判为数值通过。 |

---

## 标准四步检查流程

### 第一步：准备或核对适配器（`adapter.py`）
从零检查 TileLang 算子时，编写包含以下入口的适配器文件：
- `make_kernel()`：返回**未编译**的 `PrimFunc` 以及显式指定 `target` 与 `out_idx` 的 `compile_options`。**禁止在模块导入顶层执行编译。**
- `make_cases(seed)`：返回确定性的 `TestCase`（来自 `tir_mlir_checker.cases`），明确输入张量、`inouts`（存在原地写回时）、输出位置、比较策略（逐位 / 容差 / NaN / 有符号零）及**独立参考实现**（NumPy / PyTorch）。
  - 参考输出严禁由被测 IR 阶段计算得出。
  - 安全说明：适配器与 `--translation` 会在隔离子进程运行普通 Python 代码，仅应用于可信输入。

### 第二步：在全新输出目录执行导出与检查
- 新算子用 `run_operator(adapter=…)`；已有快照用 `check_trace(trace_dir=…, case=…)`。在 SG2044 上使用启动脚本配置的 `tvm/official` 和 `mlir-opt` 默认值，或显式指定。
- **SG2044 两种接入都优先 `execution_mode="hybrid"`**：先运行 03/04 真机对照；真机全过就跳过 IR 数值模拟。真机检出差异（`1`）时自动回放最早失败阶段的首个反例。批量只扫真机用 `"native"`；非 RISC-V 主机离线查已有快照用 `"ir"`（默认），选择 `ast/text`，数值检查时给 `dynamic: true` 和 `case`。`native/hybrid` 不传 `dynamic`、`semantic` 或 `translation`。
- **始终传入不存在的 `out_dir`**（或交由服务端自动分配），切勿覆盖历史证据。
- 先看 `structuredContent` 的 `exit_code`、`semantic_conclusion`、`diagnostics` 和 `artifacts`；按模式再读 `native_execution.stages`、`official_verification`、`ir_check` 或 IR 的 `dynamic_status` 与 `agent_diagnostics`。

### 第三步：使用 `show_ir` 诊断并溯源根因
1. **当 `exit_code == 1`（`mismatch`）时**：
   - 真机结果先看分阶段反例和 `attribution`，缩小至 03、03→04 或最终编译阶段。用 `hybrid` 的回放定位前，确认 `ir_check.native_replay_binding="matched"`；未确认或 IR 不支持时保留真机差异，注明未定位到具体行。
   - 提取失败阶段、规则 ID（如 `NUM-OUTPUT-DIFFERENCE`）、表象报错行（常为最终写回处的 `memref.store` / `BufferStore`）以及首个反例的下标与实测/参考值。
   - 调用 `show_ir` 查看表象行附近 IR，沿数据流在 `03_mlir_linalg` 中逆向追踪并与 `02_tir_optimized` 逐项对照（排查条件极性、下标与步长、局部缓冲初始化、类型转换与舍入顺序、归约轴与初值、访存保护及同步边界）。
   - 严格区分**表象行**（错误值写回处）与**根因行**（计算或判断逻辑真正偏离处，例如被反转的 `arith.cmpi` 谓词）。
2. **当 `exit_code == 4`（`unsupported`）时**：
   - 结合 `support_inventory`、`agent_diagnostics` 与 `diagnostics` 查明精确阻塞操作/注解与行号（必要时调用 `show_ir` 核对）。
   - 对并发同步、多线程原子、`local.fragment`、复杂 swizzle 布局或裸指针逃逸等红线不做猜测性模拟。若仅属语义明确的确定性串行缺口且用户需要有限用例补测，可编写绑定原阶段 `sha256` 与 `line_map` 的 `--translation` 补充模型，同时保留原始主结论与退出码不变。

### 第四步：交付三段式人类检查报告
保留 `artifacts` 中已生成的自动检查记录、证据包和真机 JSON/日志。另行撰写 `<算子名称> 单算子完整检查报告.md`，一级标题与文件名一致，按以下三节组织：

1. **`## 1. 检查结论`**：给出退出码、已查阶段和结果。分别写明官方结构校验、IR 模拟、03/04 真机、最终机器码和 Agent 翻译补测；未运行的项目标为未运行。
2. **`## 2. 怎么查的与测试范围`**：写明 `execution_mode`、张量/标量签名、输入集、参考来源、后端、比较策略，以及每类证据的实际通过数和分母。
3. **`## 3. 问题定位与 Agent 复核`**：按阶段、规则与位置去重归类问题，写明受影响用例、表象行与首个反例，给出 Agent 结合 `show_ir` 行号回溯的根因判断，以及 `uncertain`/`unsupported` 项的复核意见；原始日志与命令输出保存在证据压缩包中并清晰关联。
