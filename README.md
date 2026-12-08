# TileLang TIR → MLIR Checker

面向 **TileLang RISC-V（RV64 Linux）** 编译链路的纯本地数值校验与故障定位 CLI 工具。

它能够真实导出 TileLang 编译过程中的**五阶段 IR Trace（`00`–`04`）**，调用官方前端做结构校验，在 RV64 Linux 真机上独立编译并执行 `03`、`04` 及最终产物 `final_native`，对照独立参考输出与 `MutaKernel_v2` 压力用例捕获静默误编译，并在发现数值差异或崩溃时通过 **`diagnose`** 自动完成阶段定界、Pass 前缀二分与反向 SSA 切片，再配合 **`show`** 回查原始 IR 行号。

---

## 核心工作流

```mermaid
flowchart LR
    A["TileLang Kernel\n(adapter.py)"] -->|export / run| B["五阶段 Trace\n(00~02 TIR · 03~04 MLIR)"]
    B -->|check| C["结构校验\n(TVM / MLIR / mlir-opt)"]
    B -->|check --case / run| D["RV64 真机隔离执行\n(03_native · 04_native · final_native)"]
    E["压力用例 / 冻结包\n(MutaKernel_v2 · 独立参考)"] --> D
    D -->|退出码 0| F["Markdown 报告 + 证据 ZIP"]
    D -->|退出码 1 / 崩溃| G["diagnose 定位\n(阶段定界 → Pass 二分 → SSA 切片)"]
    G --> H["show 回查原始 IR 行号"]
```

### 五阶段 Trace 定义

| 阶段 | 名称 | 说明 |
| :---: | :--- | :--- |
| `00` | 初始 TIR | `LowerAndLegalize` 前的初始 TIR 快照 |
| `01` | 合法化 TIR | `LowerAndLegalize` 后的 TIR 快照 |
| `02` | 优化后 TIR | `OptimizeForTarget` 后的最终 TIR 快照 |
| `03` | 初始 MLIR | RISC-V 代码生成产出的结构化 MLIR（Linalg） |
| `04` | 降级后 MLIR | 经过 MLIR Pass 流水线降级后的 MLIR |

---

## 环境要求与安装

- **Python**：`>= 3.10`。
- **完整导出与真机执行**（`export`、`run`、`check --case`、`diagnose`）：需要本机 **RV64 Linux** 及匹配的 TileLang / TVM 与 Buddy LLVM 工具链（`mlir-opt`、`mlir-translate`、`clang`）。
- **离线检查与 IR 回查**（不带 `--case` 的静态 `check`、`show`）：可在任意平台离线运行；显式启用 `--tir-backend tvm` 或 `--mlir-backend official` 时，本机需具备对应官方 Python 绑定。
- **压力用例生成**：`generate_stress_cases()` 与 `tools/mutakernel_casegen.py` 依赖 CPU PyTorch 与仓库子模块 `third_party/MutaKernel_v2`；执行冻结包时**不加载 PyTorch 或 MutaKernel_v2**。

> 请求的后端或工具链不可用时工具会明确报错，不会静默切换或回退执行路径。

```sh
git clone https://github.com/wyleeyuan/tilelang-tir-mlir-checker.git
cd tilelang-tir-mlir-checker
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init third_party/MutaKernel_v2
python -m pip install -e '.[execution]'
```

---

## 快速开始

### 1. 一条龙真机冒烟（`run`）

直接运行仓库内置的最小固定形状算子适配器 `tests/adapters/native_add_one.py`：

```sh
tir-mlir-check run \
  --adapter tests/adapters/native_add_one.py \
  --out /tmp/smoke-add-one
```

### 2. 对已有 Trace 做官方结构校验与真机对照（`check`）

```sh
tir-mlir-check check \
  --trace ./trace \
  --case ./reference_cases.py \
  --out ./check-result \
  --tir-backend tvm \
  --mlir-backend official \
  --mlir-opt /path/to/bin/mlir-opt
```

### 3. 发现差异后定位 Pass 并回查 IR（`diagnose` + `show`）

```sh
tir-mlir-check diagnose \
  --trace ./trace \
  --case ./reference_cases.py \
  --out ./diag-result

tir-mlir-check show --trace ./trace --stage 03 --start 62 --end 68
```

---

## CLI 命令与退出码

标准输出统一为单行 JSON，检查结果同时生成 Markdown 报告与证据 ZIP（包含 Trace、原始诊断及原生执行记录）。

| 命令 | 用途 | 常用写法 |
| :--- | :--- | :--- |
| `export` | 执行真实编译，保存 `00`–`04` 原始文本及 `manifest.json` | `tir-mlir-check export --adapter A.py --out TRACE` |
| `run` | 导出并校验 `03_native`、`04_native` 与 `final_native`（加 `--static-only` 仅导出与静态检查） | `tir-mlir-check run --adapter A.py --out RUN` |
| `check` | 检查已有 Trace；传入 `--case` 时独立编译执行 `03`/`04`，省略时仅做静态与官方结构校验 | `tir-mlir-check check --trace TRACE [--case CASE.py] [--out REPORT]` |
| `diagnose` | 对真机反例执行阶段定界、`03→04` Pass 前缀二分及反向 SSA 切片 | `tir-mlir-check diagnose --trace TRACE --case CASE.py --out DIAG_DIR` |
| `show` | 读取当前阶段文件，返回带行号的闭区间原文 | `tir-mlir-check show --trace TRACE --stage 03 --start 62 --end 68` |

### 常用可选参数

- **执行控制**：`--operator NAME`、`--seed N`、`--timeout SECONDS`（1–3600）
- **官方校验后端**：`--tir-backend {ast,tvm}`、`--mlir-backend {text,official}`、`--tir-python PY`、`--ir-python PY`
- **原生工具链路径**：`--mlir-opt BIN`、`--mlir-translate BIN`、`--clang BIN`、`--llvm-root DIR`
- **opt 接口**：`--opt-backend {mlir,buddy}`、`--buddy-opt BIN`、`--buddy-root DIR`
- **自定义诊断 Pass 列表**：`diagnose` 支持 `--passes "pass1,pass2,..."`

#### opt 接口：官方 `mlir-opt` / buddy-mlir `buddy-opt`

`03→04` 与 `diagnose` 的前缀二分都通过同一个 MLIR Pass 管理器执行。默认
（`--opt-backend mlir`，也可设 `TIR_MLIR_OPT_BACKEND=mlir`）使用 `--mlir-opt`
或 `$TIR_MLIR_LLVM_ROOT/bin/mlir-opt`；`--opt-backend buddy` 改用 buddy-mlir
构建树里的 `buddy-opt`：

```sh
tir-mlir-check check \
  --trace ./trace --case ./reference_cases.py --out ./check-result \
  --opt-backend buddy \
  --buddy-opt /path/to/buddy-mlir/build/bin/buddy-opt \
  --llvm-root /path/to/buddy-mlir/llvm/build
```

- `--buddy-opt` 优先；其次 `$TIR_MLIR_BUDDY_OPT`；再次 `--buddy-root/bin/buddy-opt`；
  再尝试与 `$TIR_MLIR_LLVM_ROOT`（`<buddy-mlir>/llvm/build`）并列的
  `<buddy-mlir>/build/bin/buddy-opt`；最后回落到 `PATH` 中的 `buddy-opt`。
- `buddy-opt` 只替换 opt 驱动；`mlir-translate`、`clang`、`llc` 与运行库仍从
  `--llvm-root` / `$TIR_MLIR_LLVM_ROOT` 解析，避免混用两套 LLVM 构建。
- 实际使用的后端与二进制路径写入 `native.json` 的 `toolchain.opt_backend` /
  `toolchain.mlir-opt`，并进入 `diagnose` 的 `tools` 证据。

完整选项请执行 `tir-mlir-check <subcommand> --help`。

### 退出码约定

| 退出码 | 含义 |
| :---: | :--- |
| `0` | 请求的检查全部完成且无差异 |
| `1` | 检出数值差异（含 `diagnose` 检出差异但无法归因到单一 Pass） |
| `2` | 输入错误（如参数非法、文件缺失、非 C 连续数组） |
| `3` | 验证或工具故障（含崩溃与超时） |
| `4` | 超出当前支持契约（如未支持的 dtype、缺少 `ml_dtypes`、未绑定动态符号） |

---

## 编写算子适配器（`adapter.py`）

适配器是本地 Python 文件：`export` 需要 `compile_options` 与 `make_kernel()`；`check --case` / `diagnose` 需要 `make_cases(seed)`；`run` 共用同一份适配器提供全部入口。

### 最小示例

```python
import numpy as np
from tir_mlir_checker.cases import TestCase

compile_options = {"target": "riscv", "out_idx": [1]}


def make_kernel():
    import tilelang.language as T

    @T.prim_func
    def add_one(x: T.Tensor((16,), "float32"), out: T.Tensor((16,), "float32")):
        with T.Kernel(1, threads=1):
            for i in T.serial(16):
                out[i] = x[i] + T.float32(1)

    return add_one


def make_cases(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(-2048, 2048, size=16).astype(np.float32) / np.float32(8)
    return [TestCase("seeded", (x, np.empty_like(x)), (1,), (x + np.float32(1),))]
```

### 结合 `generate_stress_cases()` 自动生成压力用例

仓库内置的 `third_party/MutaKernel_v2` 子模块**无需单独 `pip install`**，初始化后即可开箱使用，支持 **2 种调用方式**：

1. **新算子推荐方式**：在 `adapter.py` 的 `make_cases(seed)` 中直接调用 `generate_stress_cases(..., policies="auto")`，自动调用子模块的 8 种浮点边界策略（`relop_boundary_hit`、`denormals`、`near_overflow`、`boundary_last_element`、`reduction_adversarial`、`alternating_sign`、`sparse`、`near_epsilon`），并为整数/布尔输入槽自动补充 `0`/`1`/`-1`/`128` 与交替掩码边界；
2. **离线冻结包方式**：通过命令行运行 `tools/mutakernel_casegen.py` 预先生成静态冻结包（见下一节）。

自定义算子无需修改生成器，只需在 `make_cases(seed)` 中提供**独立参考函数**（不限定纯 NumPy，可用 NumPy、CPU PyTorch、SciPy 或复用上游测试参考，只要不经过被测 TileLang RISC-V 编译链、最终返回 NumPy 数组即可）：

```python
import numpy as np
from tir_mlir_checker.cases import Comparison
from tir_mlir_checker.stress import generate_stress_cases


def make_cases(seed):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=32).astype(np.float32)
    meta = {}

    return generate_stress_cases(
        base_inputs=(x0,),
        reference=lambda a: np.square(a),
        seed=seed,
        policies="auto",          # 自动调用 third_party/MutaKernel_v2 的 8 种浮点策略及整数/布尔边界
        mutable_slots=(0,),       # 可选：限定允许变异的输入槽位
        # domain_fn=...,          # 可选：约束除法/索引等受限定义域
        max_cases=16,             # 允许范围 1..32
        metadata=meta,            # 可选：记录因参考结果非有限而被拒绝的候选样本
        comparison=Comparison(mode="tolerance", rtol=1e-5, atol=1e-5),
    )
```

> **约定说明**：`base_inputs` 仅传入只读输入张量，`generate_stress_cases()` 会自动在每个 `TestCase` 末尾追加零初始化输出缓冲并设置对应的 `outputs` 下标；缺少 PyTorch 或未初始化 `third_party/MutaKernel_v2` 时会直接报错。
>
> **独立参考的编写与 Agent 协作**：新算子的参考函数除手写或复用上游测试外，也可由 Agent 依据算子的**数学定义/规格**独立起草，经人工快速核对公式口径后再投入验证（避免机械照抄被测 Kernel 的逐行实现，防止将源码自身的错误带入参考答案）。

---

## 离线冻结压力用例（`MutaKernel_v2`）

**冻结包（Frozen Bundle）**是将压力用例的**输入数组**与**独立参考答案**预先一次性计算并固化为静态文件（`cases.npz` + `cases.json` + 4 行 `adapter.py`）的目录：

- **免重复生成、执行零 PyTorch**：`MutaKernel_v2` 生成压力用例需加载 PyTorch；固化为冻结包后，后续反复执行 `check` / `diagnose` 仅通过纯 NumPy 读取静态数据，不再重新生成输入，也不加载 PyTorch。
- **跨阶段、跨轮次逐 bit 一致**：`03`、`04` 及 Pass 二分复跑读取的始终是逐 bit 相同的同一份输入与参考答案，保证问题稳定复现。
- **单机/跨机通用**：默认可直接在 SG2044 本机用 CPU PyTorch 生成冻结包并同机执行；若目标板未安装 PyTorch，也可在个人主机（Mac/x86）生成后将冻结包与 Trace 拷贝上板直接运行。

内置生成器 `tools/mutakernel_casegen.py` 支持已审核入口签名的 `Where`、`MatmulF32`、`Sum`（不会为任意未知 Trace 推测参考公式）：

```sh
# 1. 生成冻结包（--mutakernel-root 优先于环境变量；省略时使用 third_party/MutaKernel_v2）
python tools/mutakernel_casegen.py \
  --operator Where \
  --trace tests/fixtures/official_tir/where \
  --seed 20261127 \
  --out /tmp/where-frozen

# 2. 使用冻结包自带的 adapter.py 执行真机校验（不加载 PyTorch 或 MutaKernel_v2）
tir-mlir-check check \
  --trace /path/to/where-trace \
  --case /tmp/where-frozen/adapter.py \
  --out /tmp/check-result \
  --tir-backend tvm \
  --mlir-backend official \
  --mlir-opt /path/to/bin/mlir-opt
```

对于自定义算子，若需要将压力生成与真机执行进程彻底解耦，可先调用 `save_frozen_cases()` 导出冻结包，再使用生成的 `adapter.py` 执行。

### 冻结包格式 v1 契约

- 目录由 `cases.json`、`cases.npz` 与 `adapter.py` 组成；JSON 记录来源、种子、策略、参数、输出槽和比较规则；加载禁用 `pickle`，执行时传入的 `--seed` 不会重生成已冻结输入。
- 加载器仅依赖标准库、NumPy 及恢复低精度位型所需的 `ml_dtypes`（BF16 与 FP8 分别以 `uint16` 与 `uint8` 保存原始位型）。
- 规模上限：每包最多 `32` 条用例、总缓冲不超过 `64 MiB`、单数组不超过 `1,000,000` 个元素；拒绝非 C 连续输入。
- 数值域控制：生成器仅变异只读输入槽并逐条重算独立参考（内置算子默认采用 NumPy 实现）；`near_overflow` 探针取正幅度并对 `MatmulF32`、`Sum` 分别按 $2^{-5}$、$2^{-6}$ 缩放；消去探针保留符号，并使用 `1/32` 网格控制归约顺序的舍入影响。

---

## 真机反例定位（`diagnose`）与三段归因

当 `run` 或 `check` 检出数值差异（退出码 `1`）或内核运行崩溃时，首先根据三路真机结果切分责任区间：

| 真机现象 | 问题区间 | 处置方式 |
| :--- | :--- | :--- |
| **`03_native` 已失败** | **`00→02→03`**（TIR→MLIR 降级、Kernel 源码或参考公式） | 运行 `diagnose`，**跳过 Pass 二分**，直接对 `03` 执行静态反向 SSA 切片 |
| **`03_native` 通过，`04_native` 失败** | **`03→04` MLIR Pass 流水线** | 运行 `diagnose`，对 `mlir-opt` Pass 序列执行 **$O(\log N)$ 前缀二分** |
| **`03`/`04` 均通过，仅 `final_native` 失败** | **`04→final` 上游后端编译或打包链路** | 排查 `run` 产出的 `final_native_report`（`diagnose` 仅覆盖 `03`/`04`） |

针对前两种情况运行 `tir-mlir-check diagnose --trace TRACE --case CASE.py --out NEW_DIR`，工具会先单独冻结**首个失败用例**（`counterexample/adapter.py`），再执行定位并输出 `diagnosis.json` 与 `diagnosis.md`：

### 1. Pass 前缀二分（`03` 通过、`04` 失败）

- **机制说明**：从 `03` 到 `04` 由 `mlir-opt` 依次执行一组改写 Pass（默认 5 步：`canonicalize, cse, func.func(convert-linalg-to-loops), canonicalize, cse`，可通过 `--passes` 自定义）。前缀二分每次从 `03` 出发仅施加**前 $k$ 个 Pass**，独立编译为 `.so` 并用该条最小反例在真机上复跑，通过 $O(\log N)$ 折半查找锁定首个引入数值偏差或崩溃的 Pass。
- **执行步骤**：先校验两端点（前缀 `0` 须通过、全 Pass 须复现同一故障，否则返回 `inconclusive` 而不强行归因）→ 对 `[0, N]` 折半收缩区间 → 锁定相邻“通过→失败”跃迁 Pass，输出 `before_pass.mlir`、`after_pass.mlir` 与最小差异补丁 `pass_diff.patch`。
- **确定性保障**：调用 `mlir-opt` 时强制启用 `--mlir-disable-threading`；判定“同一反例”按 `(用例名, 输出参数下标, 元素坐标)` 三元组比对，避免后续 Pass 改写错误数值导致二分中断。

### 2. 静态反向 SSA 切片（`03` 失败，或辅助分析 `after_pass.mlir`）

- **机制说明**：MLIR 采用 **SSA（Static Single Assignment，静态单赋值）** 形式，每个 `%变量` 全文件仅赋值一次；**反向切片**从出错终点（向失败输出参数写入的指令）出发，沿 `%变量` 定义链、外层控制流（`scf.if`/循环）及临时内存的 `store/load` 反向回溯，滤除与目标输出无关的指令，收敛出最小候选指令集：
  ```mlir
  L50: %23 = memref.load %cond[%i]   // ③ 追到条件读取
  L51: %24 = arith.cmpi eq, %23, 0   // ② 追到条件比较（候选嫌疑行）
  L52: %25 = scf.if %24 { ... }      // ① 追到分支选择
  L80: memref.store %25, %out[%i]    // 起点：出错输出写回
  ```
- **输出结果**：按原始行号列出候选 OP（覆盖 `memref.store`、`affine.store`、`memref.atomic_rmw` 等），对常见 OP 附带 `codegen_riscv.cc` 候选降级规则行号提示，并在报告末尾生成可直接执行的 `tir-mlir-check show` 命令用于核对原始 IR 上下文。

### 3. `final_native` 单独失败时的排查

`04_native` 由 Checker 从 `04` 快照独立编译调用，而 `final_native` 是 `tilelang.compile()` 完整后端（`libgen.py` + `wrapper.py`）直接生成的最终 `.so`。当 `03`/`04` 均通过唯独 `final_native` 失败时，可对照 `run` 保存的两份 `.so` 与 `final_native_report`，重点核查上游编译/链接参数差异、Host Wrapper 传参/打包（如 `out_idx`、低精度布局）或使用 `objdump` 对比反汇编。

> **诊断边界**：Pass 结论仅覆盖当前反例及实测相邻前缀（假定前缀结果单调，不扫描其他跃迁）；反向切片为静态保守候选，最终根因须结合 `show` 由人工或 Agent 读原文确认。

---

## 验证边界、比对模式与 Agent 协作

- **数值比对模式**：支持 `bitwise`（原始字节逐 bit 精确一致，适用于 `Where`、整数/位运算、逻辑比较与搬运类算子）与 `tolerance`（`|actual - expected| <= atol + rtol * |expected|`，适用于矩阵乘、归约、`Softmax` 与超越函数等存在浮点累加顺序差异的算子）。
- **独立降级与子进程隔离**：`03` 和 `04` 从各自快照独立降级编译（`03` 不重跑 `03→04` 优化），两阶段在隔离子进程中运行，预填只写输出哨兵（普通输出 `0xA5`、布尔输出双哨兵 `0x00`/`0x01`）防止漏写假通过；真机执行拒绝非空 `LD_PRELOAD`，且 `<llvm_root>/lib` 下须具备 `libmlir_c_runner_utils.so` 与 `libmlir_runner_utils.so`。
- **Clang 优化级别**：默认 `-O2`（与上游一致）；可通过环境变量 `TILELANG_RISCV_CLANG_OPT_LEVEL=0` 指定 `-O0`，原生结果记录实际生效级别。
- **就地编辑与目录复用**：可直接编辑本地阶段 IR 后重跑 `check`、`diagnose` 或 `show`，`manifest.json` 仅作可选元数据，无需刷新旧指纹；`--out` 可复用本工具创建的标记目录，拒绝覆盖未标记的非空目录（请勿与输入 Trace 重叠或包含适配器）。
- **Checker 与 Agent 分工**：Checker 为纯确定性取证工具（负责编译、隔离执行、三段归因、Pass 二分与切片）；Agent 可按 `skills/tir-mlir-check/SKILL.md` 协助起草独立参考（人工核对）、编排 CLI 命令、调用 `show` 精读嫌疑 IR 语义并追查编译器源码。
- **证据口径**：结构校验通过不能推出语义等价；数值通过仅覆盖已运行用例；`check` 的官方 TIR 子进程仅加载匹配 Trace 的独立 TVM 与 TileLang C++ 类型注册，不初始化 TileLang Python（完整 `export` / `run` 的上游 TileLang 依赖另计）。

---

## 仓库结构

```text
.
├── tir_mlir_checker/       # 核心包（CLI、导出、官方前端、RV64 原生执行、压力生成与诊断）
├── tools/                  # 离线冻结压力用例生成器（mutakernel_casegen.py）
├── tests/                  # 单元测试、官方 IR 夹具与冒烟适配器（tests/adapters/native_add_one.py）
├── skills/tir-mlir-check/  # 配套操作 Skill（SKILL.md）
├── third_party/            # MutaKernel_v2 Git 子模块
└── pyproject.toml          # 包配置与 tir-mlir-check CLI 入口
```
