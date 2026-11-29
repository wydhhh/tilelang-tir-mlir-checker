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
    E["压力用例 / 冻结包\n(MutaKernel_v2 · NumPy 参考)"] --> D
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
- **自定义诊断 Pass 列表**：`diagnose` 支持 `--passes "pass1,pass2,..."`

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

自定义算子无需编辑生成器，直接在 `make_cases(seed)` 中提供独立 NumPy 参考函数即可：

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
        policies="auto",          # 自动混合多种浮点压力策略及整数/布尔边界
        mutable_slots=(0,),       # 可选：限定允许变异的输入槽位
        # domain_fn=...,          # 可选：约束除法/索引等受限定义域
        max_cases=16,             # 允许范围 1..32
        metadata=meta,            # 可选：记录因参考结果非有限而被拒绝的候选样本
        comparison=Comparison(mode="tolerance", rtol=1e-5, atol=1e-5),
    )
```

> **约定说明**：`base_inputs` 仅传入只读输入张量，`generate_stress_cases()` 会自动在每个 `TestCase` 末尾追加零初始化输出缓冲并设置对应的 `outputs` 下标；缺少 PyTorch 或 `third_party/MutaKernel_v2` 依赖时会直接报错。

---

## 离线冻结压力用例（`MutaKernel_v2`）

默认可在 SG2044 本机用已有 CPU PyTorch 环境生成纯数据冻结包，再在同一台机器运行 `check`、`diagnose` 和 `show`；若目标板无 PyTorch，也可在其他主机生成后把冻结包与 Trace 一并拷上板。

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

对于自定义算子，若需要把压力生成与真机进程彻底隔开，可先调用 `save_frozen_cases()` 导出冻结包，再用生成的 `adapter.py` 执行。

### 冻结包格式 v1 契约

- 目录由 `cases.json`、`cases.npz` 与 `adapter.py` 组成；JSON 记录来源、种子、策略、参数、输出槽和比较规则；加载禁用 `pickle`，执行时传入的 `--seed` 不会重生成已冻结输入。
- 加载器仅使用标准库、NumPy，以及恢复低精度位型所需的 `ml_dtypes`（BF16 和 FP8 分别以 `uint16` 和 `uint8` 保存原始位型）。
- 规模上限：每包最多 `32` 条用例、合计不超过 `64 MiB`、单数组不超过 `1,000,000` 个元素；拒绝非 C 连续输入。
- 数值域控制：生成器只变异只读输入槽并逐条重算 NumPy 参考；`near_overflow` 探针取正幅度并对 `MatmulF32`、`Sum` 分别按 $2^{-5}$、$2^{-6}$ 缩放；消去探针另外保留符号，并使用 `1/32` 网格限制归约顺序的舍入影响。

---

## 真机反例定位（`diagnose`）

当真机检出数值差异或内核运行崩溃时，运行 `tir-mlir-check diagnose --trace TRACE --case CASE.py --out NEW_DIR`，产出 `diagnosis.json` 与 `diagnosis.md` 会记录：

1. **阶段定界**：隔离复测 `03_native` 与 `04_native`，冻结单条最小失败用例并记录首个反例或内核运行信号（完整编译产物 `final_native` 另由 `run` 验证）。
2. **Pass 前缀二分**：只有 `03` 通过且 `04` 失败时才尝试对 `03→04` 的 `mlir-opt` Pass 序列（可用 `--passes` 指定）做二分复跑，并在证据一致时导出 `before_pass.mlir`、`after_pass.mlir` 与 diff。
3. **反向 SSA 切片**：从出错输出回溯候选操作行号，配合 `tir-mlir-check show` 核对原始 IR。

> **诊断边界**：Pass 结论仅覆盖当前反例及实测相邻前缀；二分假定前缀结果单调，不扫描其他跃迁。

---

## 验证边界与设计细节

- **独立降级与子进程隔离**：`03` 和 `04` 从各自快照独立降级编译（`03` 不重跑 `03→04` 优化），两阶段在隔离子进程中运行。
- **Clang 优化级别**：默认 `-O2`（与上游一致）；可通过环境变量 `TILELANG_RISCV_CLANG_OPT_LEVEL=0` 指定 `-O0`，原生结果记录实际生效级别。
- **就地编辑与目录复用**：可直接编辑本地阶段 IR 再跑 `check`、`diagnose` 或 `show`，`manifest.json` 仅作可选元数据，无需刷新旧指纹；`--out` 可复用本工具创建的标记目录，拒绝覆盖未标记的非空目录（请勿与输入 Trace 重叠或包含适配器）。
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
