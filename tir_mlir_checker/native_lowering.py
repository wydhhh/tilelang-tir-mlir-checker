"""Standalone host legalization and linker helpers from TileLang's RISC-V backend.

Portions from TileLang at 57c548cc8d6b3f581d6687427c44183faaded981.

MIT License

Copyright (c) Tile-AI.
**During the period from December 1, 2024, to Mar 14, 2025, this project is
subject to additional collaboration terms with Microsoft Corporation.**

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE
"""
from __future__ import annotations

import math
import os
import re
import shlex
from pathlib import Path


_F8_EXTF_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*arith\.extf\s+"
    r"(?P<value>%[\w\d_.$-]+)\s*:\s*(?P<src>f8E4M3FN(?:UZ)?)\s+to\s+(?P<dst>f16|bf16|f32)\s*$"
)
_F8_TRUNCF_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*arith\.truncf\s+"
    r"(?P<value>%[\w\d_.$-]+)\s*:\s*(?P<src>f16|bf16|f32)\s+to\s+(?P<dst>f8E4M3FN(?:UZ)?)\s*$"
)
_F4_EXTF_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*arith\.extf\s+"
    r"(?P<value>%[\w\d_.$-]+)\s*:\s*f4E2M1FN\s+to\s+f32\s*$"
)
_F4_TRUNCF_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*arith\.truncf\s+"
    r"(?P<value>%[\w\d_.$-]+)\s*:\s*f32\s+to\s+f4E2M1FN\s*$"
)
_F4_CONSTANT_RE = re.compile(
    r"^(?P<prefix>\s*%[\w\d_.$-]+\s*=\s*arith\.constant\s+)"
    r"(?P<value>\S+)\s*:\s*f4E2M1FN\s*$"
)
_MATH_COPYSIGN_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*math\.copysign\s+"
    r"(?P<magnitude>%[\w\d_.$-]+)\s*,\s*(?P<sign>%[\w\d_.$-]+)\s*:\s*"
    r"(?P<dtype>f32|f64)\s*$"
)
_MATH_CTPOP_RE = re.compile(
    r"^(?P<indent>\s*)(?P<result>%[\w\d_.$-]+)\s*=\s*math\.ctpop\s+"
    r"(?P<value>%[\w\d_.$-]+)\s*:\s*(?P<dtype>i8|i16|i32|i64)\s*$"
)


def _f8_helper_suffix(dtype: str) -> str:
    return dtype.lower()


def _ssa_suffix(value: str, suffix: str) -> str:
    base = value[1:] if value.startswith("%") else value
    base = base.replace(".", "_").replace("$", "_").replace("-", "_")
    return f"%{suffix}_{base}"


def _legalize_low_precision_conversions_for_riscv(mlir_source: str) -> str:
    """Lower MLIR FP8 convert ops to explicit byte-level helper calls.

    The LLVM dialect lowers FP8 memrefs to byte storage on the RISC-V host path, but
    upstream MLIR does not legalize bare arith.extf/truncf for these FP8 types to
    LLVM. Keep FP8 storage in MLIR and only replace scalar conversions.
    """

    helper_decls: set[str] = set()
    rewritten: list[str] = []
    for line in mlir_source.splitlines():
        f4_constant = _F4_CONSTANT_RE.match(line)
        if f4_constant:
            literal = f4_constant.group("value")
            if literal.startswith("0x"):
                bits = int(literal, 16)
            else:
                value = float(literal)
                magnitude = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0).index(abs(value))
                bits = magnitude | (8 if math.copysign(1.0, value) < 0 else 0)
            rewritten.append(f"{f4_constant.group('prefix')}{bits} : i8")
            continue
        ext_match = _F8_EXTF_RE.match(line)
        if ext_match:
            indent = ext_match.group("indent")
            result = ext_match.group("result")
            value = ext_match.group("value")
            src = ext_match.group("src")
            dst = ext_match.group("dst")
            suffix = _f8_helper_suffix(src)
            bits = _ssa_suffix(result, "bits")
            helper = f"tilelang_riscv_{suffix}_to_f32"
            helper_decls.add(f"  func.func private @{helper}(i8) -> f32")
            rewritten.append(f"{indent}{bits} = arith.bitcast {value} : {src} to i8")
            decoded = result if dst == "f32" else _ssa_suffix(result, "decoded_f32")
            rewritten.append(f"{indent}{decoded} = func.call @{helper}({bits}) : (i8) -> f32")
            if dst != "f32":
                rewritten.append(f"{indent}{result} = arith.truncf {decoded} : f32 to {dst}")
            continue

        trunc_match = _F8_TRUNCF_RE.match(line)
        if trunc_match:
            indent = trunc_match.group("indent")
            result = trunc_match.group("result")
            value = trunc_match.group("value")
            src = trunc_match.group("src")
            dst = trunc_match.group("dst")
            suffix = _f8_helper_suffix(dst)
            bits = _ssa_suffix(result, "bits")
            helper = f"tilelang_riscv_f32_to_{suffix}"
            helper_decls.add(f"  func.func private @{helper}(f32) -> i8")
            if src != "f32":
                # FP16/BF16 values widen exactly; only the FP8 helper rounds.
                widened = _ssa_suffix(result, "widened_f32")
                rewritten.append(f"{indent}{widened} = arith.extf {value} : {src} to f32")
                value = widened
            rewritten.append(f"{indent}{bits} = func.call @{helper}({value}) : (f32) -> i8")
            rewritten.append(f"{indent}{result} = arith.bitcast {bits} : i8 to {dst}")
            continue

        f4_ext_match = _F4_EXTF_RE.match(line)
        if f4_ext_match:
            indent = f4_ext_match.group("indent")
            result = f4_ext_match.group("result")
            value = f4_ext_match.group("value")
            helper = "tilelang_riscv_f4e2m1fn_to_f32"
            helper_decls.add(f"  func.func private @{helper}(i8) -> f32")
            rewritten.append(f"{indent}{result} = func.call @{helper}({value}) : (i8) -> f32")
            continue

        f4_trunc_match = _F4_TRUNCF_RE.match(line)
        if f4_trunc_match:
            indent = f4_trunc_match.group("indent")
            result = f4_trunc_match.group("result")
            value = f4_trunc_match.group("value")
            helper = "tilelang_riscv_f32_to_f4e2m1fn"
            helper_decls.add(f"  func.func private @{helper}(f32) -> i8")
            rewritten.append(f"{indent}{result} = func.call @{helper}({value}) : (f32) -> i8")
            continue

        rewritten.append(line)

    output: list[str] = []
    inserted = False
    for line in rewritten:
        output.append(line)
        if not inserted and line.strip() == "module {":
            output.extend(sorted(helper_decls))
            inserted = True
    if not inserted:
        output = sorted(helper_decls) + output
    return ("\n".join(output) + ("\n" if mlir_source.endswith("\n") else "")).replace("f4E2M1FN", "i8")


def _legalize_unsupported_math_ops_for_riscv(mlir_source: str) -> str:
    """Expand scalar math ops not covered by this MLIR toolchain's conversions."""

    rewritten: list[str] = []
    for line in mlir_source.splitlines():
        copysign_match = _MATH_COPYSIGN_RE.match(line)
        if copysign_match:
            indent = copysign_match.group("indent")
            result = copysign_match.group("result")
            magnitude = copysign_match.group("magnitude")
            sign = copysign_match.group("sign")
            dtype = copysign_match.group("dtype")
            integer_dtype = "i32" if dtype == "f32" else "i64"
            abs_mask = 2 ** (int(integer_dtype[1:]) - 1) - 1
            sign_mask = -(2 ** (int(integer_dtype[1:]) - 1))
            magnitude_bits = _ssa_suffix(result, "copysign_magnitude_bits")
            sign_bits = _ssa_suffix(result, "copysign_sign_bits")
            abs_mask_value = _ssa_suffix(result, "copysign_abs_mask")
            sign_mask_value = _ssa_suffix(result, "copysign_sign_mask")
            absolute_bits = _ssa_suffix(result, "copysign_absolute_bits")
            signed_bits = _ssa_suffix(result, "copysign_signed_bits")
            combined_bits = _ssa_suffix(result, "copysign_combined_bits")
            rewritten.extend(
                [
                    f"{indent}{magnitude_bits} = arith.bitcast {magnitude} : {dtype} to {integer_dtype}",
                    f"{indent}{sign_bits} = arith.bitcast {sign} : {dtype} to {integer_dtype}",
                    f"{indent}{abs_mask_value} = arith.constant {abs_mask} : {integer_dtype}",
                    f"{indent}{sign_mask_value} = arith.constant {sign_mask} : {integer_dtype}",
                    f"{indent}{absolute_bits} = arith.andi {magnitude_bits}, {abs_mask_value} : {integer_dtype}",
                    f"{indent}{signed_bits} = arith.andi {sign_bits}, {sign_mask_value} : {integer_dtype}",
                    f"{indent}{combined_bits} = arith.ori {absolute_bits}, {signed_bits} : {integer_dtype}",
                    f"{indent}{result} = arith.bitcast {combined_bits} : {integer_dtype} to {dtype}",
                ]
            )
            continue

        ctpop_match = _MATH_CTPOP_RE.match(line)
        if ctpop_match:
            indent = ctpop_match.group("indent")
            result = ctpop_match.group("result")
            value = ctpop_match.group("value")
            dtype = ctpop_match.group("dtype")
            width = int(dtype[1:])
            masks = {
                "pair": int("55" * (width // 8), 16),
                "quad": int("33" * (width // 8), 16),
                "nibble": int("0f" * (width // 8), 16),
            }
            pair_mask = _ssa_suffix(result, "ctpop_pair_mask")
            pair_shift_amount = _ssa_suffix(result, "ctpop_pair_shift_amount")
            pair_shift = _ssa_suffix(result, "ctpop_pair_shift")
            pair_bits = _ssa_suffix(result, "ctpop_pair_bits")
            pair_sum = _ssa_suffix(result, "ctpop_pair_sum")
            quad_mask = _ssa_suffix(result, "ctpop_quad_mask")
            quad_low = _ssa_suffix(result, "ctpop_quad_low")
            quad_shift_amount = _ssa_suffix(result, "ctpop_quad_shift_amount")
            quad_shift = _ssa_suffix(result, "ctpop_quad_shift")
            quad_high = _ssa_suffix(result, "ctpop_quad_high")
            quad_sum = _ssa_suffix(result, "ctpop_quad_sum")
            nibble_shift_amount = _ssa_suffix(result, "ctpop_nibble_shift_amount")
            nibble_shift = _ssa_suffix(result, "ctpop_nibble_shift")
            nibble_sum = _ssa_suffix(result, "ctpop_nibble_sum")
            nibble_mask = _ssa_suffix(result, "ctpop_nibble_mask")
            current = _ssa_suffix(result, "ctpop_nibbles")
            rewritten.extend(
                [
                    f"{indent}{pair_mask} = arith.constant {masks['pair']} : {dtype}",
                    f"{indent}{pair_shift_amount} = arith.constant 1 : {dtype}",
                    f"{indent}{pair_shift} = arith.shrui {value}, {pair_shift_amount} : {dtype}",
                    f"{indent}{pair_bits} = arith.andi {pair_shift}, {pair_mask} : {dtype}",
                    f"{indent}{pair_sum} = arith.subi {value}, {pair_bits} : {dtype}",
                    f"{indent}{quad_mask} = arith.constant {masks['quad']} : {dtype}",
                    f"{indent}{quad_low} = arith.andi {pair_sum}, {quad_mask} : {dtype}",
                    f"{indent}{quad_shift_amount} = arith.constant 2 : {dtype}",
                    f"{indent}{quad_shift} = arith.shrui {pair_sum}, {quad_shift_amount} : {dtype}",
                    f"{indent}{quad_high} = arith.andi {quad_shift}, {quad_mask} : {dtype}",
                    f"{indent}{quad_sum} = arith.addi {quad_low}, {quad_high} : {dtype}",
                    f"{indent}{nibble_shift_amount} = arith.constant 4 : {dtype}",
                    f"{indent}{nibble_shift} = arith.shrui {quad_sum}, {nibble_shift_amount} : {dtype}",
                    f"{indent}{nibble_sum} = arith.addi {quad_sum}, {nibble_shift} : {dtype}",
                    f"{indent}{nibble_mask} = arith.constant {masks['nibble']} : {dtype}",
                    f"{indent}{current} = arith.andi {nibble_sum}, {nibble_mask} : {dtype}",
                ]
            )
            for shift in (8, 16, 32):
                if shift >= width:
                    continue
                shift_amount = _ssa_suffix(result, f"ctpop_shift_amount_{shift}")
                shifted = _ssa_suffix(result, f"ctpop_shift_{shift}")
                summed = _ssa_suffix(result, f"ctpop_sum_{shift}")
                rewritten.append(f"{indent}{shift_amount} = arith.constant {shift} : {dtype}")
                rewritten.append(f"{indent}{shifted} = arith.shrui {current}, {shift_amount} : {dtype}")
                rewritten.append(f"{indent}{summed} = arith.addi {current}, {shifted} : {dtype}")
                current = summed
            final_mask = _ssa_suffix(result, "ctpop_final_mask")
            rewritten.append(f"{indent}{final_mask} = arith.constant {2 * width - 1} : {dtype}")
            rewritten.append(f"{indent}{result} = arith.andi {current}, {final_mask} : {dtype}")
            continue

        rewritten.append(line)

    return "\n".join(rewritten) + ("\n" if mlir_source.endswith("\n") else "")


LLVM_PASSES = (
    "convert-scf-to-cf",
    "expand-strided-metadata",
    "lower-affine",
    "finalize-memref-to-llvm",
    "arith-expand{include-f4e2m1=true}",
    "convert-math-to-libm",
    "convert-math-to-llvm",
    "convert-arith-to-llvm",
    "convert-func-to-llvm",
    "convert-cf-to-llvm",
    "reconcile-unrealized-casts",
)


_PTR_TO_MEMREF_DECL_RE = re.compile(
    r"declare\s+\{\s*ptr,\s*ptr,\s*i64,\s*\[(?P<rank>\d+)\s+x\s+i64\],\s*"
    r"\[(?P=rank)\s+x\s+i64\]\s*\}\s+@(?P<name>tilelang_riscv_ptr_i64_to_memref_[^(]+)"
    r"\((?P<args>[^)]*)\)"
)


def _decode_ptr_to_memref_shape(symbol: str) -> list[int | None]:
    marker = "_r"
    rank_pos = symbol.rfind(marker)
    if rank_pos < 0:
        raise ValueError(f"Malformed pointer-backed memref helper symbol: {symbol}")
    rest = symbol[rank_pos + len(marker) :]
    pieces = rest.split("_")
    if not pieces or not pieces[0].isdigit():
        raise ValueError(f"Malformed pointer-backed memref helper rank: {symbol}")
    shape: list[int | None] = []
    i = 1
    while i < len(pieces):
        tag = pieces[i]
        if tag == "d":
            shape.append(None)
            i += 1
            continue
        if tag.startswith("s") and len(tag) > 1:
            shape.append(int(tag[1:]))
            i += 1
            continue
        if tag == "s" and i + 1 < len(pieces):
            shape.append(int(pieces[i + 1]))
            i += 2
            continue
        raise ValueError(f"Malformed pointer-backed memref helper shape: {symbol}")
    if len(shape) != int(pieces[0]):
        raise ValueError(f"Pointer-backed memref helper rank/shape mismatch: {symbol}")
    return shape


def _row_major_strides(shape_exprs: list[str]) -> list[str]:
    strides = ["1"] * len(shape_exprs)
    running = "1"
    for i in range(len(shape_exprs) - 1, -1, -1):
        strides[i] = running
        running = f"({running}) * ({shape_exprs[i]})"
    return strides


def _emit_ptr_to_memref_helpers(llvm_ir: str) -> str:
    definitions: list[str] = [
        "#include <stdint.h>",
        "",
    ]
    seen: set[str] = set()
    emitted_structs: set[str] = set()
    for match in _PTR_TO_MEMREF_DECL_RE.finditer(llvm_ir):
        symbol = match.group("name")
        if symbol in seen:
            continue
        seen.add(symbol)
        rank = int(match.group("rank"))
        shape = _decode_ptr_to_memref_shape(symbol)
        dyn_arg_count = sum(dim is None for dim in shape)
        struct_name = f"tilelang_riscv_memref_r{rank}"
        if struct_name not in emitted_structs:
            emitted_structs.add(struct_name)
            definitions.extend(
                [
                    f"struct {struct_name} {{",
                    "  void* allocated;",
                    "  void* aligned;",
                    "  int64_t offset;",
                    f"  int64_t sizes[{rank}];",
                    f"  int64_t strides[{rank}];",
                    "};",
                    "",
                ]
            )
        args = ["int64_t raw_addr"] + [f"int64_t d{i}" for i in range(dyn_arg_count)]
        shape_exprs: list[str] = []
        dyn_index = 0
        for dim in shape:
            if dim is None:
                shape_exprs.append(f"d{dyn_index}")
                dyn_index += 1
            else:
                shape_exprs.append(str(dim))
        stride_exprs = _row_major_strides(shape_exprs)
        definitions.extend(
            [
                f"struct {struct_name} {symbol}({', '.join(args)}) {{",
                f"  struct {struct_name} result;",
                "  result.allocated = (void*)(uintptr_t)raw_addr;",
                "  result.aligned = (void*)(uintptr_t)raw_addr;",
                "  result.offset = 0;",
            ]
        )
        for i, expr in enumerate(shape_exprs):
            definitions.append(f"  result.sizes[{i}] = {expr};")
        for i, expr in enumerate(stride_exprs):
            definitions.append(f"  result.strides[{i}] = {expr};")
        definitions.extend(
            [
                "  return result;",
                "}",
                "",
            ]
        )
    return "\n".join(definitions) if seen else ""


def _emit_f8_conversion_helpers(llvm_ir: str) -> str:
    """Emit E4M3 casts with nearest-even rounding and finite saturation."""
    needed = {
        "tilelang_riscv_f8e4m3fnuz_to_f32": "tilelang_riscv_f8e4m3fnuz_to_f32" in llvm_ir,
        "tilelang_riscv_f32_to_f8e4m3fnuz": "tilelang_riscv_f32_to_f8e4m3fnuz" in llvm_ir,
        "tilelang_riscv_f8e4m3fn_to_f32": "tilelang_riscv_f8e4m3fn_to_f32" in llvm_ir,
        "tilelang_riscv_f32_to_f8e4m3fn": "tilelang_riscv_f32_to_f8e4m3fn" in llvm_ir,
    }
    if not any(needed.values()):
        return ""

    definitions = [
        "#include <stdint.h>",
        "",
        "static float tilelang_riscv_pow2_i32(int exp) {",
        "  float value = 1.0f;",
        "  if (exp >= 0) {",
        "    for (int i = 0; i < exp; ++i) value *= 2.0f;",
        "  } else {",
        "    for (int i = 0; i < -exp; ++i) value *= 0.5f;",
        "  }",
        "  return value;",
        "}",
        "",
        "static float tilelang_riscv_decode_e4m3(uint8_t raw, int bias, int fnuz) {",
        '  if (fnuz ? raw == 0x80 : (raw & 0x7f) == 0x7f) return __builtin_nanf("");',
        "  if ((raw & 0x7f) == 0) return (raw & 0x80) ? -0.0f : 0.0f;",
        "  int sign = (raw & 0x80) ? -1 : 1;",
        "  int exp = (raw >> 3) & 0x0f;",
        "  int mant = raw & 0x07;",
        "  float value;",
        "  if (exp == 0) {",
        "    value = ((float)mant / 8.0f) * tilelang_riscv_pow2_i32(1 - bias);",
        "  } else {",
        "    value = (1.0f + (float)mant / 8.0f) * tilelang_riscv_pow2_i32(exp - bias);",
        "  }",
        "  return sign < 0 ? -value : value;",
        "}",
        "",
        "static uint8_t tilelang_riscv_encode_e4m3(float value, int bias, int fnuz) {",
        "  uint8_t sign = __builtin_signbit(value) ? 0x80 : 0;",
        "  if (!(value == value)) return fnuz ? 0x80 : (sign | 0x7f);",
        "  float magnitude = __builtin_fabsf(value);",
        "  uint8_t max_code = fnuz ? 0x7f : 0x7e;",
        "  float max_value = tilelang_riscv_decode_e4m3(max_code, bias, fnuz);",
        "  if (magnitude >= max_value) return sign | max_code;",
        "  float best_diff = magnitude;",
        "  uint8_t best = 0;",
        "  for (int code = 1; code <= max_code; ++code) {",
        "    float decoded = tilelang_riscv_decode_e4m3((uint8_t)code, bias, fnuz);",
        "    float diff = decoded - magnitude;",
        "    if (diff < 0.0f) diff = -diff;",
        "    if (diff < best_diff || (diff == best_diff && (code & 1) == 0 && (best & 1) != 0)) {",
        "      best_diff = diff;",
        "      best = (uint8_t)code;",
        "    }",
        "  }",
        "  return (fnuz && best == 0) ? 0 : (sign | best);",
        "}",
        "",
    ]
    if needed["tilelang_riscv_f8e4m3fnuz_to_f32"]:
        definitions.extend(
            [
                "float tilelang_riscv_f8e4m3fnuz_to_f32(uint8_t raw) {",
                "  return tilelang_riscv_decode_e4m3(raw, 8, 1);",
                "}",
                "",
            ]
        )
    if needed["tilelang_riscv_f32_to_f8e4m3fnuz"]:
        definitions.extend(
            [
                "uint8_t tilelang_riscv_f32_to_f8e4m3fnuz(float value) {",
                "  return tilelang_riscv_encode_e4m3(value, 8, 1);",
                "}",
                "",
            ]
        )
    if needed["tilelang_riscv_f8e4m3fn_to_f32"]:
        definitions.extend(
            [
                "float tilelang_riscv_f8e4m3fn_to_f32(uint8_t raw) {",
                "  return tilelang_riscv_decode_e4m3(raw, 7, 0);",
                "}",
                "",
            ]
        )
    if needed["tilelang_riscv_f32_to_f8e4m3fn"]:
        definitions.extend(
            [
                "uint8_t tilelang_riscv_f32_to_f8e4m3fn(float value) {",
                "  return tilelang_riscv_encode_e4m3(value, 7, 0);",
                "}",
                "",
            ]
        )
    return "\n".join(definitions)


def _emit_f4_conversion_helpers(llvm_ir: str) -> str:
    need_decode = "tilelang_riscv_f4e2m1fn_to_f32" in llvm_ir
    need_encode = "tilelang_riscv_f32_to_f4e2m1fn" in llvm_ir
    if not need_decode and not need_encode:
        return ""
    definitions = [
        "#include <stdint.h>",
        "",
        "float tilelang_riscv_f4e2m1fn_to_f32(uint8_t raw) {",
        "  raw &= 0x0f;",
        "  float sign = (raw & 0x08) ? -1.0f : 1.0f;",
        "  int exp = (raw >> 1) & 0x03;",
        "  int mant = raw & 0x01;",
        "  float value = 0.0f;",
        "  if (exp == 0) {",
        "    value = 0.5f * (float)mant;",
        "  } else {",
        "    float pow2 = exp == 1 ? 1.0f : (exp == 2 ? 2.0f : 4.0f);",
        "    value = (1.0f + 0.5f * (float)mant) * pow2;",
        "  }",
        "  return sign * value;",
        "}",
        "",
        "uint8_t tilelang_riscv_f32_to_f4e2m1fn(float value) {",
        "  float best_diff = 3.4028234663852886e38f;",
        "  uint8_t best = 0;",
        "  for (int code = 0; code < 16; ++code) {",
        "    float decoded = tilelang_riscv_f4e2m1fn_to_f32((uint8_t)code);",
        "    float diff = decoded - value;",
        "    if (diff < 0.0f) diff = -diff;",
        "    if (diff < best_diff || (diff == best_diff && (code & 1) == 0 && (best & 1) != 0)) {",
        "      best_diff = diff;",
        "      best = (uint8_t)code;",
        "    }",
        "  }",
        "  return best;",
        "}",
        "",
    ]
    return "\n".join(definitions)


def _emit_math_helpers(llvm_ir: str) -> str:
    if not re.search(r"\brsqrtf\b", llvm_ir):
        return ""
    return "\n".join(
        [
            "#include <math.h>",
            "",
            "float rsqrtf(float value) {",
            "  return 1.0f / sqrtf(value);",
            "}",
            "",
        ]
    )


def _emit_host_helper_source(llvm_ir: str) -> str:
    helper_parts = [
        _emit_ptr_to_memref_helpers(llvm_ir),
        _emit_f8_conversion_helpers(llvm_ir),
        _emit_f4_conversion_helpers(llvm_ir),
        _emit_math_helpers(llvm_ir),
    ]
    return "\n".join(part for part in helper_parts if part)


def _resolve_riscv_gcc_root() -> Path | None:
    for env_name in ("TILELANG_RISCV_GCC_ROOT", "GCC_ROOT"):
        env_value = os.environ.get(env_name)
        if env_value:
            candidate = Path(env_value).expanduser().resolve()
            if candidate.is_dir():
                return candidate

    for env_name in ("CC", "CXX"):
        compiler = os.environ.get(env_name)
        if not compiler:
            continue
        compiler_path = Path(shlex.split(compiler)[0]).expanduser()
        if compiler_path.is_file() and compiler_path.parent.name == "bin":
            candidate = compiler_path.parent.parent.resolve()
            if candidate.is_dir():
                return candidate

    default_root = Path("/opt/gcc-native")
    if default_root.is_dir():
        return default_root.resolve()
    return None


def _riscv_gcc_runtime_library_dirs(gcc_root: Path) -> list[Path]:
    abi = os.environ.get("TILELANG_RISCV_ABI")
    abi_names = [abi] if abi else ["lp64d", "lp64f", "lp64", "ilp32d", "ilp32f", "ilp32"]
    candidates: list[Path] = []
    for abi_name in abi_names:
        candidates.extend(
            [
                gcc_root / "lib64" / abi_name,
                gcc_root / "lib32" / abi_name,
                gcc_root / "lib" / "lib64" / abi_name,
                gcc_root / "lib" / "lib32" / abi_name,
                gcc_root / "sysroot" / "lib64" / abi_name,
                gcc_root / "sysroot" / "lib32" / abi_name,
                gcc_root / "sysroot" / "usr" / "lib64" / abi_name,
                gcc_root / "sysroot" / "usr" / "lib32" / abi_name,
            ]
        )

    runtime_dirs: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if (candidate / "libgcc_s.so").is_file() and candidate not in seen:
            runtime_dirs.append(candidate)
            seen.add(candidate)

    if runtime_dirs:
        return runtime_dirs

    for runtime_lib in gcc_root.rglob("libgcc_s.so"):
        runtime_dir = runtime_lib.parent
        if runtime_dir not in seen:
            runtime_dirs.append(runtime_dir)
            seen.add(runtime_dir)
    return runtime_dirs


def _riscv_clang_flags(
    *,
    include_runtime_library_dirs: bool = False,
    include_abi: bool = True,
) -> list[str]:
    flags: list[str] = []
    gcc_root = _resolve_riscv_gcc_root()
    if gcc_root is not None:
        flags.append(f"--gcc-toolchain={gcc_root}")
        sysroot = gcc_root / "sysroot"
        if sysroot.is_dir():
            flags.append(f"--sysroot={sysroot}")
        if include_runtime_library_dirs:
            for runtime_dir in _riscv_gcc_runtime_library_dirs(gcc_root):
                flags.append(f"-L{runtime_dir}")
                flags.append(f"-Wl,-rpath,{runtime_dir}")
    if os.environ.get("TILELANG_RISCV_MARCH"):
        flags.append(f"-march={os.environ['TILELANG_RISCV_MARCH']}")
    if include_abi and os.environ.get("TILELANG_RISCV_ABI"):
        flags.append(f"-mabi={os.environ['TILELANG_RISCV_ABI']}")
    if os.environ.get("TILELANG_RISCV_CPU"):
        flags.append(f"-mcpu={os.environ['TILELANG_RISCV_CPU']}")
    if os.environ.get("TILELANG_RISCV_CLANG_FLAGS"):
        flags.extend(shlex.split(os.environ["TILELANG_RISCV_CLANG_FLAGS"]))
    return flags
