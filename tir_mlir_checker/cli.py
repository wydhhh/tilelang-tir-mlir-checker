"""Local command line interface; stdout carries one JSON result."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import traceback

from . import __version__, check
from .trace_io import InputError, excerpt


def main(argv=None):
    parser = argparse.ArgumentParser(description="TileLang TIR→MLIR：本地结构校验、RV64 真机对照及 IR 回查。")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="真实编译并导出五阶段 Trace")
    pipeline = commands.add_parser("run", help="导出并检查 03、04 和最终编译产物")
    inspect = commands.add_parser("check", help="检查已有 Trace；提供用例时执行 03/04 真机对照")
    for command in (export, pipeline):
        command.add_argument("--adapter", required=True, help="包含 make_kernel() 的本地适配器")
        command.add_argument("--out", required=True, help="输出目录（可覆盖）")
    export.add_argument("--timeout", type=int, default=600)
    pipeline.add_argument("--static-only", action="store_true", help="仅导出并做静态与所选官方校验")
    inspect.add_argument("--trace", required=True)
    inspect.add_argument("--out", help="报告目录（可覆盖）；省略时使用系统临时目录")
    inspect.add_argument("--case", help="可信本地适配器中的 make_cases(seed)；省略则仅作结构检查")
    for command, seconds in ((pipeline, 600), (inspect, 120)):
        command.add_argument("--operator", help="报告显示的算子名")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--timeout", type=int, default=seconds, help="隔离子进程超时秒数（1–3600）")
        command.add_argument("--mlir-opt", help="校验 03/04 的 mlir-opt，也用于原生构建")
        command.add_argument("--tir-backend", choices=["ast", "tvm"], default="ast", help="tvm 启用官方 SSA/结构校验")
        command.add_argument("--tir-python", help="TVM 校验用本机 Python")
        command.add_argument("--mlir-backend", choices=["text", "official"], default="text", help="official 启用官方 MLIR 解析和 verifier")
        command.add_argument("--ir-python", help="所选官方前端共用的本机 Python")
        command.add_argument("--mlir-translate", help="原生构建用 mlir-translate")
        command.add_argument("--clang", help="原生构建用 clang")
        command.add_argument("--llvm-root", help="原生构建的工具链及运行库根目录")
        command.add_argument("--opt-backend", choices=["mlir", "buddy"],
                             help="opt 接口：mlir=LLVM 树里的官方 mlir-opt；buddy=buddy-mlir 构建的 buddy-opt")
        command.add_argument("--buddy-opt", help="buddy 后端的 buddy-opt 可执行文件")
        command.add_argument("--buddy-root", help="buddy-mlir 构建根目录（含 bin/buddy-opt）")
    diagnose = commands.add_parser("diagnose", help="真机反例定位：阶段、Pass 前缀与反向 SSA 切片",
                                   description="0 无差异；1 检出差异；2 输入错误；3 工具故障；4 不支持。")
    for flag in ("trace", "case", "out"):
        diagnose.add_argument("--" + flag, required=True)
    diagnose.add_argument("--passes", help="逗号分隔的顶层 Pass 序列")
    diagnose.add_argument("--seed", type=int, default=0)
    diagnose.add_argument("--timeout", type=int, default=120, help="每个隔离步骤的超时秒数（1–3600）")
    for flag in ("mlir-opt", "mlir-translate", "clang", "llvm-root", "buddy-opt", "buddy-root"):
        diagnose.add_argument("--" + flag)
    diagnose.add_argument("--opt-backend", choices=["mlir", "buddy"],
                          help="opt 接口：mlir=LLVM 树里的官方 mlir-opt；buddy=buddy-mlir 构建的 buddy-opt")
    show = commands.add_parser("show", help="按当前文件行号返回 IR")
    show.add_argument("--trace", required=True)
    show.add_argument("--stage", required=True, choices=["00", "01", "02", "03", "04"])
    show.add_argument("--start", type=int, default=1)
    show.add_argument("--end", type=int, default=80)
    args = parser.parse_args(argv)
    try:
        if args.command == "show":
            response = {**excerpt(args.trace, args.stage, args.start, args.end), "exit_code": 0}
        elif args.command == "diagnose":
            from .diagnose import diagnose as diagnose_trace

            response = diagnose_trace(args.trace, args.case, args.out, passes=args.passes,
                                      seed=args.seed, timeout=args.timeout, mlir_opt=args.mlir_opt,
                                      mlir_translate=args.mlir_translate, clang=args.clang,
                                      llvm_root=args.llvm_root, opt_backend=args.opt_backend,
                                      buddy_opt=args.buddy_opt, buddy_root=args.buddy_root)
        elif args.command == "export":
            from .capture import export_trace

            response = export_trace(args.adapter, args.out, timeout=args.timeout)
        else:
            from .mlir_native import _validate_timeout
            from .naming import validate_operator_name

            _validate_timeout(args.timeout)
            if args.operator is not None:
                validate_operator_name(args.operator)
            tools = {key: getattr(args, key) for key in ("mlir_translate", "clang", "llvm_root",
                                                         "opt_backend", "buddy_opt", "buddy_root")
                     if getattr(args, key) is not None}
            options = {key: getattr(args, key) for key in ("seed", "mlir_opt", "tir_backend", "tir_python",
                                                          "mlir_backend", "ir_python")}
            options["operator_name"] = args.operator
            if args.command == "check":
                out = args.out or Path(tempfile.mkdtemp(prefix="tir-mlir-check-")) / "result"
                response = _response(check(args.trace, out_dir=out, case=args.case,
                                           timeout=args.timeout, **options, **tools))
            elif args.static_only:
                from .capture import export_trace
                from . import _inspect
                from .output import output_path, reset_output
                from .report import write_report

                if tools:
                    raise InputError("--static-only 不使用原生编译工具链参数")
                out = output_path(args.out, adapter=args.adapter)
                if not Path(args.adapter).expanduser().is_file():
                    raise InputError(f"适配文件不存在：{args.adapter}")
                trace = out / "trace"
                reset_output(out)
                capture = export_trace(args.adapter, trace, timeout=args.timeout)
                response = capture
                if capture["exit_code"] == 0:
                    checked = _inspect(trace, timeout=args.timeout, **{k: v for k, v in options.items() if k != "seed"})
                    write_report(checked, out, prepared=True)
                    response = _response(checked)
                    response["capture"] = capture
            else:
                from .mlir_native import run_native_pipeline

                response = _response(run_native_pipeline(args.adapter, args.out, timeout=args.timeout,
                                                         native_tools=tools, **options))
    except InputError as exc:
        response = {"tool_status": "input_error", "exit_code": 2, "diagnostics": [str(exc)]}
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        response = {"tool_status": "tool_error", "exit_code": 3,
                    "diagnostics": [f"{type(exc).__name__}: {exc}"]}
    print(json.dumps(response, ensure_ascii=False))
    return response["exit_code"]


def _response(result):
    keys = ("schema_version", "tool_version", "tool_status", "exit_code", "semantic_conclusion",
            "summary", "static_summary", "diagnostics", "artifacts", "findings_summary", "operator",
            "native_execution", "official_verification", "tir_verification", "mlir_python_verification",
            "mlir_verification", "capture", "attribution")
    response = {key: result[key] for key in keys if key in result}
    response["ir"] = result.get("input", {}).get("stages", result.get("ir", []))
    response["agent_diagnostics"] = result.get("agent_diagnostics", [])[:30]
    return response


if __name__ == "__main__":
    raise SystemExit(main())
