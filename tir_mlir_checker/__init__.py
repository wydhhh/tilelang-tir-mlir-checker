"""Local TileLang trace inspection and RV64 execution."""

__version__ = "0.12.0"


def _inspect(trace_dir, *, operator_name=None, **options):
    from .analysis import analyze
    from .naming import identify_operator, validate_operator_name

    if operator_name is not None:
        validate_operator_name(operator_name)
    result = analyze(trace_dir, **options)
    result['operator'] = identify_operator(result, operator_name)
    return result


def check(trace_dir, *, out_dir=None, case=None, seed=0, timeout=120, mlir_opt=None,
          operator_name=None, tir_backend='ast', tir_python=None, mlir_backend='text',
          ir_python=None, mlir_translate=None, clang=None, llvm_root=None,
          opt_backend=None, buddy_opt=None, buddy_root=None):
    """Verify a trace, and when given explicit cases compare RV64 outputs with their references."""
    from .report import write_report
    from .trace_io import InputError

    options = dict(timeout=timeout, mlir_opt=mlir_opt, operator_name=operator_name,
                   tir_backend=tir_backend, tir_python=tir_python, mlir_backend=mlir_backend,
                   ir_python=ir_python)
    tools = {key: value for key, value in dict(mlir_translate=mlir_translate, clang=clang,
                                               llvm_root=llvm_root, opt_backend=opt_backend,
                                               buddy_opt=buddy_opt, buddy_root=buddy_root).items()
             if value is not None}
    if case is not None:
        from pathlib import Path
        from tempfile import mkdtemp
        from .mlir_native import check_native_trace

        if out_dir is None:
            out_dir = Path(mkdtemp(prefix='tir-mlir-check-')) / 'result'
        return check_native_trace(trace_dir, out_dir, case=case, seed=seed, native_tools=tools, **options)
    if tools:
        raise InputError("原生编译工具链参数需要 --case")
    result = _inspect(trace_dir, **options)
    if out_dir is not None:
        write_report(result, out_dir)
    return result


__all__ = ["check", "__version__"]
