"""Shared native dtype resolution and explicit unsupported errors."""


class Unsupported(ValueError):
    """The requested operation is outside the supported contract."""


def dtype(name):
    import numpy as np

    aliases = {"f32": "float32", "f64": "float64", "i1": "bool", "index": "int64"}
    if name in ("f8E4M3FN", "float8_e4m3fn"):
        try:
            import ml_dtypes
        except ImportError as exc:
            raise Unsupported("E4M3FN 执行需要 ml_dtypes>=0.5；不使用 uint8 近似浮点数") from exc
        return np.dtype(ml_dtypes.float8_e4m3fn)
    if name in ("bf16", "bfloat16"):
        try:
            import ml_dtypes
        except ImportError as exc:
            raise Unsupported("bf16 执行需要可选依赖 ml_dtypes>=0.5；未安装时拒绝执行") from exc
        return np.dtype(ml_dtypes.bfloat16)
    if name in ("float16", "f16"):
        return np.dtype("float16")
    name=aliases.get(name,name)
    if name.startswith("i") and name[1:].isdigit():
        name = "int" + name[1:]
    try:
        result = np.dtype(aliases.get(name, name))
    except TypeError as exc:
        raise Unsupported(f"未支持的数据类型 {name}") from exc
    if result.kind not in "biuf" or result.itemsize > 8:
        raise Unsupported(f"未支持的数据类型 {name}")
    return result
