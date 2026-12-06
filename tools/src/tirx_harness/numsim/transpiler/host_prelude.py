"""Normalize kernel sources: expand tile operations and host-created TensorMaps."""

from __future__ import annotations

import json
from typing import Any

import tvm_ffi

from tvm_tirx import ir
from tvm_tirx.ir import stmt as S
from tvm_tirx.ir.prim import Cast
from tvm_tirx.tirx import Function

from ..errors import UnsupportedTIRxError

from .native_frontend import normalize_host_tensor_maps

_TILE_OPERATIONS = frozenset({"tirx.cuda.tile.apply", "tirx.cuda.tile.ewise"})
# NumSim simulates SM100; a kernel's backend_config may select a later architecture.
_DEFAULT_CUDA_ARCH = "sm_100a"


def _cuda_arch(func: Function) -> str:
    """``backend_config["cuda"]["arch"]`` of the device entry, else of ``func``."""
    configs = [
        statement.attrs["backend_config"]
        for statement in (func.body.seq if func.body is not None else ())
        if isinstance(statement, ir.RegionStmt)
        and str(statement.op.name) in {"tirx.device_entry", "tirx.device_scope"}
        and "backend_config" in statement.attrs
    ]
    if func.attrs is not None and "backend_config" in func.attrs:
        configs.append(func.attrs["backend_config"])
    for config in configs:
        arch = json.loads(str(config)).get("cuda", {}).get("arch")
        if arch is not None:
            return str(arch)
    return _DEFAULT_CUDA_ARCH


def dispatch_tile_operations(func: Function) -> Function:
    """Expand CUDA tile operations into the instructions TIRx's TileDispatch selects."""
    found = []

    def visit(call: ir.Call) -> None:
        if isinstance(call.op, ir.Op) and str(call.op.name) in _TILE_OPERATIONS:
            found.append(call)

    if func.body is not None:
        tvm_ffi.structural_walk(func.body, (ir.Call, visit))
    if not found:
        return func
    import tvm_tirx

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": _cuda_arch(func)}, host="llvm")
    module = tvm_tirx.IRModule({"main": func.with_attr("target", target)})
    return tvm_tirx.tirx.transform.TileDispatch()(module)["main"]


def _is_tmem(var: Any) -> bool:
    return 'scope="tmem"' in str(getattr(var, "ty", ""))


def _tmem_data(expr: Any) -> Any:
    """``X`` for ``Cast(uint32, reinterpret(tensor_data_ptr(X), uint64))`` of a TMEM tensor, else None."""
    if not isinstance(expr, Cast) or str(expr.ty) != "uint32":
        return None
    inner = expr.value
    if not (isinstance(inner, ir.Call) and str(inner.op.name) == "tirx.reinterpret"):
        return None
    data = inner.args[0]
    if (
        isinstance(data, ir.Call)
        and str(data.op.name) == "tirx.tensor_data_ptr"
        and isinstance(data.args[0], ir.Var)
        and _is_tmem(data.args[0])
    ):
        return data.args[0]
    return None


def lower_tmem_views(func: Function) -> Function:
    """Replace each ``X = T.cuda.decl_tmem(addr)`` by a uint32 ``X_addr = addr``.

    After TileDispatch a TMEM tensor is used only through its address; the
    tcgen05 instructions take raw TMEM addresses, which NumSim models. A TMEM
    tensor used any other way stays unsupported."""
    if func.body is None:
        return func
    decls = []

    def collect(stmt: Any) -> None:
        if isinstance(stmt.value, ir.Call) and str(stmt.value.op.name) == "tirx.cuda.decl_tmem":
            decls.append(stmt)

    tvm_ffi.structural_walk(func.body, (S.Bind, collect))
    if not decls:
        return func
    addresses = [(stmt.var, ir.Var(f"{stmt.var.name}_addr", "uint32")) for stmt in decls]

    def address_of(var: Any) -> Any:
        return next(address for tensor, address in addresses if tensor.same_as(var))

    def lower_expr(expr: Any) -> Any:
        def replace(node: Any) -> Any:
            tensor = _tmem_data(node)
            return address_of(tensor) if tensor is not None else node

        return tvm_ffi.structural_map(expr, (Cast, replace), order="pre")

    def lower_decl(stmt: Any) -> Any:
        if isinstance(stmt.value, ir.Call) and str(stmt.value.op.name) == "tirx.cuda.decl_tmem":
            return S.Bind(address_of(stmt.var), lower_expr(stmt.value.args[0]))
        return stmt

    body = lower_expr(tvm_ffi.structural_map(func.body, (S.Bind, lower_decl), order="pre"))
    remaining = []
    tvm_ffi.structural_walk(body, (ir.Var, lambda var: remaining.append(var.name) if _is_tmem(var) else None))
    if remaining:
        raise UnsupportedTIRxError(
            f"TMEM tensors used other than through their address: {sorted(set(remaining))}"
        )
    return func.with_body(body)


def normalize_host_tensor_map_prelude(func: Function) -> Function:
    """Expand tile operations, lower TMEM tensor views to addresses, then promote
    the host TensorMap prelude to implicit typed parameters."""
    if not isinstance(func, Function):
        raise TypeError(f"expected tvm_tirx.tirx.Function, got {type(func).__name__}")
    return normalize_host_tensor_maps(lower_tmem_views(dispatch_tile_operations(func)))


def normalize_transpile_source(source: Any) -> Any:
    """Normalize one PrimFunc or a sequence without changing its container contract."""
    if isinstance(source, list):
        return [normalize_host_tensor_map_prelude(func) for func in source]
    if isinstance(source, tuple):
        return tuple(normalize_host_tensor_map_prelude(func) for func in source)
    return normalize_host_tensor_map_prelude(source)
