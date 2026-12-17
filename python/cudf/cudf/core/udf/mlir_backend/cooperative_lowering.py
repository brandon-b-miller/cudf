# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Lowerings for CooperativeArrayType operations.

Cooperative block reductions (.sum(), .mean(), .min(), .max(), .std(),
.var(), .corr(), .idxmin(), .idxmax()) are compiled once into a single PTX
reduction shim (see cooperative_device_funcs.py). This module emits only
declarations + func.call sites — no bodies — so the MLIR inliner cannot inline
them. Callers link the shim into the kernel by passing
``link=[cooperative_reductions_linkable()]`` to ``cuda.jit``.

Elementwise operations (e.g. ``group['a'] + group['b']``) are lowered directly
to MLIR: thread 0 allocates an aligned ``NRT_MemInfo`` buffer via
``NRT_MemInfo_alloc_aligned`` and broadcasts the data pointer through dynamic
shared memory bytes 0..7; all threads in the block cooperatively compute the
output elements and synchronize. Only thread 0 holds the non-null ``meminfo``
pointer so NRT refcounting runs on thread 0 with zero inter-thread atomic
contention, while non-owning input views carry ``meminfo=null`` on all threads.

Call ``register_cooperative_lowerings()`` to install the lowerings; it is invoked
once at import, but is a single entry point so the registration cost can be
measured or deferred.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import numpy as np
from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import (
    arith,
    func,
    gpu,
    llvm,
    math as mlir_math,
    memref,
    scf,
)
from numba_cuda_mlir._mlir.extras import types as T
from numba_cuda_mlir.extending import lowering_registry as registry
from numba_cuda_mlir.lowering_utilities import (
    GEP_DYNAMIC_INDEX,
    DeferredLowering,
    get_or_insert_function,
)
from numba_cuda_mlir.numba_cuda import types as nb_types
from numba_cuda_mlir.numba_cuda.types.misc import unliteral

from cudf.core.udf.mlir_backend.cooperative_device_funcs import func_name
from cudf.core.udf.mlir_backend.cooperative_types import CooperativeArrayType

if TYPE_CHECKING:
    from collections.abc import Callable

    from numba_cuda_mlir.mlir_lowering import MLIRLower
    from numba_cuda_mlir.numba_cuda.core.ir import Var


# ---------------------------------------------------------------------------
# MLIR type / constant helpers
# ---------------------------------------------------------------------------


def _ptr() -> ir.Type:
    return llvm.PointerType.get()


def _const_i64(val: int) -> ir.Value:
    return arith.constant(T.i64(), val)


def _dtype_mlir_type(dtype) -> ir.Type:
    if dtype == nb_types.float64:
        return ir.F64Type.get()
    elif dtype == nb_types.float32:
        return ir.F32Type.get()
    elif dtype == nb_types.int64:
        return T.i64()
    elif dtype == nb_types.int32:
        return ir.IntegerType.get_signless(32)
    raise NotImplementedError(f"Unsupported dtype {dtype}")


def _dtype_byte_size(dtype) -> int:
    if dtype in (nb_types.float64, nb_types.int64):
        return 8
    elif dtype in (nb_types.float32, nb_types.int32):
        return 4
    raise NotImplementedError(f"Unsupported dtype {dtype}")


def _gep_typed(
    base_ptr: ir.Value, index_i64: ir.Value, elem_mlir_type: ir.Type
) -> ir.Value:
    return llvm.getelementptr(
        _ptr(),
        base_ptr,
        [index_i64],
        [GEP_DYNAMIC_INDEX],
        elem_mlir_type,
        None,
    )


def _convert_elem(
    val: ir.Value, src_ty: ir.Type, dst_ty: ir.Type, *, signed: bool = True
) -> ir.Value:
    """Convert a scalar/element value from ``src_ty`` to ``dst_ty``."""
    if src_ty == dst_ty:
        return val
    src_is_float = isinstance(src_ty, (ir.F32Type, ir.F64Type))
    dst_is_float = isinstance(dst_ty, (ir.F32Type, ir.F64Type))
    if not src_is_float and not dst_is_float:
        if src_ty.width > dst_ty.width:
            return arith.trunci(dst_ty, val)
        return arith.extsi(dst_ty, val) if signed else arith.extui(dst_ty, val)
    if src_is_float and dst_is_float:
        return (
            arith.extf(dst_ty, val)
            if src_ty.width < dst_ty.width
            else arith.truncf(dst_ty, val)
        )
    if not src_is_float and dst_is_float:
        return arith.sitofp(dst_ty, val) if signed else arith.uitofp(dst_ty, val)
    raise NotImplementedError(f"Unsupported conversion {src_ty} -> {dst_ty}")


def _scalar_value_from_var(builder: MLIRLower, s_var: Var) -> tuple[ir.Value, bool]:
    """Load a numeric scalar operand (runtime or Literal) and its signedness."""
    s_ty = builder.get_numba_type(s_var.name)
    if isinstance(s_ty, nb_types.Literal):
        base_ty = unliteral(s_ty)
        mlir_ty = builder.get_mlir_type(base_ty)
        signed = getattr(base_ty, "signed", True)
        return arith.constant(mlir_ty, s_ty.literal_value), signed
    signed = getattr(s_ty, "signed", True)
    return builder.load_var(s_var), signed


# ---------------------------------------------------------------------------
# CooperativeArray struct accessors
# ---------------------------------------------------------------------------


def _ca_struct_type() -> ir.Type:
    return llvm.StructType.get_literal([_ptr(), _ptr(), T.i64(), _ptr()])


def build_cooperative_array(
    meminfo: ir.Value,
    data: ir.Value,
    size_i64: ir.Value,
    index_data: ir.Value | None = None,
) -> ir.Value:
    ty = _ca_struct_type()
    if index_data is None:
        index_data = llvm.ZeroOp(_ptr())
    undef = llvm.UndefOp(ty)
    with_mi = llvm.insertvalue(
        container=undef,
        value=meminfo,
        position=ir.DenseI64ArrayAttr.get([0]),
    )
    with_data = llvm.insertvalue(
        container=with_mi,
        value=data,
        position=ir.DenseI64ArrayAttr.get([1]),
    )
    with_size = llvm.insertvalue(
        container=with_data,
        value=size_i64,
        position=ir.DenseI64ArrayAttr.get([2]),
    )
    return llvm.insertvalue(
        container=with_size,
        value=index_data,
        position=ir.DenseI64ArrayAttr.get([3]),
    )


def ca_extract_data(val: ir.Value) -> ir.Value:
    return llvm.extractvalue(_ptr(), val, [1])


def ca_extract_size(val: ir.Value) -> ir.Value:
    return llvm.extractvalue(T.i64(), val, [2])


def ca_extract_index(val: ir.Value) -> ir.Value:
    return llvm.extractvalue(_ptr(), val, [3])


def _shm_base_ptr3(builder: MLIRLower) -> ir.Value:
    """Extract the dynamic shared memory base as an addr-space-3 ``!llvm.ptr<3>``."""
    shm_base = builder._get_shared_memory_base()
    base_idx = memref.extract_aligned_pointer_as_index(shm_base)
    base_i64 = arith.index_cast(T.i64(), base_idx)
    ptr3_ty = ir.Type.parse("!llvm.ptr<3>")
    return llvm.inttoptr(ptr3_ty, base_i64)


def _shm_base_ptr(builder: MLIRLower) -> ir.Value:
    """Extract the dynamic shared memory base as a valid generic llvm.ptr.

    Uses addrspacecast (cvta.shared) so the resulting pointer is a
    proper generic virtual address, not a raw shared-memory offset.
    """
    return llvm.addrspacecast(_ptr(), _shm_base_ptr3(builder))


# Dtypes with cooperative reduction support.
_SUPPORTED_DTYPES = (
    nb_types.float64,
    nb_types.float32,
    nb_types.int64,
    nb_types.int32,
)


# ---------------------------------------------------------------------------
# Block-cooperative NRT allocation + elementwise ops
# ---------------------------------------------------------------------------


def _coop_nrt_alloc(
    builder: MLIRLower, size_i64: ir.Value, elem_bytes: int
) -> tuple[ir.Value, ir.Value]:
    """Block-cooperatively allocate an NRT-managed buffer of ``size_i64 * elem_bytes``.

    Thread 0 allocates an 8-byte-aligned ``NRT_MemInfo`` via
    ``NRT_MemInfo_alloc_aligned``, publishes the ``data`` pointer through
    dynamic shared memory bytes 0..7 (the reserved broadcast slot), and syncs
    the block. Returns ``(my_meminfo, data_ptr)`` where ``my_meminfo`` is the
    ``NRT_MemInfo*`` on thread 0 and ``null`` on all other threads.
    """
    ptr = _ptr()
    i64 = T.i64()
    i32 = ir.IntegerType.get_signless(32)
    zero_i64 = _const_i64(0)
    one_i64 = _const_i64(1)
    null_ptr = llvm.ZeroOp(ptr)

    tid = arith.index_castui(i64, gpu.thread_id("x"))
    is_t0 = arith.cmpi(arith.CmpIPredicate.eq, tid, zero_i64)
    shm_slot = _shm_base_ptr3(builder)

    alloc_if = scf.IfOp(is_t0, [ptr], has_else=True)
    with ir.InsertionPoint(alloc_if.then_block):
        nbytes = arith.muli(size_i64, _const_i64(elem_bytes))
        alloc_bytes = arith.maxui(nbytes, one_i64)
        align_i32 = arith.constant(i32, 8)
        alloc_ft = ir.FunctionType.get([i64, i32], [ptr])
        alloc_callee = get_or_insert_function(
            "NRT_MemInfo_alloc_aligned", alloc_ft, builder.mlir_gpu_module
        )
        mi = func.call(
            result=[ptr],
            callee=alloc_callee.name.value,
            operands_=[alloc_bytes, align_i32],
        )
        data_ft = ir.FunctionType.get([ptr], [ptr])
        data_callee = get_or_insert_function(
            "NRT_MemInfo_data_fast", data_ft, builder.mlir_gpu_module
        )
        data_t0 = func.call(
            result=[ptr],
            callee=data_callee.name.value,
            operands_=[mi],
        )
        llvm.store(data_t0, shm_slot)
        scf.YieldOp([mi])
    with ir.InsertionPoint(alloc_if.else_block):
        scf.YieldOp([null_ptr])

    my_meminfo = alloc_if.results[0]

    gpu.barrier()
    data_ptr = llvm.load(ptr, shm_slot)
    gpu.barrier()

    return my_meminfo, data_ptr


def _emit_binary_scalar_op(
    op, lhs: ir.Value, rhs: ir.Value, is_float: bool
) -> ir.Value:
    if op is operator.add:
        return arith.addf(lhs, rhs) if is_float else arith.addi(lhs, rhs)
    if op is operator.sub:
        return arith.subf(lhs, rhs) if is_float else arith.subi(lhs, rhs)
    if op is operator.mul:
        return arith.mulf(lhs, rhs) if is_float else arith.muli(lhs, rhs)
    if op is operator.truediv:
        return arith.divf(lhs, rhs)
    raise NotImplementedError(f"Unsupported binary op {op}")


def _emit_unary_scalar_op(
    op, val: ir.Value, out_ty: ir.Type, is_float: bool
) -> ir.Value:
    if op is operator.neg:
        if is_float:
            return arith.negf(val)
        return arith.subi(arith.constant(out_ty, 0), val)
    if op is operator.pos:
        return val
    if op is np.exp:
        return mlir_math.exp(val)
    if op is np.log:
        return mlir_math.log(val)
    if op is np.sqrt:
        return mlir_math.sqrt(val)
    raise NotImplementedError(f"Unsupported unary op {op}")


def _make_lower_coop_binop(op) -> Callable:
    """Lower ``lhs <op> rhs`` for (CA, CA), (CA, scalar), or (scalar, CA)."""

    def _lower(
        builder: MLIRLower, target: Var, args: list[Var], kwargs
    ) -> None:
        lhs_nb_ty = builder.get_numba_type(args[0].name)
        rhs_nb_ty = builder.get_numba_type(args[1].name)
        out_dtype = builder.get_numba_type(target.name).dtype
        out_mlir_ty = _dtype_mlir_type(out_dtype)
        out_is_float = isinstance(out_mlir_ty, (ir.F32Type, ir.F64Type))

        lhs_is_ca = isinstance(lhs_nb_ty, CooperativeArrayType)
        rhs_is_ca = isinstance(rhs_nb_ty, CooperativeArrayType)

        if lhs_is_ca:
            lhs_val = builder.load_var(args[0])
            lhs_data = ca_extract_data(lhs_val)
            lhs_mlir_ty = _dtype_mlir_type(lhs_nb_ty.dtype)
            size = ca_extract_size(lhs_val)
            index_ptr = ca_extract_index(lhs_val)
        else:
            lhs_raw, lhs_signed = _scalar_value_from_var(builder, args[0])
            lhs_scalar = _convert_elem(
                lhs_raw, lhs_raw.type, out_mlir_ty, signed=lhs_signed
            )

        if rhs_is_ca:
            rhs_val = builder.load_var(args[1])
            rhs_data = ca_extract_data(rhs_val)
            rhs_mlir_ty = _dtype_mlir_type(rhs_nb_ty.dtype)
            if not lhs_is_ca:
                size = ca_extract_size(rhs_val)
                index_ptr = ca_extract_index(rhs_val)
        else:
            rhs_raw, rhs_signed = _scalar_value_from_var(builder, args[1])
            rhs_scalar = _convert_elem(
                rhs_raw, rhs_raw.type, out_mlir_ty, signed=rhs_signed
            )

        my_meminfo, out_data = _coop_nrt_alloc(
            builder, size, _dtype_byte_size(out_dtype)
        )

        tid = arith.index_castui(T.i64(), gpu.thread_id("x"))
        bdim = arith.index_castui(T.i64(), gpu.block_dim("x"))

        loop = scf.ForOp(tid, size, bdim)
        with ir.InsertionPoint(loop.body):
            i = loop.induction_variable
            if lhs_is_ca:
                lhs_elem = llvm.load(
                    lhs_mlir_ty, _gep_typed(lhs_data, i, lhs_mlir_ty)
                )
                lhs_conv = _convert_elem(lhs_elem, lhs_mlir_ty, out_mlir_ty)
            else:
                lhs_conv = lhs_scalar

            if rhs_is_ca:
                rhs_elem = llvm.load(
                    rhs_mlir_ty, _gep_typed(rhs_data, i, rhs_mlir_ty)
                )
                rhs_conv = _convert_elem(rhs_elem, rhs_mlir_ty, out_mlir_ty)
            else:
                rhs_conv = rhs_scalar

            res_elem = _emit_binary_scalar_op(
                op, lhs_conv, rhs_conv, out_is_float
            )
            llvm.store(res_elem, _gep_typed(out_data, i, out_mlir_ty))
            scf.YieldOp([])

        # Make all writes to out_data visible across the block and ensure every
        # thread has finished reading operand buffers before any del decref.
        gpu.barrier()

        result = build_cooperative_array(my_meminfo, out_data, size, index_ptr)
        builder.store_var(target, result)

    return _lower


def _make_lower_coop_unary(op) -> Callable:
    """Lower a unary elementwise op on a ``CooperativeArrayType``."""

    def _lower(
        builder: MLIRLower, target: Var, args: list[Var], kwargs
    ) -> None:
        in_val = builder.load_var(args[0])
        in_dtype = builder.get_numba_type(args[0].name).dtype
        out_dtype = builder.get_numba_type(target.name).dtype

        in_mlir_ty = _dtype_mlir_type(in_dtype)
        out_mlir_ty = _dtype_mlir_type(out_dtype)
        out_is_float = isinstance(out_mlir_ty, (ir.F32Type, ir.F64Type))

        in_data = ca_extract_data(in_val)
        size = ca_extract_size(in_val)
        index_ptr = ca_extract_index(in_val)

        my_meminfo, out_data = _coop_nrt_alloc(
            builder, size, _dtype_byte_size(out_dtype)
        )

        tid = arith.index_castui(T.i64(), gpu.thread_id("x"))
        bdim = arith.index_castui(T.i64(), gpu.block_dim("x"))

        loop = scf.ForOp(tid, size, bdim)
        with ir.InsertionPoint(loop.body):
            i = loop.induction_variable
            in_elem = llvm.load(in_mlir_ty, _gep_typed(in_data, i, in_mlir_ty))
            in_conv = _convert_elem(in_elem, in_mlir_ty, out_mlir_ty)
            res_elem = _emit_unary_scalar_op(
                op, in_conv, out_mlir_ty, out_is_float
            )
            llvm.store(res_elem, _gep_typed(out_data, i, out_mlir_ty))
            scf.YieldOp([])

        gpu.barrier()

        result = build_cooperative_array(my_meminfo, out_data, size, index_ptr)
        builder.store_var(target, result)

    return _lower


# ---------------------------------------------------------------------------
# Reduction call sites: a thin declaration + func.call to the outlined shim
# function _coop_<op>_<dtype>. The shared memory base is always the last operand.
# ---------------------------------------------------------------------------


class _CoopDeferredMethodCall(DeferredLowering):
    """Deferred reduction call on a ``CooperativeArray`` that keeps an NRT
    receiver alive across the ``getattr`` -> ``del receiver`` -> ``call`` gap.

    Numba's dead-variable pass inserts ``del $tmp`` immediately after
    ``$m = getattr($tmp, 'sum')`` and *before* ``call $m()``. Capturing the
    receiver SSA value and incref'ing it at ``getattr`` time (then decref'ing
    once the reduction finishes) avoids both premature deallocation and reading
    a zero-filled stack slot for multi-assigned variables.
    """

    def __init__(
        self,
        ca_val: ir.Value,
        ca_type: CooperativeArrayType,
        lowering_function: Callable,
    ):
        self.ca_val = ca_val
        self.ca_type = ca_type
        self.lowering_function = lowering_function

    def __call__(
        self, builder: MLIRLower, target: Var, args: list[Var], kwargs
    ):
        self.lowering_function(
            builder, target, self.ca_val, self.ca_type, args, kwargs
        )
        builder.decref(self.ca_type, self.ca_val)


def _call_reduction(
    builder: MLIRLower,
    op: str,
    dtype,
    operands: list[ir.Value],
    result_ty: ir.Type,
) -> ir.Value:
    """Insert a declaration of ``_coop_<op>_<dtype>`` and call it.

    ``operands`` are the already-materialized MLIR values (data pointer(s), size,
    shared-memory base); the callee signature is inferred from their types.
    """
    ft = ir.FunctionType.get([o.type for o in operands], [result_ty])
    callee = get_or_insert_function(
        func_name(op, dtype), ft, builder.mlir_gpu_module
    )
    return func.call(
        result=[result_ty], callee=callee.name.value, operands_=operands
    )


def _reduction_operands(
    builder: MLIRLower, ca_val: ir.Value
) -> list[ir.Value]:
    """(data, size, shm) \u2014 operands shared by the single-array reductions."""
    return [
        ca_extract_data(ca_val),
        ca_extract_size(ca_val),
        _shm_base_ptr(builder),
    ]


def _lower_sum(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    args: list[Var],
    kwargs,
) -> None:
    dtype = ca_type.dtype
    # pandas promotes integer sums to int64 (overflow-safe); floats keep width.
    acc_ty = (
        T.i64()
        if isinstance(dtype, nb_types.Integer)
        else _dtype_mlir_type(dtype)
    )
    result = _call_reduction(
        builder, "sum", dtype, _reduction_operands(builder, ca_val), acc_ty
    )
    builder.store_var(target, result)


def _lower_mean(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    args: list[Var],
    kwargs,
) -> None:
    dtype = ca_type.dtype
    result = _call_reduction(
        builder,
        "mean",
        dtype,
        _reduction_operands(builder, ca_val),
        ir.F64Type.get(),
    )
    # pandas mean of float32 stays float32; truncate the f64 accumulator.
    if dtype == nb_types.float32:
        result = arith.truncf(ir.F32Type.get(), result)
    builder.store_var(target, result)


def _lower_minmax(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    op: str,
) -> None:
    dtype = ca_type.dtype
    result = _call_reduction(
        builder,
        op,
        dtype,
        _reduction_operands(builder, ca_val),
        _dtype_mlir_type(dtype),
    )
    builder.store_var(target, result)


def _lower_min(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    args: list[Var],
    kwargs,
) -> None:
    _lower_minmax(builder, target, ca_val, ca_type, "min")


def _lower_max(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    args: list[Var],
    kwargs,
) -> None:
    _lower_minmax(builder, target, ca_val, ca_type, "max")


def _lower_std_var(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    op: str,
) -> None:
    dtype = ca_type.dtype
    result = _call_reduction(
        builder,
        op,
        dtype,
        _reduction_operands(builder, ca_val),
        ir.F64Type.get(),
    )
    if dtype == nb_types.float32:
        result = arith.truncf(ir.F32Type.get(), result)
    builder.store_var(target, result)


def _lower_std(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    args: list[Var],
    kwargs,
) -> None:
    _lower_std_var(builder, target, ca_val, ca_type, "std")


def _lower_var(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    args: list[Var],
    kwargs,
) -> None:
    _lower_std_var(builder, target, ca_val, ca_type, "var")


def _lower_corr(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    args: list[Var],
    kwargs,
) -> None:
    rhs_val = builder.load_var(args[0])
    dtype = ca_type.dtype
    operands = [
        ca_extract_data(ca_val),
        ca_extract_data(rhs_val),
        ca_extract_size(ca_val),
        _shm_base_ptr(builder),
    ]
    result = _call_reduction(
        builder, "corr", dtype, operands, ir.F64Type.get()
    )
    builder.store_var(target, result)


def _lower_idx(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    op: str,
) -> None:
    dtype = ca_type.dtype
    operands = [
        ca_extract_data(ca_val),
        ca_extract_index(ca_val),
        ca_extract_size(ca_val),
        _shm_base_ptr(builder),
    ]
    result = _call_reduction(builder, op, dtype, operands, T.i64())
    builder.store_var(target, result)


def _lower_idxmax(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    args: list[Var],
    kwargs,
) -> None:
    _lower_idx(builder, target, ca_val, ca_type, "idxmax")


def _lower_idxmin(
    builder: MLIRLower,
    target: Var,
    ca_val: ir.Value,
    ca_type: CooperativeArrayType,
    args: list[Var],
    kwargs,
) -> None:
    _lower_idx(builder, target, ca_val, ca_type, "idxmin")


# (attribute name -> lowering) for every CooperativeArray reduction.
_REDUCTIONS: tuple[tuple[str, Callable], ...] = (
    ("sum", _lower_sum),
    ("mean", _lower_mean),
    ("min", _lower_min),
    ("max", _lower_max),
    ("std", _lower_std),
    ("var", _lower_var),
    ("corr", _lower_corr),
    ("idxmax", _lower_idxmax),
    ("idxmin", _lower_idxmin),
)


# ---------------------------------------------------------------------------
# Constructor: CooperativeArray(Array, int64) -> CooperativeArrayType
#
# Extracts the base pointer from the memref (including slice offset)
# and builds a non-owning view (meminfo=null).
# ---------------------------------------------------------------------------


def _get_base_ptr_from_memref(array_val: ir.Value) -> ir.Value:
    """Extract the data pointer from a (possibly sliced) memref.

    Strides are intentionally ignored: the group/row columns handed to these
    kernels are backed by libcudf column views of fixed-width types, which have
    no stride concept (element i is always at data + (offset+i)*itemsize), and
    the kernel arg is typed C-contiguous ([::1]) accordingly. So the element
    stride is always 1 and only the slice's start offset (md[1]) matters.
    """
    if not isinstance(array_val.type, ir.MemRefType):
        return array_val
    md = memref.extract_strided_metadata(array_val)
    base_memref = md[0]
    offset = md[1]
    base_idx = memref.extract_aligned_pointer_as_index(base_memref)
    base_i64 = arith.index_cast(T.i64(), base_idx)
    elem_ty = ir.MemRefType(array_val.type).element_type
    if isinstance(elem_ty, ir.IntegerType):
        elem_bytes = elem_ty.width // 8
    elif isinstance(elem_ty, ir.FloatType):
        elem_bytes = elem_ty.width // 8
    else:
        elem_bytes = 8
    offset_i64 = arith.index_cast(T.i64(), offset)
    offset_bytes = arith.muli(offset_i64, _const_i64(elem_bytes))
    data_i64 = arith.addi(base_i64, offset_bytes)
    return llvm.inttoptr(_ptr(), data_i64)


def _register_cooperative_array_constructor() -> None:
    from cudf.core.udf.mlir_backend.cooperative_typing import (
        CooperativeArray as _ctor,
    )

    @registry.lower(_ctor, nb_types.Array, nb_types.Integer)
    def _lower_ctor(builder, target, args, kwargs):
        array_val = builder.load_var(args[0])
        size_val = builder.load_var(args[1])
        from numba_cuda_mlir.lowering_utilities import convert

        size_i64 = convert(size_val, T.i64())
        data_ptr = _get_base_ptr_from_memref(array_val)
        null_ptr = llvm.ZeroOp(_ptr())
        result = build_cooperative_array(null_ptr, data_ptr, size_i64)
        builder.store_var(target, result)

    @registry.lower(_ctor, nb_types.Array, nb_types.Integer, nb_types.Array)
    def _lower_ctor_with_index(builder, target, args, kwargs):
        array_val = builder.load_var(args[0])
        size_val = builder.load_var(args[1])
        index_val = builder.load_var(args[2])
        from numba_cuda_mlir.lowering_utilities import convert

        size_i64 = convert(size_val, T.i64())
        data_ptr = _get_base_ptr_from_memref(array_val)
        index_ptr = _get_base_ptr_from_memref(index_val)
        null_ptr = llvm.ZeroOp(_ptr())
        result = build_cooperative_array(
            null_ptr, data_ptr, size_i64, index_ptr
        )
        builder.store_var(target, result)


# ---------------------------------------------------------------------------
# Registration (single entry point so its cost can be measured/deferred)
# ---------------------------------------------------------------------------


def _register_size(ca_type: CooperativeArrayType) -> None:
    @registry.lower_getattr(ca_type, "size")
    def _lower_size(context, builder, target, value, attr=None):
        builder.store_var(target, ca_extract_size(builder.load_var(value)))


def _register_reduction(
    ca_type: CooperativeArrayType, name: str, lower_fn: Callable
) -> None:
    @registry.lower_getattr(ca_type, name)
    def _lower_attr(context, builder, target, value, attr=None):
        ca_val = builder.load_var(value)
        builder.incref(ca_type, ca_val)
        builder.store_var(
            target, _CoopDeferredMethodCall(ca_val, ca_type, lower_fn)
        )


def register_cooperative_lowerings() -> None:
    """Install .size / reduction getattr lowerings, elementwise ops, and ctor."""
    for dt in _SUPPORTED_DTYPES:
        ca_type = CooperativeArrayType(dt)
        _register_size(ca_type)
        for name, lower_fn in _REDUCTIONS:
            _register_reduction(ca_type, name, lower_fn)
    for op in (operator.add, operator.sub, operator.mul, operator.truediv):
        binop_lower = _make_lower_coop_binop(op)
        registry.lower(op, CooperativeArrayType, CooperativeArrayType)(
            binop_lower
        )
        registry.lower(op, CooperativeArrayType, nb_types.Number)(binop_lower)
        registry.lower(op, nb_types.Number, CooperativeArrayType)(binop_lower)
    for op in (operator.neg, operator.pos, np.exp, np.log, np.sqrt):
        registry.lower(op, CooperativeArrayType)(_make_lower_coop_unary(op))
    _register_cooperative_array_constructor()


register_cooperative_lowerings()
