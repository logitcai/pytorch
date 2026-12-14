from __future__ import annotations

import contextlib
import functools
import itertools
import logging
from pathlib import Path
from typing import Any, TYPE_CHECKING
from unittest.mock import patch

import sympy

import torch
from torch._utils_internal import get_file_path
from torch.utils._cpp_embed_headers import _embed_headers
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.symbol import symbol_is_type, SymT

from .. import ir
from ..codecache import code_hash
from ..loop_body import MemoryUsageType
from ..runtime.benchmarking import benchmarker
from ..runtime.runtime_utils import compile_mps_shader
from ..sizevars import SimplifyIndexing
from ..utils import ceildiv, sympy_index_symbol, sympy_product, sympy_subs
from ..virtualized import V
from .common import CSE, IndentedBuffer, KernelTemplate, RemovedArg
from .mps import DTYPE_TO_METAL, MetalKernel, value_to_metal
from .simd import SIMDScheduling
from .simd_kernel_features import SIMDKernelFeatures


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from ..ops_handler import StoreMode
    from .common import CSEVariable


log = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_SUPPORTED_BM = (16, 32, 64)
_DEFAULT_BN = 64
_DEFAULT_BK = 16
_INT32_MAX = 2147483647


def _tile_warp_grid(bm: int, bn: int) -> tuple[int, int]:
    return (2, 2)


def is_metal_template_buffer(buf: Any) -> bool:
    if isinstance(buf, MetalTemplateBuffer):
        return True
    if isinstance(buf, ir.MultiTemplateBuffer):
        if buf._render_kind == "metal":
            return True
        if buf._render_kind is None:
            return any(isinstance(c, MetalTemplateCaller) for c in buf.choices)
    return False


@functools.lru_cache(maxsize=256)
def _compile_metal_kernel(source: str, kernel_name: str) -> Any:
    lib = compile_mps_shader(source)
    return getattr(lib, kernel_name)


class MetalTemplateBuffer(ir.TemplateBuffer):
    """TemplateBuffer for Metal simdgroup_matrix GEMM kernels."""

    def __init__(
        self,
        layout: ir.Layout,
        inputs: Sequence[ir.IRNode],
        make_kernel_render: Callable[..., Any] | None,
        bm: int,
        bn: int,
        bk: int,
        template_kwargs: dict[str, Any] | None = None,
        mutated_inputs: Iterable[ir.IRNode] | None = None,
    ) -> None:
        super().__init__(
            layout=layout,
            inputs=inputs,
            make_kernel_render=make_kernel_render,
            mutated_inputs=mutated_inputs,
        )
        self.bm = bm
        self.bn = bn
        self.bk = bk
        self.template_kwargs = dict(template_kwargs) if template_kwargs else {}
        if self.name is not None:
            self.epilogue_fusable_outputs = {self.name: self.name}

    def get_outputs(self) -> list[ir.Buffer]:
        return [self, *self.mutation_outputs]

    def __str__(self) -> str:
        return (
            f"MetalTemplateBuffer(layout={self.layout}, "
            f"bm={self.bm}, bn={self.bn}, bk={self.bk})"
        )


def _coord_exprs_equal(expr1: sympy.Expr, expr2: sympy.Expr) -> bool:
    if expr1 == expr2:
        return True
    return V.graph.sizevars.simplify(expr1 - expr2) == 0


def _simplify_at_coord(
    expr: sympy.Expr,
    replacements: dict[sympy.Symbol, sympy.Expr],
    coord_var_ranges: dict[sympy.Symbol, sympy.Expr],
) -> sympy.Expr:
    sub = sympy_subs(expr, replacements)
    return V.graph.sizevars.simplify_with_ranges(sub, coord_var_ranges)


def _decompose_linear_index(
    linear_idx: sympy.Expr, dims: Sequence[sympy.Expr]
) -> list[sympy.Expr]:
    sizevars = V.graph.sizevars
    if len(dims) == 0:
        return []
    if len(dims) == 1:
        return (
            [sympy.S.Zero]
            if sizevars.statically_known_equals(dims[0], 1)
            else [linear_idx]
        )
    strides: list[sympy.Expr] = [sympy.S.One] * len(dims)
    for i in range(len(dims) - 2, -1, -1):
        strides[i] = sympy_product(dims[i + 1 :])
    coords: list[sympy.Expr] = []
    for i, dim in enumerate(dims):
        if sizevars.statically_known_equals(dim, 1):
            coords.append(sympy.S.Zero)
        elif i == 0:
            coords.append(FloorDiv(linear_idx, strides[0]))
        elif i == len(dims) - 1:
            coords.append(ModularIndexing(linear_idx, sympy.S.One, dim))
        else:
            coords.append(ModularIndexing(linear_idx, strides[i], dim))
    return coords


def _epilogue_index_vars_for_node(
    node: Any,
    m_dim: sympy.Expr,
    n_dim: sympy.Expr,
    idx_m: sympy.Symbol,
    idx_n: sympy.Symbol,
) -> tuple[list[sympy.Expr], list[sympy.Expr]] | None:
    body = getattr(node, "_body", None)
    if body is None or body.reduce_vars or len(node._sizes[1]) != 0:
        return None
    iter_ranges = [sympy.sympify(r) for r in body.var_ranges.values()]
    if len(iter_ranges) != len(body.iter_vars):
        return None
    sizevars = V.graph.sizevars
    if len(iter_ranges) == 0:
        if sizevars.statically_known_equals(
            m_dim, 1
        ) and sizevars.statically_known_equals(n_dim, 1):
            return ([], [])
        return None
    if any(sizevars.statically_known_leq(r, 0) for r in iter_ranges):
        return None
    if not sizevars.statically_known_equals(
        sympy_product(iter_ranges), m_dim * n_dim
    ):
        return None
    for split in range(len(iter_ranges) + 1):
        prefix_prod = sympy_product(iter_ranges[:split])
        suffix_prod = sympy_product(iter_ranges[split:])
        if sizevars.statically_known_equals(
            prefix_prod, m_dim
        ) and sizevars.statically_known_equals(suffix_prod, n_dim):
            coords = [
                *_decompose_linear_index(idx_m, iter_ranges[:split]),
                *_decompose_linear_index(idx_n, iter_ranges[split:]),
            ]
            return (coords, [])
    return (_decompose_linear_index(idx_m * n_dim + idx_n, iter_ranges), [])


def _collect_expr_sizevar_symbols(
    expr: Any, sizevar_syms: OrderedSet[sympy.Symbol]
) -> None:
    if not isinstance(expr, sympy.Expr):
        return
    simplified = V.graph.sizevars.simplify(expr)
    for sym in simplified.free_symbols:
        if symbol_is_type(
            sym,
            (
                SymT.UNBACKED_INT,
                SymT.SIZE,
                SymT.PRECOMPUTED_SIZE,
                SymT.UNBACKED_FLOAT,
            ),
        ):
            sizevar_syms.add(sym)


def _count_template_sizevars(template_buf: Any, node1: Any, node2: Any) -> int:
    from ..dependencies import MemoryDep

    sizevar_syms: OrderedSet[sympy.Symbol] = OrderedSet()
    nodes_to_inspect: list[Any] = [template_buf, *template_buf.inputs]
    for node in (*node1.get_nodes(), *node2.get_nodes()):
        if node.is_template():
            continue
        if node.node is not None:
            nodes_to_inspect.append(node.node)
        body = getattr(node, "_body", None)
        if body is not None:
            for expr in body.indexing_exprs.values():
                _collect_expr_sizevar_symbols(expr, sizevar_syms)
            for expr in body.var_ranges.values():
                _collect_expr_sizevar_symbols(expr, sizevar_syms)
        for dep in node.read_writes.reads | node.read_writes.writes:
            if isinstance(dep, MemoryDep):
                _collect_expr_sizevar_symbols(dep.index, sizevar_syms)
                for sz in dep.size:
                    _collect_expr_sizevar_symbols(sz, sizevar_syms)

    for ir_node in nodes_to_inspect:
        for sz in ir_node.get_size():
            _collect_expr_sizevar_symbols(sz, sizevar_syms)
        layout = ir_node.get_layout()
        for st in getattr(layout, "stride", ()):
            _collect_expr_sizevar_symbols(st, sizevar_syms)
        _collect_expr_sizevar_symbols(getattr(layout, "offset", None), sizevar_syms)
    return len(sizevar_syms)


def can_fuse_metal_template_epilogue(
    node1: Any, node2: Any
) -> tuple[bool, str | None]:
    """Validate whether pointwise node2 can fuse as an epilogue into MetalTemplateBuffer node1."""
    from .. import scheduler

    template_buf = node1.get_template_node()
    if not is_metal_template_buffer(template_buf):
        return False, "MPS does not fuse into external templates"
    if node2.is_template():
        return False, "MPS does not fuse into templates as consumers"
    if V.graph.cpp_wrapper:
        return False, "MPS template fusion does not support cpp_wrapper"
    if node2.is_reduction() or node2.has_aliasing_or_mutation():
        return (
            False,
            "Metal template fusion only supports functional pointwise epilogues",
        )

    num_sizevars = _count_template_sizevars(template_buf, node1, node2)
    cap = MetalKernel.max_buffer_args - 1 - num_sizevars
    if cap <= 0 or node1.scheduler.fusion_prevent_too_many_reads_and_writes(
        node1, node2, cap
    ):
        return False, "exceeds Metal max buffer args"

    template_size = template_buf.get_size()
    if len(template_size) != 2:
        return False, "Metal template output must be 2D"
    m_dim, n_dim = (sympy.sympify(s) for s in template_size)
    idx_m = sympy_index_symbol("idx_m")
    idx_n = sympy_index_symbol("idx_n")
    coord_var_ranges = {idx_m: m_dim, idx_n: n_dim}

    with patch.object(ir.FlexibleLayout, "allow_indexing", True):
        tpl_coord_idx = V.graph.sizevars.simplify_with_ranges(
            template_buf.make_indexer()([idx_m, idx_n]),
            coord_var_ranges,
        )
    expected_coord_index: dict[str, sympy.Expr] = {
        template_buf.get_name(): tpl_coord_idx
    }

    for existing in node1.get_nodes():
        if existing.is_template():
            continue
        index_vars = _epilogue_index_vars_for_node(
            existing, m_dim, n_dim, idx_m, idx_n
        )
        if index_vars is None:
            return False, "existing epilogue domain mismatch"
        replacements = dict(zip(existing._body.var_ranges.keys(), index_vars[0]))
        for entry in existing._body.memory_usage[MemoryUsageType.STORE]:
            if entry.buffer_name is not None:
                expected_coord_index[entry.buffer_name] = _simplify_at_coord(
                    existing._body.indexing_exprs[entry.index_name],
                    replacements,
                    coord_var_ranges,
                )

    for n in node2.get_nodes():
        if (
            not isinstance(n, scheduler.SchedulerNode)
            or not isinstance(n.node, ir.ComputedBuffer)
            or not isinstance(n.node.data, ir.Pointwise)
        ):
            return (
                False,
                "Metal template fusion requires pointwise ComputedBuffer epilogue",
            )
        if n.is_reduction() or n.has_aliasing_or_mutation():
            return (
                False,
                "Metal template fusion only supports functional pointwise epilogues",
            )
        body = n._body
        if (
            body.has_op("device_assert_async")
            or body.has_op("check_bounds")
            or bool(body.indirect_vars)
            or any(k.startswith("set_indirect") for k in body.submodules)
            or body.memory_usage[MemoryUsageType.CHECK_BOUNDS]
            or body.memory_usage[MemoryUsageType.STORE_REDUCTION]
        ):
            return (
                False,
                "unsupported op, indirect indexing, or reduction store in Metal template epilogue",
            )

        index_vars = _epilogue_index_vars_for_node(n, m_dim, n_dim, idx_m, idx_n)
        if index_vars is None:
            return (
                False,
                "epilogue iteration domain does not match Metal template (M, N)",
            )
        replacements = dict(zip(body.var_ranges.keys(), index_vars[0]))

        for entry in body.memory_usage[MemoryUsageType.STORE]:
            if entry.mode is not None:
                return (
                    False,
                    f"unsupported store mode {entry.mode} in Metal template epilogue",
                )

        for entry in body.memory_usage[MemoryUsageType.LOAD]:
            if entry.buffer_name in expected_coord_index:
                load_idx = _simplify_at_coord(
                    body.indexing_exprs[entry.index_name],
                    replacements,
                    coord_var_ranges,
                )
                expected = expected_coord_index[entry.buffer_name]
                if not _coord_exprs_equal(load_idx, expected):
                    return (
                        False,
                        f"epilogue read of {entry.buffer_name} is not elementwise-aligned",
                    )

        for entry in body.memory_usage[MemoryUsageType.STORE]:
            if entry.buffer_name is not None:
                expected_coord_index[entry.buffer_name] = _simplify_at_coord(
                    body.indexing_exprs[entry.index_name],
                    replacements,
                    coord_var_ranges,
                )

    return True, None


class MetalTemplateCaller(ir.ChoiceCaller):
    """ChoiceCaller that compiles and benchmarks a MetalTemplateKernel on MPS."""

    supports_epilogue_fusion: bool = True

    def __init__(
        self,
        name: str,
        input_nodes: Sequence[ir.IRNode],
        layout: ir.Layout,
        make_kernel_render: Callable[..., Any],
        bm: int,
        bn: int,
        bk: int,
        has_bias: bool = False,
        alpha: float | int = 1,
        beta: float | int = 1,
        description: str = "",
        preview_src: str | None = None,
        extra_args: tuple[Any, ...] = (),
    ) -> None:
        desc = description or f"metal_mm bm={bm} bn={bn} bk={bk}"
        super().__init__(name, list(input_nodes), layout, desc)  # type: ignore[arg-type]
        self.make_kernel_render = make_kernel_render
        self.bm = bm
        self.bn = bn
        self.bk = bk
        self.has_bias = has_bias
        self.alpha = alpha
        self.beta = beta
        self._preview_src = preview_src
        self._extra_args = tuple(extra_args)

    def _is_valid_config(self) -> bool:
        return (
            self.bm in _SUPPORTED_BM
            and self.bn == _DEFAULT_BN
            and self.bk == _DEFAULT_BK
            and self.layout.device.type == "mps"
            and len(self.layout.size) == 2
        )

    def _prepare_kernel_inputs(self, args: tuple[Any, ...]) -> list[Any]:
        unique_names = list(OrderedSet(node.get_name() for node in self.input_nodes))
        if len(args) == len(unique_names):
            return list(args)
        if len(args) == len(self.input_nodes):
            seen: dict[str, Any] = {}
            for node, arg in zip(self.input_nodes, args):
                seen.setdefault(node.get_name(), arg)
            return [seen[name] for name in unique_names]
        raise ValueError(
            f"Expected {len(unique_names)} or {len(self.input_nodes)} input args, "
            f"got {len(args)}"
        )

    def _get_compiled_fn(self) -> Any:
        if not self._is_valid_config():
            raise ValueError(
                f"Invalid Metal GEMM tile config: bm={self.bm}, bn={self.bn}, bk={self.bk}"
            )
        if self._preview_src is None:
            raise ValueError("Missing standalone Metal source for benchmarking")
        return _compile_metal_kernel(self._preview_src, "generated_kernel")

    def precompile(self) -> None:
        if self._is_valid_config() and self._preview_src is not None:
            _compile_metal_kernel(self._preview_src, "generated_kernel")

    def get_make_kernel_render(self) -> Any:
        return self.make_kernel_render

    def supports_reduction_epilogue(self, epilogue: Any) -> bool:
        return False

    def to_callable(self) -> Callable[..., Any]:
        compiled_fn = self._get_compiled_fn()
        wm, wn = _tile_warp_grid(self.bm, self.bn)
        threads_per_group = wm * wn * 32

        def run(*args: Any, out: torch.Tensor) -> None:
            kernel_inputs = self._prepare_kernel_inputs(args)
            m, n = int(out.shape[0]), int(out.shape[1])
            threads = [
                ceildiv(n, self.bn) * threads_per_group,
                ceildiv(m, self.bm),
                1,
            ]
            group_size = [threads_per_group, 1, 1]
            compiled_fn(
                out,
                *kernel_inputs,
                *self._extra_args,
                threads=threads,
                group_size=group_size,
            )

        return run

    def benchmark(self, *args: Any, out: torch.Tensor) -> float:
        if not self._is_valid_config():
            return float("inf")
        if out.ndim != 2 or out.shape[0] <= 0 or out.shape[1] <= 0:
            return float("inf")
        try:
            fn = self.to_callable()
            return float(benchmarker.benchmark(fn, args, {"out": out}, device="mps"))
        except (SyntaxError, RuntimeError, ValueError, TypeError):
            log.debug(
                "MetalTemplateCaller benchmark failed for %s", self.name, exc_info=True
            )
            return float("inf")

    def output_node(self) -> ir.TensorBox:
        buffer = MetalTemplateBuffer(
            layout=self.layout,
            inputs=self.input_nodes,
            make_kernel_render=self.make_kernel_render,
            bm=self.bm,
            bn=self.bn,
            bk=self.bk,
            template_kwargs={
                "bm": self.bm,
                "bn": self.bn,
                "bk": self.bk,
                "has_bias": self.has_bias,
                "alpha": self.alpha,
                "beta": self.beta,
            },
        )
        if "ktc" in self.annotations:
            buffer.annotations["ktc"] = self.annotations["ktc"]
        return ir.TensorBox.create(buffer)

    def call_name(self) -> str:
        return self.name

    def hash_key(self) -> str:
        src_hash = code_hash(self._preview_src) if self._preview_src else self.name
        return f"metal_mm_{self.bm}x{self.bn}x{self.bk}-{src_hash}"

    def info_dict(self) -> dict[str, ir.PrimitiveInfoType | list[ir.PrimitiveInfoType]]:
        return {
            "backend": "Metal",
            "bm": self.bm,
            "bn": self.bn,
            "bk": self.bk,
            "has_bias": self.has_bias,
        }

    def __str__(self) -> str:
        return f"MetalTemplateCaller({self.name}, bm={self.bm}, bn={self.bn}, bk={self.bk})"


class MetalTemplateKernel(MetalKernel):
    """Metal kernel codegen for simdgroup_matrix tiled GEMM templates."""

    def __init__(
        self,
        kernel_name: str,
        input_nodes: Sequence[ir.IRNode],
        output_node: ir.IRNode,
        bm: int,
        bn: int = _DEFAULT_BN,
        bk: int = _DEFAULT_BK,
        has_bias: bool = False,
        alpha: float | int = 1,
        beta: float | int = 1,
        hint_override: int | None = None,
    ) -> None:
        if bm not in _SUPPORTED_BM or bn != _DEFAULT_BN or bk != _DEFAULT_BK:
            raise ValueError(
                f"Unsupported Metal GEMM tile shape: bm={bm}, bn={bn}, bk={bk}"
            )
        numel = sympy_product(output_node.get_size())
        super().__init__(
            {"x": numel, "r0_": sympy.S.One},
            features=SIMDKernelFeatures([], numel),
        )
        self.hint_override = hint_override
        self.kernel_name = kernel_name
        self.input_nodes = list(input_nodes)
        self.output_node = output_node
        self.bm = bm
        self.bn = bn
        self.bk = bk
        self.wm, self.wn = _tile_warp_grid(bm, bn)
        self.num_sg = self.wm * self.wn
        self.has_bias = has_bias
        self.alpha = alpha
        self.beta = beta
        self.store_output_fusion_allowed_inputs: OrderedSet[str] = OrderedSet()
        self.load_input_fusion_allowed_inputs: OrderedSet[str] = OrderedSet()
        self.load_input_fused_inputs: OrderedSet[str] = OrderedSet()
        self.store_output_fused_inputs: OrderedSet[str] = OrderedSet()
        self._in_epilogue_codegen: bool = False
        self._epilogue_local_vars: dict[str, CSEVariable] = {}
        self._epilogue_coord_var_ranges: dict[sympy.Symbol, sympy.Expr] = {}
        self._epilogue_expected_coord_index: dict[str, sympy.Expr] = {}
        self._epilogue_buffer_dtypes: dict[str, torch.dtype] = {}
        self._epilogue_nodes: Sequence[Any] | None = None
        self._flag_template_buffer_has_other_users: bool | None = None

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        if self._in_epilogue_codegen and name in self._epilogue_local_vars:
            expected = self._epilogue_expected_coord_index.get(name)
            if expected is not None:
                simplified = V.graph.sizevars.simplify_with_ranges(
                    index, self._epilogue_coord_var_ranges
                )
                if not _coord_exprs_equal(simplified, expected):
                    raise RuntimeError(
                        f"MetalTemplateKernel epilogue load of {name} at {simplified} "
                        f"does not match template coordinate {expected}"
                    )
            return self._epilogue_local_vars[name]
        if self._in_epilogue_codegen:
            self._epilogue_buffer_dtypes[name] = V.graph.get_dtype(name)
        return super().load(name, index)

    def store(
        self,
        name: str,
        index: sympy.Expr,
        value: CSEVariable,
        mode: StoreMode = None,
    ) -> None:
        if self._in_epilogue_codegen:
            if mode is not None:
                raise RuntimeError(
                    f"Unsupported store mode {mode} in MetalTemplateKernel epilogue"
                )
            self._epilogue_local_vars[name] = value
            self._epilogue_buffer_dtypes[name] = V.graph.get_dtype(name)
            if name in self.removed_buffers or name in V.graph.removed_buffers:
                return
        super().store(name, index, value, mode=mode)

    def _bias_index_args(
        self, bias_node: ir.IRNode, row_sym: sympy.Expr, col_sym: sympy.Expr
    ) -> list[sympy.Expr]:
        bias_size = bias_node.get_size()
        sizevars = V.graph.sizevars
        if len(bias_size) == 1:
            if sizevars.statically_known_equals(bias_size[0], 1):
                return [sympy.S.Zero]
            return [col_sym]
        if len(bias_size) == 2:
            r_idx = (
                sympy.S.Zero
                if sizevars.statically_known_equals(bias_size[0], 1)
                else row_sym
            )
            c_idx = (
                sympy.S.Zero
                if sizevars.statically_known_equals(bias_size[1], 1)
                else col_sym
            )
            return [r_idx, c_idx]
        raise ValueError(f"Unsupported bias rank {len(bias_size)}: {bias_size}")

    def _lower_epilogue_nodes(
        self,
        template_node: Any,
        ep_list: Sequence[Any],
        m_dim: sympy.Expr,
        n_dim: sympy.Expr,
        keep_template_output: bool,
    ) -> str:
        out_name = self.output_node.get_name()
        if not keep_template_output:
            self.removed_buffers.add(out_name)

        if V.graph.scheduler is not None:
            fused_names: OrderedSet[str] = OrderedSet()
            if template_node is not None and hasattr(template_node, "get_nodes"):
                fused_names.update(n.get_name() for n in template_node.get_nodes())
            elif out_name in V.graph.scheduler.name_to_buf:
                fused_names.add(
                    V.graph.scheduler.name_to_buf[out_name].defining_op_name()
                )
            for ep in ep_list:
                fused_names.add(ep.get_name())
            for ep in ep_list:
                for buf_name in ep.get_buffer_names():
                    if (
                        buf_name not in self.must_keep_buffers
                        and buf_name not in self.args.input_buffers
                        and V.graph.scheduler.can_buffer_be_removed_through_fusion(
                            buf_name, fused_names
                        )
                    ):
                        self.removed_buffers.add(buf_name)

        idx_m = sympy_index_symbol("idx_m")
        idx_n = sympy_index_symbol("idx_n")
        coord_var_ranges = {idx_m: m_dim, idx_n: n_dim}
        with patch.object(ir.FlexibleLayout, "allow_indexing", True):
            tpl_coord_idx = V.graph.sizevars.simplify_with_ranges(
                self.output_node.make_indexer()([idx_m, idx_n]),
                coord_var_ranges,
            )
        expected_coord_index: dict[str, sympy.Expr] = {out_name: tpl_coord_idx}

        epilogue_code = IndentedBuffer()
        kernel_ctx: contextlib.AbstractContextManager[Any] = (
            contextlib.nullcontext() if V.kernel is self else self
        )
        with kernel_ctx:
            epilogue_cse = CSE(
                prefix=self.newvar_prefix,
                suffix=self.suffix,
                name_prefix="ep",
            )
            acc_cse_var = epilogue_cse.namedvar("acc_val", dtype=torch.float32)
            epilogue_cse.store_cache[out_name] = acc_cse_var

            prev_cse = self.cse
            prev_in_epilogue = self._in_epilogue_codegen
            prev_local_vars = self._epilogue_local_vars
            prev_coord_ranges = self._epilogue_coord_var_ranges
            prev_expected_coord = self._epilogue_expected_coord_index
            prev_epilogue_buffer_dtypes = dict(self._epilogue_buffer_dtypes)
            self.cse = epilogue_cse
            self._in_epilogue_codegen = True
            self._epilogue_local_vars = {out_name: acc_cse_var}
            self._epilogue_coord_var_ranges = coord_var_ranges
            self._epilogue_expected_coord_index = expected_coord_index
            try:
                epilogue_code.writeline("{")
                with epilogue_code.indent():
                    epilogue_code.writeline("long idx_m = global_row;")
                    epilogue_code.writeline("long idx_n = global_col;")
                    for ep_node in ep_list:
                        if bool(ep_node._body.indirect_vars) or any(
                            k.startswith("set_indirect")
                            for k in ep_node._body.submodules
                        ):
                            raise RuntimeError(
                                f"Indirect indexing in {ep_node.get_name()} is not "
                                "supported in MetalTemplateKernel epilogue"
                            )
                        index_vars = _epilogue_index_vars_for_node(
                            ep_node, m_dim, n_dim, idx_m, idx_n
                        )
                        if index_vars is None:
                            raise RuntimeError(
                                f"Epilogue node {ep_node.get_name()} domain does not "
                                f"match MetalTemplateBuffer shape ({m_dim}, {n_dim})"
                            )
                        replacements = dict(
                            zip(ep_node._body.var_ranges.keys(), index_vars[0])
                        )
                        for entry in ep_node._body.memory_usage[MemoryUsageType.LOAD]:
                            if entry.buffer_name in expected_coord_index:
                                load_idx = _simplify_at_coord(
                                    ep_node._body.indexing_exprs[entry.index_name],
                                    replacements,
                                    coord_var_ranges,
                                )
                                expected = expected_coord_index[entry.buffer_name]
                                if not _coord_exprs_equal(load_idx, expected):
                                    raise RuntimeError(
                                        f"Epilogue read of {entry.buffer_name} at "
                                        f"{load_idx} does not match template "
                                        f"coordinate {expected}"
                                    )

                        SIMDScheduling._prepare_loop_body(ep_node._body)
                        with (
                            V.set_ops_handler(
                                SimplifyIndexing(V.get_ops_handler(), coord_var_ranges)
                            ),
                            V.kernel.set_current_node(ep_node),
                        ):
                            ep_node._body(*index_vars)

                        for entry in ep_node._body.memory_usage[MemoryUsageType.STORE]:
                            if entry.buffer_name is not None:
                                expected_coord_index[entry.buffer_name] = (
                                    _simplify_at_coord(
                                        ep_node._body.indexing_exprs[entry.index_name],
                                        replacements,
                                        coord_var_ranges,
                                    )
                                )

                        epilogue_code.splice(self.loads)
                        epilogue_code.splice(self.compute)
                        epilogue_code.splice(self.stores)
                        self.loads.clear()
                        self.compute.clear()
                        self.stores.clear()
                epilogue_code.writeline("}")
                return epilogue_code.getvalue()
            except Exception:
                self._epilogue_buffer_dtypes = prev_epilogue_buffer_dtypes
                raise
            finally:
                self.cse = prev_cse
                self._in_epilogue_codegen = prev_in_epilogue
                self._epilogue_local_vars = prev_local_vars
                self._epilogue_coord_var_ranges = prev_coord_ranges
                self._epilogue_expected_coord_index = prev_expected_coord

    def _emit_point_epilogue_and_store(
        self,
        *,
        out_ptr: str,
        out_index_str: str,
        out_metal_t: str,
        bias_ptr: str,
        bias_index_str: str,
        keep_template_output: bool,
        epilogue_src: str,
    ) -> IndentedBuffer:
        code = IndentedBuffer()
        if self.alpha != 1:
            alpha_str = value_to_metal(float(self.alpha))
            code.writeline(f"acc_val = acc_val * static_cast<float>({alpha_str});")
        if self.has_bias and self.beta != 0:
            code.writeline(
                f"float bias_val = static_cast<float>({bias_ptr}[{bias_index_str}]);"
            )
            if self.beta == 1:
                code.writeline("acc_val = acc_val + bias_val;")
            else:
                beta_str = value_to_metal(float(self.beta))
                code.writeline(
                    f"acc_val = acc_val + static_cast<float>({beta_str}) * bias_val;"
                )
        if keep_template_output:
            code.writeline(
                f"{out_ptr}[{out_index_str}] = static_cast<{out_metal_t}>(acc_val);"
            )
        if epilogue_src:
            if out_metal_t != "float":
                code.writeline(
                    f"acc_val = static_cast<float>(static_cast<{out_metal_t}>(acc_val));"
                )
            code.splice(epilogue_src)
        return code

    def _emit_simdgroup_gemm_body(
        self,
        *,
        mat_metal_t: str,
        a_ptr: str,
        b_ptr: str,
        a_index_str: str,
        b_index_str: str,
        a_row_major: bool,
        b_row_major: bool,
        point_epilogue_code: IndentedBuffer,
    ) -> IndentedBuffer:
        bm, bn, bk = self.bm, self.bn, self.bk
        wm, wn, num_sg = self.wm, self.wn, self.num_sg
        threads_per_group = num_sg * 32
        sg_m = bm // wm
        sg_n = bn // wn
        tm = sg_m // 8
        tn = sg_n // 8
        # kMatmulTilePad = 8 avoids threadgroup memory bank conflicts (Matmul.h).
        lda = bk + 8
        ldb = bn + 8

        code = IndentedBuffer()
        code.writeline(f"const uint warp_m = (sg_id / {wn}u) * {sg_m}u;")
        code.writeline(f"const uint warp_n = (sg_id % {wn}u) * {sg_n}u;")
        code.writeline(f"threadgroup {mat_metal_t} As[{bm}][{lda}];")
        code.writeline(f"threadgroup {mat_metal_t} Bs[{bk}][{ldb}];")
        code.writeline(f"metal::simdgroup_matrix<float, 8, 8> acc[{tm}][{tn}];")
        code.writeline(f"for (int mi = 0; mi < {tm}; ++mi) {{")
        with code.indent():
            code.writeline(f"for (int ni = 0; ni < {tn}; ++ni) {{")
            with code.indent():
                code.writeline(
                    "acc[mi][ni] = metal::simdgroup_matrix<float, 8, 8>(0.0f);"
                )
            code.writeline("}")
        code.writeline("}")

        code.writeline(f"for (long k_start = 0; k_start < K; k_start += {bk}) {{")
        with code.indent():
            code.writeline(
                "metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);"
            )
            code.writeline(
                f"for (uint i = tid; i < {bm * bk}u; i += {threads_per_group}u) {{"
            )
            with code.indent():
                if a_row_major:
                    code.writeline(f"uint r = i / {bk}u;")
                    code.writeline(f"uint c = i % {bk}u;")
                else:
                    code.writeline(f"uint r = i % {bm}u;")
                    code.writeline(f"uint c = i / {bm}u;")
                code.writeline("long global_row = static_cast<long>(block_m + r);")
                code.writeline("long global_k = k_start + static_cast<long>(c);")
                code.writeline(
                    f"As[r][c] = (global_row < M && global_k < K) "
                    f"? static_cast<{mat_metal_t}>({a_ptr}[{a_index_str}]) "
                    f": static_cast<{mat_metal_t}>(0);"
                )
            code.writeline("}")

            code.writeline(
                f"for (uint i = tid; i < {bk * bn}u; i += {threads_per_group}u) {{"
            )
            with code.indent():
                if b_row_major:
                    code.writeline(f"uint r = i / {bn}u;")
                    code.writeline(f"uint c = i % {bn}u;")
                else:
                    code.writeline(f"uint r = i % {bk}u;")
                    code.writeline(f"uint c = i / {bk}u;")
                code.writeline("long global_k = k_start + static_cast<long>(r);")
                code.writeline("long global_col = static_cast<long>(block_n + c);")
                code.writeline(
                    f"Bs[r][c] = (global_k < K && global_col < N) "
                    f"? static_cast<{mat_metal_t}>({b_ptr}[{b_index_str}]) "
                    f": static_cast<{mat_metal_t}>(0);"
                )
            code.writeline("}")

            code.writeline(
                "metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);"
            )
            code.writeline(f"for (int kk = 0; kk < {bk}; kk += 8) {{")
            with code.indent():
                code.writeline(
                    f"metal::simdgroup_matrix<{mat_metal_t}, 8, 8> a_frag[{tm}];"
                )
                code.writeline(
                    f"metal::simdgroup_matrix<{mat_metal_t}, 8, 8> b_frag[{tn}];"
                )
                code.writeline(f"for (int mi = 0; mi < {tm}; ++mi) {{")
                with code.indent():
                    code.writeline(
                        f"metal::simdgroup_load(a_frag[mi], &As[warp_m + mi * 8][kk], {lda});"
                    )
                code.writeline("}")
                code.writeline(f"for (int ni = 0; ni < {tn}; ++ni) {{")
                with code.indent():
                    code.writeline(
                        f"metal::simdgroup_load(b_frag[ni], &Bs[kk][warp_n + ni * 8], {ldb});"
                    )
                code.writeline("}")
                code.writeline(f"for (int mi = 0; mi < {tm}; ++mi) {{")
                with code.indent():
                    code.writeline(f"for (int ni = 0; ni < {tn}; ++ni) {{")
                    with code.indent():
                        code.writeline(
                            "metal::simdgroup_multiply_accumulate("
                            "acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);"
                        )
                    code.writeline("}")
                code.writeline("}")
            code.writeline("}")
        code.writeline("}")

        code.writeline("const uint quad = simd_lid / 4u;")
        code.writeline("const uint frag_m = (quad & 4u) + ((simd_lid / 2u) % 4u);")
        code.writeline("const uint frag_n = (quad & 2u) * 2u + (simd_lid % 2u) * 2u;")
        code.writeline(f"for (int mi = 0; mi < {tm}; ++mi) {{")
        with code.indent():
            code.writeline(
                "long global_row = static_cast<long>(block_m + warp_m + mi * 8u + frag_m);"
            )
            code.writeline("if (global_row >= M) {")
            with code.indent():
                code.writeline("continue;")
            code.writeline("}")
            code.writeline(f"for (int ni = 0; ni < {tn}; ++ni) {{")
            with code.indent():
                code.writeline("for (int elem = 0; elem < 2; ++elem) {")
                with code.indent():
                    code.writeline(
                        "long global_col = static_cast<long>(block_n + warp_n + ni * 8u + frag_n + elem);"
                    )
                    code.writeline("if (global_col < N) {")
                    with code.indent():
                        code.writeline(
                            "float acc_val = acc[mi][ni].thread_elements()[elem];"
                        )
                        code.splice(point_epilogue_code)
                    code.writeline("}")
                code.writeline("}")
            code.writeline("}")
        code.writeline("}")
        return code

    def _emit_mpp_gemm_body(
        self,
        *,
        mat_metal_t: str,
        a_ptr: str,
        b_ptr: str,
        a_base_str: str,
        b_base_str: str,
        a_st_m_str: str,
        a_st_k_str: str,
        b_st_k_str: str,
        b_st_n_str: str,
        ta: bool,
        tb: bool,
        point_epilogue_code: IndentedBuffer,
    ) -> IndentedBuffer:
        bm, bn, num_sg = self.bm, self.bn, self.num_sg
        ta_str = "true" if ta else "false"
        tb_str = "true" if tb else "false"
        relaxed_str = "false" if mat_metal_t == "float" else "true"
        if ta:
            a_ext_str = "metal::dextents<int32_t, 2>(tile_rows, static_cast<int>(K))"
            a_str_arr = f"metal::array<int32_t, 2>{{1, static_cast<int>({a_st_k_str})}}"
        else:
            a_ext_str = "metal::dextents<int32_t, 2>(static_cast<int>(K), tile_rows)"
            a_str_arr = f"metal::array<int32_t, 2>{{1, static_cast<int>({a_st_m_str})}}"
        if tb:
            b_ext_str = "metal::dextents<int32_t, 2>(static_cast<int>(K), tile_cols)"
            b_str_arr = f"metal::array<int32_t, 2>{{1, static_cast<int>({b_st_n_str})}}"
        else:
            b_ext_str = "metal::dextents<int32_t, 2>(tile_cols, static_cast<int>(K))"
            b_str_arr = f"metal::array<int32_t, 2>{{1, static_cast<int>({b_st_k_str})}}"

        code = IndentedBuffer()
        code.writeline("(void)tid;")
        code.writeline("(void)sg_id;")
        code.writeline("(void)simd_lid;")
        code.writeline(
            "if (static_cast<long>(block_m) >= M || static_cast<long>(block_n) >= N) {"
        )
        with code.indent():
            code.writeline("return;")
        code.writeline("}")
        code.writeline("constexpr auto mpp_desc = mpp::tensor_ops::matmul2d_descriptor(")
        with code.indent():
            code.writeline(f"{bm}, {bn}, static_cast<int>(metal::dynamic_extent),")
            code.writeline(f"{ta_str}, {tb_str}, {relaxed_str},")
            code.writeline("mpp::tensor_ops::matmul2d_descriptor::mode::multiply);")
        code.writeline(
            f"mpp::tensor_ops::matmul2d<mpp_desc, metal::execution_simdgroups<{num_sg}>> mpp_op;"
        )
        code.writeline(
            f"const int tile_rows = static_cast<int>(metal::min(static_cast<long>({bm}), M - static_cast<long>(block_m)));"
        )
        code.writeline(
            f"const int tile_cols = static_cast<int>(metal::min(static_cast<long>({bn}), N - static_cast<long>(block_n)));"
        )
        code.writeline(
            f"metal::tensor<device {mat_metal_t}, metal::dextents<int32_t, 2>, metal::tensor_inline> mpp_a("
        )
        with code.indent():
            code.writeline(
                f"const_cast<device {mat_metal_t}*>({a_ptr} + ({a_base_str}) + static_cast<long>(block_m) * ({a_st_m_str})),"
            )
            code.writeline(f"{a_ext_str},")
            code.writeline(f"{a_str_arr});")
        code.writeline(
            f"metal::tensor<device {mat_metal_t}, metal::dextents<int32_t, 2>, metal::tensor_inline> mpp_b("
        )
        with code.indent():
            code.writeline(
                f"const_cast<device {mat_metal_t}*>({b_ptr} + ({b_base_str}) + static_cast<long>(block_n) * ({b_st_n_str})),"
            )
            code.writeline(f"{b_ext_str},")
            code.writeline(f"{b_str_arr});")
        code.writeline(
            "auto mpp_acc = mpp_op.template get_destination_cooperative_tensor<decltype(mpp_a), decltype(mpp_b), float>();"
        )
        code.writeline("if (K == 0) {")
        with code.indent():
            code.writeline("#pragma clang loop unroll(full)")
            code.writeline("for (uint16_t i = 0; i < mpp_acc.get_capacity(); ++i) {")
            with code.indent():
                code.writeline("mpp_acc[i] = 0.0f;")
            code.writeline("}")
        code.writeline("} else {")
        with code.indent():
            code.writeline("mpp_op.run(mpp_a, mpp_b, mpp_acc);")
        code.writeline("}")
        code.writeline("#pragma clang loop unroll(full)")
        code.writeline("for (uint16_t i = 0; i < mpp_acc.get_capacity(); ++i) {")
        with code.indent():
            code.writeline("if (!mpp_acc.is_valid_element(i)) {")
            with code.indent():
                code.writeline("continue;")
            code.writeline("}")
            code.writeline("auto mpp_coord = mpp_acc.get_multidimensional_index(i);")
            code.writeline(
                "long global_col = static_cast<long>(block_n) + static_cast<long>(mpp_coord[0]);"
            )
            code.writeline(
                "long global_row = static_cast<long>(block_m) + static_cast<long>(mpp_coord[1]);"
            )
            code.writeline("if (global_row < M && global_col < N) {")
            with code.indent():
                code.writeline("float acc_val = mpp_acc[i];")
                code.splice(point_epilogue_code)
            code.writeline("}")
        code.writeline("}")
        return code

    def render_metal_source(
        self,
        template_node: Any = None,
        epilogue_nodes: Sequence[Any] | None = None,
        flag_template_buffer_has_other_users: bool | None = None,
    ) -> str:
        self._epilogue_buffer_dtypes = {}
        if self.has_bias:
            if len(self.input_nodes) != 3:
                raise ValueError(
                    f"Expected 3 input nodes for addmm, got {len(self.input_nodes)}"
                )
            bias_node, a_node, b_node = self.input_nodes
        else:
            if len(self.input_nodes) != 2:
                raise ValueError(
                    f"Expected 2 input nodes for mm, got {len(self.input_nodes)}"
                )
            bias_node = None
            a_node, b_node = self.input_nodes

        ep_list = (
            [n for ep in epilogue_nodes for n in ep.get_nodes()]
            if epilogue_nodes
            else []
        )

        out_name = self.output_node.get_name()
        out_dtype = self.output_node.get_dtype()
        out_metal_t = DTYPE_TO_METAL[out_dtype]

        if not ep_list:
            keep_template_output = True
        elif flag_template_buffer_has_other_users is not None:
            keep_template_output = bool(flag_template_buffer_has_other_users)
        elif V.graph.scheduler is not None:
            fused_names: OrderedSet[str] = OrderedSet(n.get_name() for n in ep_list)
            if template_node is not None and hasattr(template_node, "get_nodes"):
                fused_names.update(n.get_name() for n in template_node.get_nodes())
            elif out_name in V.graph.scheduler.name_to_buf:
                fused_names.add(
                    V.graph.scheduler.name_to_buf[out_name].defining_op_name()
                )
            keep_template_output = (
                not V.graph.scheduler.can_buffer_be_removed_through_fusion(
                    out_name, fused_names
                )
            )
        else:
            keep_template_output = False

        buffer_dtypes: dict[str, torch.dtype] = {out_name: out_dtype}
        out_ptr = ""
        if keep_template_output:
            out_ptr = self.args.output(out_name)

        bias_ptr = ""
        if bias_node is not None:
            bias_ptr = self.args.input(bias_node.get_name())
            buffer_dtypes[bias_node.get_name()] = bias_node.get_dtype()
        a_ptr = self.args.input(a_node.get_name())
        buffer_dtypes[a_node.get_name()] = a_node.get_dtype()
        b_ptr = self.args.input(b_node.get_name())
        buffer_dtypes[b_node.get_name()] = b_node.get_dtype()

        row_sym = sympy_index_symbol("global_row")
        col_sym = sympy_index_symbol("global_col")
        k_sym = sympy_index_symbol("global_k")

        a_dtype = a_node.get_dtype()
        b_dtype = b_node.get_dtype()
        can_emit_mpp = (
            a_dtype == b_dtype
            and a_dtype in _SUPPORTED_DTYPES
            and torch.backends.mps.is_mpp_available()
        )
        ta = False
        tb = False
        a_base_str = ""
        b_base_str = ""
        a_st_m_str = ""
        a_st_k_str = ""
        b_st_k_str = ""
        b_st_n_str = ""

        with patch.object(ir.FlexibleLayout, "allow_indexing", True):
            m_dim, k_dim = a_node.get_size()
            _, n_dim = b_node.get_size()
            a_stride = a_node.get_stride()
            b_stride = b_node.get_stride()
            a_index_str = self.index_to_str(a_node.make_indexer()([row_sym, k_sym]))
            b_index_str = self.index_to_str(b_node.make_indexer()([k_sym, col_sym]))
            out_index_str = (
                self.index_to_str(self.output_node.make_indexer()([row_sym, col_sym]))
                if keep_template_output
                else ""
            )
            bias_index_str = ""
            if bias_node is not None:
                bias_idx_args = self._bias_index_args(bias_node, row_sym, col_sym)
                bias_index_str = self.index_to_str(
                    bias_node.make_indexer()(bias_idx_args)
                )
            m_str = self.index_to_str(sympy.sympify(m_dim))
            n_str = self.index_to_str(sympy.sympify(n_dim))
            k_str = self.index_to_str(sympy.sympify(k_dim))

            if can_emit_mpp:
                if len(a_stride) != 2 or len(b_stride) != 2:
                    can_emit_mpp = False
                elif not all(
                    V.graph.sizevars.statically_known_geq(st, 0)
                    for st in (*a_stride, *b_stride)
                ):
                    can_emit_mpp = False
                else:
                    if V.graph.sizevars.statically_known_equals(a_stride[1], 1):
                        ta = False
                    elif V.graph.sizevars.statically_known_equals(a_stride[0], 1):
                        ta = True
                    else:
                        can_emit_mpp = False
                    if can_emit_mpp:
                        if V.graph.sizevars.statically_known_equals(b_stride[1], 1):
                            tb = False
                        elif V.graph.sizevars.statically_known_equals(b_stride[0], 1):
                            tb = True
                        else:
                            can_emit_mpp = False

            if can_emit_mpp:
                a_base_expr = a_node.make_indexer()([sympy.S.Zero, sympy.S.Zero])
                a_full_expr = a_node.make_indexer()([row_sym, k_sym])
                b_base_expr = b_node.make_indexer()([sympy.S.Zero, sympy.S.Zero])
                b_full_expr = b_node.make_indexer()([k_sym, col_sym])
                if (
                    sympy.simplify(
                        a_full_expr
                        - (a_base_expr + row_sym * a_stride[0] + k_sym * a_stride[1])
                    )
                    != 0
                    or sympy.simplify(
                        b_full_expr
                        - (b_base_expr + k_sym * b_stride[0] + col_sym * b_stride[1])
                    )
                    != 0
                ):
                    can_emit_mpp = False
                else:
                    a_base_str = self.index_to_str(sympy.sympify(a_base_expr))
                    b_base_str = self.index_to_str(sympy.sympify(b_base_expr))
                    a_st_m_str = self.index_to_str(sympy.sympify(a_stride[0]))
                    a_st_k_str = self.index_to_str(sympy.sympify(a_stride[1]))
                    b_st_k_str = self.index_to_str(sympy.sympify(b_stride[0]))
                    b_st_n_str = self.index_to_str(sympy.sympify(b_stride[1]))

        epilogue_src = ""
        if ep_list:
            epilogue_src = self._lower_epilogue_nodes(
                template_node,
                ep_list,
                sympy.sympify(m_dim),
                sympy.sympify(n_dim),
                keep_template_output,
            )

        bm, bn = self.bm, self.bn
        threads_per_group = self.num_sg * 32
        a_row_major = V.graph.sizevars.statically_known_equals(a_stride[1], 1)
        b_row_major = V.graph.sizevars.statically_known_equals(b_stride[1], 1)
        if a_dtype == b_dtype and a_dtype in _SUPPORTED_DTYPES:
            mat_metal_t = DTYPE_TO_METAL[a_dtype]
        else:
            mat_metal_t = "float"

        mpp_statically_fits = False
        if can_emit_mpp:
            self.headers.add("common")
            k_max_idx = sympy.Max(sympy.sympify(k_dim) - 1, 0)
            fit_exprs = (
                m_dim,
                n_dim,
                k_dim,
                a_stride[0],
                a_stride[1],
                b_stride[0],
                b_stride[1],
                (bm - 1) * a_stride[0] + k_max_idx * a_stride[1],
                k_max_idx * b_stride[0] + (bn - 1) * b_stride[1],
            )
            mpp_statically_fits = all(
                V.graph.sizevars.statically_known_leq(expr, _INT32_MAX)
                for expr in fit_exprs
            )

        code = IndentedBuffer()
        for header in sorted(self.headers):
            code.writeline(f"#include <c10/metal/{header}.h>")
        if can_emit_mpp:
            code.writeline("#if C10_METAL_HAS_MPP")
            code.writeline(
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>"
            )
            code.writeline("#include <metal_cooperative_tensor>")
            code.writeline("#endif")

        code.writeline(f"[[max_total_threads_per_threadgroup({threads_per_group})]]")
        code.writeline(f"kernel void {self.kernel_name}(")
        with code.indent():
            for outer, inner in self.args.output_buffers.items():
                if outer in self.removed_buffers or isinstance(inner, RemovedArg):
                    continue
                buf_dtype = (
                    buffer_dtypes.get(outer)
                    or self._epilogue_buffer_dtypes.get(outer)
                    or V.graph.get_dtype(outer)
                )
                code.writeline(f"device {DTYPE_TO_METAL[buf_dtype]}* {inner},")
            for outer, inner in self.args.input_buffers.items():
                if outer in self.removed_buffers or isinstance(inner, RemovedArg):
                    continue
                buf_dtype = (
                    buffer_dtypes.get(outer)
                    or self._epilogue_buffer_dtypes.get(outer)
                    or V.graph.get_dtype(outer)
                )
                if buf_dtype == torch.float64:
                    outer_buf = V.graph.try_get_buffer(outer)
                    if outer_buf is None or outer_buf.get_size() != []:
                        raise RuntimeError("float64 is not supported by MPS")
                    in_metal_t = "float"
                else:
                    in_metal_t = DTYPE_TO_METAL[buf_dtype]
                addr_space = (
                    "constant"
                    if buf_dtype == torch.float64
                    or V.graph.is_zero_dim_cpu_buffer(outer)
                    else "device const"
                )
                code.writeline(f"{addr_space} {in_metal_t}* {inner},")
            for sizevar_name in self.args.sizevars.values():
                code.writeline(f"constant long& {sizevar_name},")
            code.writeline("uint3 tgid [[threadgroup_position_in_grid]],")
            code.writeline("uint tid [[thread_index_in_threadgroup]],")
            code.writeline("uint sg_id [[simdgroup_index_in_threadgroup]],")
            code.writeline("uint simd_lid [[thread_index_in_simdgroup]]")
        code.writeline(") {")

        with code.indent():
            code.writeline(f"const long M = {m_str};")
            code.writeline(f"const long N = {n_str};")
            code.writeline(f"const long K = {k_str};")
            code.writeline(f"const ulong block_m = static_cast<ulong>(tgid.y) * {bm}ul;")
            code.writeline(f"const ulong block_n = static_cast<ulong>(tgid.x) * {bn}ul;")
            point_epilogue_code = self._emit_point_epilogue_and_store(
                out_ptr=out_ptr,
                out_index_str=out_index_str,
                out_metal_t=out_metal_t,
                bias_ptr=bias_ptr,
                bias_index_str=bias_index_str,
                keep_template_output=keep_template_output,
                epilogue_src=epilogue_src,
            )
            simd_body = self._emit_simdgroup_gemm_body(
                mat_metal_t=mat_metal_t,
                a_ptr=a_ptr,
                b_ptr=b_ptr,
                a_index_str=a_index_str,
                b_index_str=b_index_str,
                a_row_major=a_row_major,
                b_row_major=b_row_major,
                point_epilogue_code=point_epilogue_code,
            )
            if can_emit_mpp:
                mpp_body = self._emit_mpp_gemm_body(
                    mat_metal_t=mat_metal_t,
                    a_ptr=a_ptr,
                    b_ptr=b_ptr,
                    a_base_str=a_base_str,
                    b_base_str=b_base_str,
                    a_st_m_str=a_st_m_str,
                    a_st_k_str=a_st_k_str,
                    b_st_k_str=b_st_k_str,
                    b_st_n_str=b_st_n_str,
                    ta=ta,
                    tb=tb,
                    point_epilogue_code=point_epilogue_code,
                )
                if mpp_statically_fits:
                    code.writeline("#if C10_METAL_HAS_MPP")
                    code.splice(mpp_body)
                    code.writeline("#else")
                    code.splice(simd_body)
                    code.writeline("#endif")
                else:
                    code.writeline("#if C10_METAL_HAS_MPP")
                    code.writeline(f"const long mpp_a_st_m = {a_st_m_str};")
                    code.writeline(f"const long mpp_a_st_k = {a_st_k_str};")
                    code.writeline(f"const long mpp_b_st_k = {b_st_k_str};")
                    code.writeline(f"const long mpp_b_st_n = {b_st_n_str};")
                    code.writeline(
                        f"const long mpp_tile_rows = metal::min(static_cast<long>({bm}), M - static_cast<long>(block_m));"
                    )
                    code.writeline(
                        f"const long mpp_tile_cols = metal::min(static_cast<long>({bn}), N - static_cast<long>(block_n));"
                    )
                    code.writeline("const bool mpp_fits =")
                    with code.indent():
                        code.writeline(
                            f"M >= 0 && N >= 0 && K >= 0 && "
                            f"M <= {_INT32_MAX}L && N <= {_INT32_MAX}L && K <= {_INT32_MAX}L &&"
                        )
                        code.writeline(
                            "mpp_a_st_m >= 0 && mpp_a_st_k >= 0 && "
                            "mpp_b_st_k >= 0 && mpp_b_st_n >= 0 &&"
                        )
                        code.writeline(
                            f"mpp_a_st_m <= {_INT32_MAX}L && mpp_a_st_k <= {_INT32_MAX}L && "
                            f"mpp_b_st_k <= {_INT32_MAX}L && mpp_b_st_n <= {_INT32_MAX}L &&"
                        )
                        code.writeline(
                            "(mpp_tile_rows <= 0 || K == 0 || "
                            "static_cast<unsigned long>(mpp_tile_rows - 1) * static_cast<unsigned long>(mpp_a_st_m) + "
                            "static_cast<unsigned long>(K - 1) * static_cast<unsigned long>(mpp_a_st_k) "
                            f"<= {_INT32_MAX}UL) &&"
                        )
                        code.writeline(
                            "(mpp_tile_cols <= 0 || K == 0 || "
                            "static_cast<unsigned long>(K - 1) * static_cast<unsigned long>(mpp_b_st_k) + "
                            "static_cast<unsigned long>(mpp_tile_cols - 1) * static_cast<unsigned long>(mpp_b_st_n) "
                            f"<= {_INT32_MAX}UL);"
                        )
                    code.writeline("if (mpp_fits) {")
                    with code.indent():
                        code.splice(mpp_body)
                        code.writeline("return;")
                    code.writeline("}")
                    code.writeline("#endif")
                    code.splice(simd_body)
            else:
                code.splice(simd_body)
        code.writeline("}")
        return code.getvalue()

    def render(
        self,
        template_node: Any = None,
        epilogue_nodes: Sequence[Any] | None = None,
        flag_template_buffer_has_other_users: bool | None = None,
    ) -> str:
        if epilogue_nodes is None:
            epilogue_nodes = self._epilogue_nodes
        if flag_template_buffer_has_other_users is None:
            flag_template_buffer_has_other_users = (
                self._flag_template_buffer_has_other_users
            )
        metal_src = self.render_metal_source(
            template_node=template_node,
            epilogue_nodes=epilogue_nodes,
            flag_template_buffer_has_other_users=flag_template_buffer_has_other_users,
        )
        wrapper = IndentedBuffer()
        if V.graph.cpp_wrapper:
            wrapper.writeline('(R"MTL(')
            headers = [f"#include <c10/metal/{h}.h>" for h in sorted(self.headers)]
            body_lines = [
                line + "\n"
                for line in metal_src.splitlines()
                if not line.strip().startswith("#include <c10/metal/")
            ]
            embedded = _embed_headers(
                [*[h + "\n" for h in headers], *body_lines],
                [Path(get_file_path("torch")) / "include"],
                OrderedSet(),  # type: ignore[arg-type]
            )
            wrapper.writeline(embedded)
            wrapper.writeline(')MTL");')
        else:
            wrapper.writeline("compile_mps_shader('''")
            with wrapper.indent():
                for line in metal_src.splitlines():
                    wrapper.writeline(line)
            wrapper.writeline("''')")
        return wrapper.getvalue()

    def codegen_template_body(
        self,
        scheduling: Any,
        template_node: Any,
        epilogue_nodes: Sequence[Any],
        buf_name_to_prologue_group: dict[str, Any],
        store_output_input_producer_groups: dict[str, Any],
        prologue_preserves_zero_mask_fn: Any,
        render: Callable[[], Any],
        flag_template_buffer_has_other_users: bool | None = None,
    ) -> str:
        if buf_name_to_prologue_group or store_output_input_producer_groups:
            raise NotImplementedError(
                "Prologue fusion is not supported in MetalTemplateKernel"
            )
        self._epilogue_nodes = epilogue_nodes
        if flag_template_buffer_has_other_users is not None:
            self._flag_template_buffer_has_other_users = (
                flag_template_buffer_has_other_users
            )
        elif (
            epilogue_nodes
            and template_node is not None
            and scheduling is not None
            and getattr(scheduling, "scheduler", None) is not None
        ):
            fused_names = OrderedSet(
                n.get_name()
                for node in [template_node, *epilogue_nodes]
                for n in node.get_nodes()
            )
            self._flag_template_buffer_has_other_users = (
                not scheduling.scheduler.can_buffer_be_removed_through_fusion(
                    self.output_node.get_name(), fused_names
                )
            )
        with self:
            rendered = render()
        if not isinstance(rendered, str):
            return rendered.finalize_remaining()
        return rendered

    def call_kernel(
        self, name: str, node: Any = None, deallocate_ws: bool = True
    ) -> None:
        wrapper = V.graph.wrapper_code
        for v in self.args.sizevars:
            wrapper.ensure_size_computed(v)

        _, call_args, _, arg_types = self.args.python_argdefs()
        arg_name_to_type = {
            str(call_arg): arg_type for call_arg, arg_type in zip(call_args, arg_types)
        }

        args = [*self.args.output_buffers.keys(), *self.args.input_buffers.keys()]
        args = [arg for arg in args if arg not in self.removed_buffers]
        args += [str(v) for v in self.args.sizevars]
        arg_types = [arg_name_to_type[arg] for arg in args]

        expr_printer = self.cexpr if V.graph.cpp_wrapper else self.pexpr
        m_size, n_size = self.output_node.get_size()
        threads_per_group = self.num_sg * 32
        threads_x = ceildiv(n_size, self.bn) * threads_per_group
        threads_y = ceildiv(m_size, self.bm)
        threads = [expr_printer(threads_x), expr_printer(threads_y), "1"]
        group_size = [str(threads_per_group), "1", "1"]

        def format_threads(vals: list[str], kwarg: str) -> str:
            if V.graph.cpp_wrapper:
                casted = [f"static_cast<uint64_t>({t})" for t in vals]
                return f"{{{', '.join(casted)}}}"
            return f"{kwarg}=[{', '.join(vals)}]"

        args.append(format_threads(threads, "threads"))
        arg_types.append(list)
        args.append(format_threads(group_size, "group_size"))
        arg_types.append(list)

        wrapper.generate_kernel_call(
            name,
            args,
            device=torch.device(self.device_type),
            triton=False,
            arg_types=arg_types,
        )


class MetalMMTemplate(KernelTemplate):
    """Metal simdgroup_matrix GEMM template for aten.mm and aten.addmm."""

    index_counter = itertools.count()

    @classmethod
    def add_choices(
        cls,
        choices: list[ir.ChoiceCaller],
        layout: ir.Layout,
        input_nodes: Sequence[ir.IRNode],
        alpha: float | int = 1,
        beta: float | int = 1,
        has_bias: bool = False,
    ) -> None:
        if layout.device.type != "mps":
            return
        if len(layout.size) != 2:
            return
        if isinstance(alpha, sympy.Number):
            alpha = int(alpha) if isinstance(alpha, sympy.Integer) else float(alpha)
        if isinstance(beta, sympy.Number):
            beta = int(beta) if isinstance(beta, sympy.Integer) else float(beta)
        if not isinstance(alpha, (int, float)) or not isinstance(beta, (int, float)):
            return
        if has_bias:
            if len(input_nodes) != 3:
                return
            bias_node, a_node, b_node = input_nodes
        else:
            if len(input_nodes) != 2:
                return
            bias_node = None
            a_node, b_node = input_nodes

        dtype = layout.dtype
        if dtype not in _SUPPORTED_DTYPES:
            return
        if a_node.get_dtype() != dtype or b_node.get_dtype() != dtype:
            return
        if bias_node is not None and bias_node.get_dtype() != dtype:
            return

        a_size = a_node.get_size()
        b_size = b_node.get_size()
        if len(a_size) != 2 or len(b_size) != 2:
            return

        m_dim, k1_dim = a_size
        k2_dim, n_dim = b_size
        out_m, out_n = layout.size
        sizevars = V.graph.sizevars
        if not (
            sizevars.statically_known_equals(k1_dim, k2_dim)
            and sizevars.statically_known_equals(m_dim, out_m)
            and sizevars.statically_known_equals(n_dim, out_n)
        ):
            return

        for dim in (m_dim, n_dim, k1_dim):
            if (
                sizevars.statically_known_leq(dim, 0)
                or sizevars.optimization_hint(dim, fallback=1) <= 0
            ):
                return

        if bias_node is not None:
            bias_size = bias_node.get_size()
            if len(bias_size) == 1:
                if not (
                    sizevars.statically_known_equals(bias_size[0], n_dim)
                    or sizevars.statically_known_equals(bias_size[0], 1)
                ):
                    return
            elif len(bias_size) == 2:
                if not (
                    (
                        sizevars.statically_known_equals(bias_size[0], m_dim)
                        or sizevars.statically_known_equals(bias_size[0], 1)
                    )
                    and (
                        sizevars.statically_known_equals(bias_size[1], n_dim)
                        or sizevars.statically_known_equals(bias_size[1], 1)
                    )
                ):
                    return
            else:
                return

        bn = _DEFAULT_BN
        bk = _DEFAULT_BK
        preview_out = ir.Buffer(name="buf_out", layout=layout)

        for bm in _SUPPORTED_BM:
            choice_idx = next(cls.index_counter)
            name = f"metal_mm_{bm}x{bn}x{bk}_{choice_idx}"
            with (
                patch.object(
                    V.graph, "get_dtype", KernelTemplate._fake_get_dtype(preview_out)
                ),
                patch.object(ir.FlexibleLayout, "allow_indexing", True),
            ):
                preview_kernel = MetalTemplateKernel(
                    kernel_name="generated_kernel",
                    input_nodes=input_nodes,
                    output_node=preview_out,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    has_bias=has_bias,
                    alpha=alpha,
                    beta=beta,
                )
                preview_src = preview_kernel.render_metal_source()
                extra_args = tuple(
                    sizevars.optimization_hints(preview_kernel.args.sizevars.keys())
                )

            def make_kernel_render(
                out_node: ir.IRNode,
                flag_template_buffer_has_other_users: bool | None = None,
                epilogue_nodes: Sequence[Any] | None = None,
                hint_override: int | None = None,
                *,
                _bm: int = bm,
                _bn: int = bn,
                _bk: int = bk,
            ) -> tuple[MetalTemplateKernel, Callable[[], str]]:
                render_kernel = MetalTemplateKernel(
                    kernel_name="generated_kernel",
                    input_nodes=input_nodes,
                    output_node=out_node,
                    bm=_bm,
                    bn=_bn,
                    bk=_bk,
                    has_bias=has_bias,
                    alpha=alpha,
                    beta=beta,
                    hint_override=hint_override,
                )

                def render() -> str:
                    return render_kernel.render(
                        template_node=out_node,
                        epilogue_nodes=epilogue_nodes,
                        flag_template_buffer_has_other_users=flag_template_buffer_has_other_users,
                    )

                return render_kernel, render

            choices.append(
                MetalTemplateCaller(
                    name=name,
                    input_nodes=input_nodes,
                    layout=layout,
                    make_kernel_render=make_kernel_render,
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    has_bias=has_bias,
                    alpha=alpha,
                    beta=beta,
                    preview_src=preview_src,
                    extra_args=extra_args,
                )
            )
