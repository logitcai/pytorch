# Owner(s): ["module: mps"]
import contextlib
import copy
import importlib
import math
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

import torch
import torch._inductor.ir as ir
from torch._inductor import config as inductor_config
from torch._inductor.codegen.mps import MetalKernel
from torch._inductor.codegen.simd import SIMDScheduling
from torch._inductor.exc import InductorError
from torch._inductor.select_algorithm import PartialRender
from torch._inductor.utils import Placeholder, run_and_get_code, run_and_get_cpp_code
from torch._inductor.virtualized import V
from torch.testing import FileCheck, make_tensor
from torch.testing._internal.common_dtype import all_mps_types_and
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import (
    MockExternalTemplateBuffer,
    patch_lowering,
)
from torch.utils._ordered_set import OrderedSet


importlib.import_module("filelock")

pytorch_test_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(pytorch_test_dir)

from inductor.test_torchinductor import (  # @manual=fbcode//caffe2/test/inductor:test_inductor-library
    check_model_gpu,
    CommonTemplate,
    TestCase,
)


FORCED_GRID_STRIDE = 512


@contextlib.contextmanager
def force_grid_stride():
    # Exercise grid-stride loops on small inputs: shrink the grid, and disable
    # 32-bit indexing, whose guards would otherwise keep every range in the grid
    with (
        patch.object(MetalKernel, "max_grid_size", 1000),
        patch.object(MetalKernel, "grid_stride", FORCED_GRID_STRIDE),
        patch.object(
            SIMDScheduling,
            "can_use_32bit_indexing",
            staticmethod(lambda numel, buffers: False),
        ),
    ):
        yield


# TODO: Remove this file.
# This tests basic MPS compile functionality


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS not available")
@instantiate_parametrized_tests
class MPSBasicTests(TestCase):
    hw_classification = HardwareClassification.MPS

    is_dtype_supported = CommonTemplate.is_dtype_supported
    common = check_model_gpu
    device = "mps"

    @parametrize("dtype", all_mps_types_and(torch.bool, torch.complex64))
    def test_add(self, dtype):
        self.common(
            lambda a, b: a + b,
            (
                make_tensor(1024, dtype=dtype, device=self.device),
                make_tensor(1024, dtype=dtype, device=self.device),
            ),
            check_lowp=False,
        )

    @contextlib.contextmanager
    def _lower_to_external_template(
        self, op, source, *, multi_output=False, allow_fusion=False
    ):
        # Lowers op to a mock Helion kernel. As in real Helion kernels, a
        # multi-output kernel returns its outputs as MultiOutput children.
        # allow_fusion sets both template fusion flags (Helion sets them to False
        # on Metal); None leaves them unset, so the global fusion configs apply.
        def render(buf, kernel):
            kernel._setup_fusion_hooks()
            kernel._call_args = [inp.get_name() for inp in buf.inputs]
            if not multi_output:
                kernel._call_args.append(buf.name)
            return PartialRender(source, kernel.render_hooks)

        class MultiOutputTemplateBuffer(MockExternalTemplateBuffer):
            def should_allocate(self):
                return False

            def get_size(self):
                return next(iter(self._multi_output_children.values())).get_size()

        def lowering(a, b, alpha=None):
            a = ir.ExternKernel.require_stride1(ir.ExternKernel.realize_input(a))
            b = ir.ExternKernel.require_stride1(ir.ExternKernel.realize_input(b))
            if multi_output:
                layout = ir.MultiOutputLayout(device=a.get_device())
                buf = MultiOutputTemplateBuffer(layout, [a, b], render)
                example = V.graph.current_node.meta["val"]
                outputs = ir.TemplateBuffer.build_multi_outputs(buf, example)
                out_names = list(buf._multi_output_children)
            else:
                layout = ir.FixedLayout(a.get_device(), a.get_dtype(), a.get_size())
                buf = MockExternalTemplateBuffer(layout, [a, b], render)
                outputs = ir.TensorBox.create(buf)
                out_names = [buf.name]
            if allow_fusion is not None:
                buf.allow_epilogue_fusion = buf.allow_prologue_fusion = allow_fusion
            if allow_fusion:
                fusable = {name: f"out{i}" for i, name in enumerate(out_names)}
                buf.epilogue_fusable_outputs = fusable
                buf.load_input_fusion_allowed_inputs = OrderedSet([a.get_name()])
            return outputs

        # The patched lowering is not part of the FX graph cache key.
        with (
            inductor_config.patch(force_disable_caches=True),
            patch_lowering({op: (lowering, False, None, False)}),
        ):
            yield

    def _lower_add_to_external_template(self, allow_fusion=False):
        source = (
            f"def {Placeholder.KERNEL_NAME}(A, B, result):\n"
            "    torch.add(A, B, out=result)\n"
            "    return result\n"
        )
        return self._lower_to_external_template(
            torch.ops.aten.add.Tensor, source, allow_fusion=allow_fusion
        )

    def test_external_template_kernel(self):
        def f(a, b):
            return (a.sin() + b) * 2

        a = torch.randn(64, device=self.device)
        b = torch.randn(64, device=self.device)
        with self._lower_add_to_external_template(allow_fusion=True):
            result, (code,) = run_and_get_code(torch.compile(f), a, b)
        self.assertEqual(result, f(a, b))
        self.assertIn("torch.add(A, B, out=result)", code)
        self.assertEqual(code.count("def generated_kernel_"), 1)
        # The template advertises fusion, but MPS keeps sin and * 2 as separate
        # Metal kernels.
        self.assertEqual(code.count("async_compile.metal("), 2)

    @parametrize(
        "allow_fusion", [False, None, True], name_fn=lambda f: f"fusion_{f}".lower()
    )
    def test_external_template_kernel_multi_output(self, allow_fusion):
        source = (
            f"def {Placeholder.KERNEL_NAME}(A, B):\n"
            "    return torch.add(A, B), torch.sub(A, B)\n"
        )
        with torch.library._scoped_library("mps_test", "FRAGMENT") as lib:
            lib.define("add_sub(Tensor a, Tensor b) -> (Tensor, Tensor)")
            lib.impl(
                "add_sub", lambda a, b: (a + b, a - b), "CompositeExplicitAutograd"
            )
            add_sub = torch.ops.mps_test.add_sub.default

            def f(a, b):
                x, y = add_sub(a.sin(), b)
                return x * 2, y * 3

            a = torch.randn(64, device=self.device)
            b = torch.randn(64, device=self.device)
            with self._lower_to_external_template(
                add_sub, source, multi_output=True, allow_fusion=allow_fusion
            ):
                result, (code,) = run_and_get_code(torch.compile(f), a, b)
            self.assertEqual(result, f(a, b))
        self.assertEqual(code.count("def generated_kernel_"), 1)
        # The MultiOutput children are fused into the template and unpacked
        # from its return value by call_kernel.
        FileCheck().check("= generated_kernel_").check("[0]").check("[1]").run(code)
        # sin, * 2 and * 3 stay separate Metal kernels whether the fusion flags
        # are off, unset or advertise fusion.
        self.assertEqual(code.count("async_compile.metal("), 3)

    def test_external_template_kernel_reuse(self):
        def f(a, b, c, d):
            return (a + b) * (c + d)

        args = [torch.randn(64, device=self.device) for _ in range(4)]
        with self._lower_add_to_external_template():
            result, (code,) = run_and_get_code(torch.compile(f), *args)
        self.assertEqual(result, f(*args))
        self.assertEqual(code.count("def generated_kernel_"), 1)
        self.assertEqual(code.count("= generated_kernel_"), 2)

    @inductor_config.patch(cpp_wrapper=True)
    def test_external_template_kernel_cpp_wrapper(self):
        a = torch.randn(64, device=self.device)
        with self._lower_add_to_external_template():
            with self.assertRaisesRegex(
                InductorError, "not supported on MPS with cpp_wrapper"
            ):
                torch.compile(lambda a, b: a + b)(a, a)

    def test_log(self):
        self.common(lambda x: x.log(), (torch.rand(1024),))

    def test_prims_nextafter(self):
        x = torch.tensor([0.0, 1.0], device=self.device)
        y = torch.tensor([1.0, 2.0], device=self.device)
        expected = torch.ops.prims.nextafter.default(x, y)
        actual = torch.compile(torch.ops.prims.nextafter.default, fullgraph=True)(x, y)
        self.assertEqual(actual, expected)

    def test_acos(self):
        self.common(lambda x: x.acos(), (torch.rand(1024),))

    def test_atanh(self):
        self.common(lambda x: x.atanh(), (torch.rand(1024),))

    def test_tanh(self):
        self.common(lambda x: x.tanh(), (torch.rand(1024),))

    def test_tanh_large_values(self):
        # Test that tanh handles large values correctly (should saturate to ±1)
        x = torch.tensor([-100.0, -50.0, -15.0, 0.0, 15.0, 50.0, 100.0], device="mps")

        @torch.compile
        def fn(x):
            return x.tanh()

        result = fn(x)
        if not torch.allclose(result[0], torch.tensor(-1.0, device="mps")):
            raise AssertionError("tanh(-100) should be -1")
        if not torch.allclose(result[-1], torch.tensor(1.0, device="mps")):
            raise AssertionError("tanh(100) should be +1")
        if torch.isnan(result).any():
            raise AssertionError("tanh should not produce NaN for large values")

    def test_erfc_tail_accuracy(self):
        # gh-187806: compiled erfc must lower to c10::metal::erfc, not the
        # 1 - erf fallback that flushes the tail to zero past x ~ 3.9
        x = torch.arange(-9.0, 9.0, 2**-10, device="mps")

        @torch.compile
        def fn(x):
            return torch.erfc(x)

        actual = fn(x).cpu().double()
        expected = torch.erfc(x.cpu().double())
        self.assertEqual(actual, expected, rtol=1e-6, atol=0)
        # specials and the clamped tail (t = min(|x|, 10.5) in the kernel);
        # erfc rounds to exactly 0/2 in fp32 well before the clamp
        inf, nan = float("inf"), float("nan")
        vals = [0.0, inf, -inf, nan, 10.5, -10.5, 1e30, -1e30]
        sp = torch.tensor(vals, device="mps")
        expected_sp = torch.tensor([1.0, 0.0, 2.0, nan, 0.0, 2.0, 0.0, 2.0])
        self.assertEqual(fn(sp).cpu(), expected_sp, rtol=0, atol=0)

    def test_floor(self):
        self.common(lambda x: x.floor(), (torch.rand(1024),))

    def test_sign(self):
        self.common(lambda x: x.sign(), (torch.rand(1024),))

    def test_sliced_input(self):
        self.common(
            lambda x: x[:, ::2].sin() + x[:, 1::2].cos(), (torch.rand(32, 1024),)
        )

    def test_where(self):
        def foo(x):
            rc = x.abs().sqrt()
            rc[x < 0] = -5
            return rc

        self.common(foo, (torch.rand(1024),))

    @parametrize("dtype", all_mps_types_and(torch.bool, torch.complex64))
    def test_cast(self, dtype):
        self.common(lambda a: a.to(dtype), (torch.rand(1024),))

    def test_broadcast(self):
        self.common(torch.add, (torch.rand(32, 1024), torch.rand(1024)))

    def test_inplace(self):
        def inc_(x):
            x += 1
            return x

        self.common(inc_, (torch.rand(1024),))

    def test_rms_norm_nograd(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/150629
        def fn(x, w):
            with torch.no_grad():
                return torch.nn.functional.rms_norm(x, x.shape, w)

        self.common(fn, (torch.rand(10), torch.ones(10)))

    def test_batchnorm_train_running_stats(self):
        # Regression test: missing closing threadgroup_barrier in
        # threadgroup_welford_{reduce,combine}
        torch.manual_seed(0)
        xs = [torch.randn(16, 8, 4, 4) for _ in range(10)]

        def run(device, compile_):
            torch.manual_seed(0)
            bn = torch.nn.BatchNorm2d(8).to(device).train()
            f = torch.compile(bn) if compile_ else bn
            for x in xs:
                f(x.to(device))
            return bn.running_mean.cpu(), bn.running_var.cpu()

        m_ref, v_ref = run("cpu", False)
        m_mps, v_mps = run("mps", True)
        self.assertEqual(m_mps, m_ref)
        self.assertEqual(v_mps, v_ref)

    def test_compile_numpy_scalar(self):
        def fn(x, y):
            return x / y

        self.common(fn, (torch.rand(10), np.exp(0.3)))

    def test_conv_transpose_channels_last(self):
        def fn(x, y):
            return torch.nn.functional.conv_transpose2d(x, y, stride=1, padding=1)

        self.common(
            fn,
            (
                torch.rand(1, 1, 16, 16).to(memory_format=torch.channels_last),
                torch.rand(1, 4, 8, 8),
            ),
        )

    def test_conv_train(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/161905
        def fn(x, y):
            return torch.nn.functional.conv2d(x, y, None, 1, 1, 1)

        self.common(
            fn,
            (
                torch.rand(4, 512, 7, 7, requires_grad=True),
                torch.rand(512, 512, 3, 3),
            ),
            check_gradient=True,
        )

    def test_cholesky(self):
        def fn(x):
            return (
                torch.linalg.cholesky(x, upper=False),
                torch.linalg.cholesky(x, upper=True),
            )

        self.common(fn, (torch.eye(64),), check_lowp=False)

    def test_reduced_max(self):
        # inductor test do not validate that max of say 16K half elements can be computed
        self.common(torch.max, (torch.rand(16384, dtype=torch.half),), check_lowp=False)

    def test_linalg_inv(self):
        def fn(x):
            return torch.linalg.inv(torch.linalg.cholesky(x))

        A = torch.diag(torch.tensor([20.0, 0.5, 5.0], dtype=torch.float32) ** 2)
        self.common(fn, (A,), check_lowp=False)

    def test_large_reduction(self):
        def fn(a, b):
            return (a[:, None] - b[None, :]).sum()

        a = torch.randn(32, device="mps")
        b = torch.randn(64, device="mps")
        self.common(
            fn,
            (
                a,
                b,
            ),
        )

    def check_grid_stride(self, fn, *args, dynamic=False, loops=1):
        with force_grid_stride():
            torch._dynamo.reset()
            compiled = torch.compile(fn, dynamic=dynamic)
            out, codes = run_and_get_code(compiled, *args)
        self.assertEqual(out, fn(*args))
        code = "\n".join(codes)
        self.assertEqual(code.count(f"+= {FORCED_GRID_STRIDE})"), loops)
        return compiled, code

    @parametrize("dynamic", [False, True])
    def test_grid_stride_pointwise(self, dynamic):
        x = torch.arange(20011, dtype=torch.float32, device=self.device)
        self.check_grid_stride(lambda t: t * 2 + 1, x, dynamic=dynamic)

    def test_grid_stride_multi_axis(self):
        z = torch.randn(1200, 1500, device=self.device)
        self.check_grid_stride(lambda t: t.t().contiguous(), z, loops=2)

    @parametrize("op", ["sum", "amax", "argmax", "any", "var"])
    @parametrize("rnumel", [8, 64, 2048])
    def test_grid_stride_reduction(self, op, rnumel):
        # rnumel covers serial, single-threadgroup and looped reductions
        x = torch.rand(1500, rnumel, device=self.device)
        if op == "any":
            x = x > 0.99
        _, code = self.check_grid_stride(lambda t: getattr(t, op)(-1), x)
        # Barriers must run uniformly across a threadgroup, which only parallel
        # reductions guarantee under the loop; they also need one per iteration
        # so the next row does not overwrite threadgroup memory still being read.
        if rnumel < MetalKernel.simd_group_size:
            self.assertNotIn("threadgroup_barrier", code)
        else:
            self.assertIn("threadgroup_barrier", code)

    def test_grid_stride_dynamic_reduction(self):
        x = torch.rand(1500, 64, device=self.device)
        self.check_grid_stride(lambda t: t.sum(-1), x, dynamic=True)

    def test_grid_stride_error_buffer(self):
        # Indirect loads report out-of-bounds indices through an error buffer,
        # including one that a thread only reaches on a later loop iteration
        idx = torch.arange(0, 10007, 7, device=self.device)
        src = torch.arange(10007, dtype=torch.float32, device=self.device)
        compiled, _ = self.check_grid_stride(lambda s, i: s[i] * 3, src, idx)
        idx[FORCED_GRID_STRIDE + 100] = 20000
        with (
            force_grid_stride(),
            self.assertRaisesRegex(RuntimeError, "Index 20000 out of range"),
        ):
            compiled(src, idx)
            torch.mps.synchronize()

    @parametrize("dynamic,use_32bit", [(False, True), (False, False), (True, True)])
    def test_no_grid_stride_when_grid_fits(self, dynamic, use_32bit):
        # Ranges known to fit the grid keep one thread per element. 32-bit
        # indexing guards dynamic sizes into the grid; dynamic int64-indexed
        # kernels are the one case that loops without needing to.
        x = torch.arange(10007, dtype=torch.float32, device=self.device)
        with patch.object(
            SIMDScheduling,
            "can_use_32bit_indexing",
            staticmethod(lambda numel, buffers: use_32bit),
        ):
            torch._dynamo.reset()
            out, codes = run_and_get_code(
                torch.compile(lambda t: t * 2 + 1, dynamic=dynamic), x
            )
        self.assertEqual(out, x * 2 + 1)
        self.assertIn("uint xindex [[thread_position_in_grid]]", "\n".join(codes))

    def test_argmax_bf16(self):
        def fn(x):
            return x.argmax(-1)

        x = torch.randn(1, 65536, dtype=torch.bfloat16)
        self.common(fn, (x,), check_lowp=False)

    @parametrize("shape", [(4, 5000), (3, 1023), (7, 1025), (5, 32), (1, 30000)])
    def test_welford_reduction_dynamic_shape(self, shape):
        # (5, 32): single-stage welford_reduce
        # (3, 1023), (4, 5000), (7, 1025): multistage welford_reduce
        # (1, 30000): split reduction -> welford_combine
        @torch.compile(dynamic=True)
        def fn(x):
            return x.var(dim=-1)

        x = torch.randn(*shape, device=self.device)
        torch._dynamo.mark_dynamic(x, 1)
        self.assertEqual(fn(x), x.var(dim=-1))

    def test_while_loop_kernel_naming(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/187852
        # while_loop compiles cond and body as separate MetalScheduling instances,
        # each of which used to reset _kernel_fn_counter to 0, producing duplicate
        # "generated_kernel_0" names that caused a Metal mangled-name collision.
        def fn(iterations):
            def cond(i):
                return i < iterations

            def body(i):
                return (i + 2,)

            (out_i,) = torch._higher_order_ops.while_loop(
                cond, body, (torch.tensor(0, dtype=torch.int32, device=self.device),)
            )
            return out_i

        iters = torch.tensor(4, dtype=torch.int32, device=self.device)
        compiled_fn = torch.compile(fn, backend="inductor")
        result = compiled_fn(iters)
        self.assertEqual(result, torch.tensor(4, dtype=torch.int32, device=self.device))

    def test_welford_multistage_sibling_redeclare(self):
        # Regression test: BatchNorm2d-train emits two codegen passes on
        # the same multistage reduction root (welford + running-stats
        # update). Sibling indices (r0_1, r0_2) declared via the
        # root_already_processed branch must be redeclared in the second
        # loop scope; otherwise Metal compilation fails with
        # "use of undeclared identifier 'r0_2'".
        torch.manual_seed(0)
        bn_ref = torch.nn.BatchNorm2d(8).train()
        bn_mps = torch.nn.BatchNorm2d(8).to(self.device).train()
        bn_mps.load_state_dict(bn_ref.state_dict())
        x = torch.randn(4, 8, 32, 32)
        y_ref = bn_ref(x)
        y_mps = torch.compile(bn_mps)(x.to(self.device))
        self.assertEqual(y_mps.cpu(), y_ref)

    def test_sdpa_split_qkv(self):
        # regression test for metal compiler bug where fused (x / A) % B
        # produces wrong results, causing incorrect reads from non-contiguous.
        n_head, n_embd, seq_len = 6, 384, 1024
        x = torch.randn(16, seq_len, n_embd, device="mps")
        c_attn = torch.nn.Linear(n_embd, 3 * n_embd).to("mps").eval()
        qkv = c_attn(x)
        q, k, v = qkv.split(n_embd, dim=2)
        q = q.view(16, seq_len, n_head, n_embd // n_head).transpose(1, 2)
        k = k.view(16, seq_len, n_head, n_embd // n_head).transpose(1, 2)
        v = v.view(16, seq_len, n_head, n_embd // n_head).transpose(1, 2)

        def fn(q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True
            )

        self.common(fn, (q, k, v), atol=1e-4, rtol=1e-4, check_lowp=False)

    @parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_sdpa_prefill_strided(self, dtype):
        torch.manual_seed(0)
        B, H, S, D = 1, 16, 1179, 128

        def fn(q, k, v, mask):
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            return torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask
            )

        q, k, v = (
            torch.randn(B, S, H, D, device=self.device, dtype=dtype) for _ in range(3)
        )
        mask = torch.zeros(B, 1, S, S, device=self.device, dtype=dtype)
        self.assertEqual(torch.compile(fn)(q, k, v, mask), fn(q, k, v, mask))

    def test_nested_masked_cat(self):
        # Regression test for YOLOv3 compilation failure on MPS.
        # See https://github.com/pytorch/pytorch/actions/runs/23477894502
        # YOLOv3 detection heads do view/permute/clone, then in-place slice
        # assignment (sigmoid+grid, exp*anchor, sigmoid) followed by cat across
        # scales. The slice_scatter decomposition fused with cat produces nested
        # ops.masked calls in Metal codegen. Without depth-aware variable
        # prefixes, inner scoped variables shadow outer ones, causing:
        #   "variable 'tmp_scoped_1' declared with deduced type 'auto'
        #    cannot appear in its own initializer"
        na, no = 3, 5

        def head(p, grid, anchor_wh):
            bs, _, ny, nx = p.shape
            p = p.view(bs, na, no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
            io = p.clone()
            io[..., :2] = torch.sigmoid(io[..., :2]) + grid
            io[..., 2:4] = torch.exp(io[..., 2:4]) * anchor_wh
            torch.sigmoid_(io[..., 4:])
            return io.view(bs, -1, no)

        def fn(p1, p2, grid1, grid2, anchor_wh1, anchor_wh2):
            return torch.cat(
                [head(p1, grid1, anchor_wh1), head(p2, grid2, anchor_wh2)], dim=1
            )

        self.common(
            fn,
            (
                torch.randn(1, na * no, 4, 4, device="mps"),
                torch.randn(1, na * no, 8, 8, device="mps"),
                torch.randn(1, 1, 4, 4, 2, device="mps"),
                torch.randn(1, 1, 8, 8, 2, device="mps"),
                torch.randn(1, na, 1, 1, 2, device="mps"),
                torch.randn(1, na, 1, 1, 2, device="mps"),
            ),
        )

    @parametrize("dynamic", [False, True])
    @parametrize("case", ["limit", "scalars", "reduction", "indirect", "two_kernels"])
    def test_argument_buffers(self, case, dynamic):
        # https://github.com/pytorch/pytorch/issues/201864
        n = MetalKernel.max_buffer_args
        x = make_tensor(33, 65, device=self.device, dtype=torch.float32)
        ys = make_tensor(n, 65, 33, device=self.device, dtype=torch.float32).mT.unbind()
        m = make_tensor(65, 65, device=self.device, dtype=torch.float32)
        cpu_scalars = [torch.tensor(i / 7, dtype=torch.float64) for i in range(n)]
        idx = torch.arange(33, device=self.device).flip(0)
        fn, args = {
            "limit": (lambda x, *ys: sum(ys, x), [x, *ys[: n - 2]]),
            "scalars": (lambda x, *ys: sum(ys, x), [x, *cpu_scalars]),
            "reduction": (lambda x, *ys: sum(ys, x).amax(dim=0), [x, *ys]),
            "indirect": (lambda i, x, *ys: sum(ys, x[i]), [idx, x, *ys[: n - 3]]),
            "two_kernels": (lambda x, m, *ys: sum(ys, sum(ys, x) @ m), [x, m, *ys]),
        }[case]
        result, (code,) = run_and_get_code(torch.compile(fn, dynamic=dynamic), *args)
        self.assertEqual(result, fn(*args))
        kernels = 2 if case == "two_kernels" else 1
        packed = dynamic or case != "limit"
        self.assertEqual(code.count("kernel void "), kernels)
        self.assertEqual(code.count("_buffers& buffers"), kernels * packed)
        self.assertEqual("constant long* int_args" in code, packed and dynamic)
        self.assertEqual(f"error_buf_idx={1 + dynamic}" in code, case == "indirect")

    def test_metal_kernel_device_type(self):
        self.assertEqual(MetalKernel.device_type, "mps")

    def test_assert_async_message(self):
        def fn(x):
            torch._assert_async((x > 0).all(), "x must be positive")
            return x * 2

        with self.assertRaisesRegex(torch.AcceleratorError, "x must be positive"):
            torch.compile(fn, fullgraph=True)(-torch.ones(3, device="mps"))
            torch.mps.synchronize()

    def test_error_header_not_shared_across_kernels(self):
        def with_assert(x):
            torch._assert_async((x > 0).all(), "x must be positive")
            return x * 2

        x = torch.ones(3, device="mps")
        torch.compile(with_assert)(x)
        _, (code,) = run_and_get_code(torch.compile(lambda x: x * 2), x)
        self.assertNotIn("error_buf", code)

    def test_mps_benchmarker(self):
        from torch._inductor.autotune_process import (
            ExternKernelGPUBenchmarkRequest,
            TensorMeta,
        )
        from torch._inductor.runtime.benchmarking import benchmarker, TritonBenchmarker

        a = torch.randn(256, 256, device="mps")
        b = torch.randn(256, 256, device="mps")
        out = torch.empty(256, 256, device="mps")

        def fn():
            return torch.mm(a, b, out=out)

        t_default = benchmarker.benchmark(fn, device="mps", warmup=5, rep=10)
        self.assertIsInstance(t_default, float)
        self.assertTrue(math.isfinite(t_default) and t_default > 0.0)

        t_mean = benchmarker.benchmark(
            fn, device="mps", warmup=5, rep=10, return_mode="mean"
        )
        self.assertIsInstance(t_mean, float)
        self.assertTrue(math.isfinite(t_mean) and t_mean > 0.0)

        t_quantiles = benchmarker.benchmark(
            fn, device="mps", warmup=5, rep=10, quantiles=(0.2, 0.5, 0.8)
        )
        self.assertIsInstance(t_quantiles, list)
        self.assertEqual(len(t_quantiles), 3)
        for q in t_quantiles:
            self.assertIsInstance(q, float)
            self.assertTrue(math.isfinite(q) and q > 0.0)
        self.assertLessEqual(t_quantiles[0], t_quantiles[1])
        self.assertLessEqual(t_quantiles[1], t_quantiles[2])

        triton_benchmarker = TritonBenchmarker()
        with patch.dict(sys.modules, {"triton": None, "triton.testing": None}):
            t_gpu = benchmarker.benchmark_gpu(fn, device_type="mps", warmup=5, rep=10)
            self.assertIsInstance(t_gpu, float)
            self.assertTrue(math.isfinite(t_gpu) and t_gpu > 0.0)

            t_triton_gpu = triton_benchmarker.benchmark_gpu(
                fn, device_type="mps", warmup=5, rep=10
            )
            self.assertIsInstance(t_triton_gpu, float)
            self.assertTrue(math.isfinite(t_triton_gpu) and t_triton_gpu > 0.0)

            t_triton_gpu_q = triton_benchmarker.benchmark_gpu(
                fn,
                device_type="mps",
                warmup=5,
                rep=10,
                quantiles=(0.2, 0.5, 0.8),
            )
            self.assertIsInstance(t_triton_gpu_q, float)
            self.assertTrue(math.isfinite(t_triton_gpu_q) and t_triton_gpu_q > 0.0)

        meta = TensorMeta(
            device=torch.device("mps"),
            dtype=torch.float32,
            sizes=(256, 256),
            strides=(256, 1),
            offset=0,
        )
        request = ExternKernelGPUBenchmarkRequest(
            kernel_name="mm",
            input_tensor_meta=[meta, meta],
            output_tensor_meta=meta,
            extra_args=[],
            callable_path="extern_kernels.mm",
            has_out_variant=True,
        )
        t_req = request.benchmark()
        self.assertIsInstance(t_req, float)
        self.assertTrue(math.isfinite(t_req) and t_req > 0.0)

        run_fn = request.make_run_fn(a, b, out=out)
        t_do_bench = request.do_bench(run_fn, a, b, out=out)
        self.assertIsInstance(t_do_bench, float)
        self.assertTrue(math.isfinite(t_do_bench) and t_do_bench > 0.0)

        t_cg = request.do_bench_with_cudagraphs(run_fn, a, b, out=out)
        self.assertIsInstance(t_cg, float)
        self.assertTrue(math.isfinite(t_cg) and t_cg > 0.0)

        res_all = benchmarker.benchmark_gpu(
            fn, device_type="mps", warmup=5, rep=10, return_mode="all"
        )
        self.assertIsInstance(res_all, list)
        self.assertGreaterEqual(len(res_all), 5)
        for t in res_all:
            self.assertIsInstance(t, float)
            self.assertTrue(math.isfinite(t) and t > 0.0)

        with patch.dict(sys.modules, {"triton": None, "triton.testing": None}):
            res_triton_all = triton_benchmarker.benchmark_gpu(
                fn, device_type="mps", warmup=5, rep=10, return_mode="all"
            )
            self.assertIsInstance(res_triton_all, list)
            self.assertGreaterEqual(len(res_triton_all), 5)

        grad_x = torch.randn(32, 32, device="mps", requires_grad=True)
        grad_x.grad = torch.ones_like(grad_x)
        grad_seen_non_none = False
        grad_calls = 0

        def grad_fn():
            nonlocal grad_seen_non_none, grad_calls
            grad_calls += 1
            if grad_x.grad is not None:
                grad_seen_non_none = True
            grad_x.grad = torch.ones_like(grad_x)
            return torch.mm(a, b, out=out)

        benchmarker.benchmark(
            grad_fn, device="mps", warmup=2, rep=5, grad_to_none=[grad_x]
        )
        self.assertGreaterEqual(grad_calls, 5)
        self.assertFalse(grad_seen_non_none)
        self.assertEqual(grad_x.grad.max().item(), 1.0)

        from torch._dynamo.utils import counters
        from torch._inductor.runtime.benchmarking import may_distort_benchmarking_result

        with inductor_config.patch(
            {"test_configs.distort_benchmarking_result": "inverse"}
        ):
            with (
                patch.object(
                    type(benchmarker),
                    "benchmark_mps",
                    may_distort_benchmarking_result(type(benchmarker).benchmark_mps),
                ),
                patch.object(
                    type(benchmarker),
                    "benchmark_gpu",
                    may_distort_benchmarking_result(type(benchmarker).benchmark_gpu),
                ),
                patch.object(benchmarker, "_benchmark_mps_impl", return_value=2.0),
            ):
                counters.clear()
                res_distorted = benchmarker.benchmark_gpu(fn, device_type="mps")
                self.assertAlmostEqual(res_distorted, 0.5)
                self.assertEqual(
                    counters["inductor"][
                        f"benchmarking.{type(benchmarker).__name__}.benchmark_mps"
                    ],
                    0,
                )

            with (
                patch.object(
                    TritonBenchmarker,
                    "benchmark_mps",
                    may_distort_benchmarking_result(TritonBenchmarker.benchmark_mps),
                ),
                patch.object(
                    TritonBenchmarker,
                    "benchmark_gpu",
                    may_distort_benchmarking_result(TritonBenchmarker.benchmark_gpu),
                ),
                patch.object(
                    triton_benchmarker, "_benchmark_mps_impl", return_value=2.0
                ),
            ):
                counters.clear()
                res_triton_distorted = triton_benchmarker.benchmark_gpu(
                    fn, device_type="mps"
                )
                self.assertAlmostEqual(res_triton_distorted, 0.5)
                self.assertEqual(
                    counters["inductor"]["benchmarking.TritonBenchmarker.benchmark_mps"],
                    0,
                )

    def test_metal_mm_template_standalone(self):
        from torch._inductor.codegen.metal_template import (
            MetalMMTemplate,
            MetalTemplateBuffer,
            MetalTemplateCaller,
            MetalTemplateKernel,
        )
        from torch._inductor.graph import GraphLowering
        from torch.fx.experimental.proxy_tensor import make_fx

        gm = make_fx(lambda: torch.zeros(2, 3, device="mps"))()
        graph = GraphLowering(gm)

        def make_buf(name, tensor):
            layout = ir.FixedLayout(
                tensor.device,
                tensor.dtype,
                list(tensor.shape),
                list(tensor.stride()),
                offset=0,
            )
            return ir.Buffer(name=name, layout=layout)

        def tol_for(dtype):
            if dtype == torch.float32:
                return dict(rtol=1e-4, atol=1e-4)
            if dtype == torch.float16:
                return dict(rtol=5e-3, atol=5e-3)
            return dict(rtol=2e-2, atol=2e-2)

        with V.set_graph_handler(graph):
            torch.manual_seed(0)

            # 1. mm across dtypes, aligned and non-aligned shapes, row-major and transposed
            cases = [
                (torch.float32, 64, 128, 64, False, False),
                (torch.float16, 64, 128, 64, False, False),
                (torch.bfloat16, 64, 128, 64, False, False),
                (torch.float32, 17, 131, 67, False, False),
                (torch.float16, 17, 131, 67, True, False),
                (torch.bfloat16, 17, 131, 67, False, True),
                (torch.float32, 1, 65, 3, True, True),
            ]
            for dtype, m, n, k, trans_a, trans_b in cases:
                if trans_a:
                    a = torch.randn(k, m, device="mps", dtype=dtype).t()
                else:
                    a = torch.randn(m, k, device="mps", dtype=dtype)
                if trans_b:
                    b = torch.randn(n, k, device="mps", dtype=dtype).t()
                else:
                    b = torch.randn(k, n, device="mps", dtype=dtype)

                a_buf = make_buf("mat_a", a)
                b_buf = make_buf("mat_b", b)
                out_layout = ir.FixedLayout(torch.device("mps"), dtype, [m, n], [n, 1])
                choices = []
                MetalMMTemplate.add_choices(
                    choices, out_layout, [a_buf, b_buf], has_bias=False
                )
                self.assertEqual(len(choices), 3)
                expected = torch.mm(a, b)
                tol = tol_for(dtype)
                for choice in choices:
                    self.assertIsInstance(choice, MetalTemplateCaller)
                    out = torch.empty(m, n, device="mps", dtype=dtype)
                    choice.to_callable()(a, b, out=out)
                    torch.mps.synchronize()
                    self.assertEqual(out, expected, **tol)

                # Benchmark at least one choice per case
                bench_out = torch.empty(m, n, device="mps", dtype=dtype)
                t = choices[0].benchmark(a, b, out=bench_out)
                self.assertIsInstance(t, float)
                self.assertTrue(math.isfinite(t) and t > 0.0)

            # 2. addmm with 1D row-broadcast bias and 2D bias, alpha=0.5, beta=1.5
            for bias_shape in [(67,), (17, 67)]:
                m, n, k = 17, 67, 131
                a = torch.randn(m, k, device="mps", dtype=torch.float32)
                b = torch.randn(k, n, device="mps", dtype=torch.float32)
                bias = torch.randn(*bias_shape, device="mps", dtype=torch.float32)
                bias_buf = make_buf("bias", bias)
                a_buf = make_buf("mat_a", a)
                b_buf = make_buf("mat_b", b)
                out_layout = ir.FixedLayout(
                    torch.device("mps"), torch.float32, [m, n], [n, 1]
                )
                choices = []
                MetalMMTemplate.add_choices(
                    choices,
                    out_layout,
                    [bias_buf, a_buf, b_buf],
                    alpha=0.5,
                    beta=1.5,
                    has_bias=True,
                )
                self.assertEqual(len(choices), 3)
                expected = torch.addmm(bias, a, b, alpha=0.5, beta=1.5)
                for choice in choices:
                    out = torch.empty(m, n, device="mps", dtype=torch.float32)
                    choice.to_callable()(bias, a, b, out=out)
                    torch.mps.synchronize()
                    self.assertEqual(out, expected, rtol=1e-4, atol=1e-4)

                bench_out = torch.empty(m, n, device="mps", dtype=torch.float32)
                t = choices[-1].benchmark(bias, a, b, out=bench_out)
                self.assertIsInstance(t, float)
                self.assertTrue(math.isfinite(t) and t > 0.0)

            # addmm with beta=0.0 must not read bias (even if bias contains NaN)
            nan_bias = torch.full((67,), float("nan"), device="mps", dtype=torch.float32)
            a_b0 = torch.randn(17, 131, device="mps", dtype=torch.float32)
            b_b0 = torch.randn(131, 67, device="mps", dtype=torch.float32)
            b0_layout = ir.FixedLayout(
                torch.device("mps"), torch.float32, [17, 67], [67, 1]
            )
            b0_choices = []
            MetalMMTemplate.add_choices(
                b0_choices,
                b0_layout,
                [
                    make_buf("nan_bias", nan_bias),
                    make_buf("a_b0", a_b0),
                    make_buf("b_b0", b_b0),
                ],
                alpha=0.5,
                beta=0.0,
                has_bias=True,
            )
            self.assertEqual(len(b0_choices), 3)
            expected_b0 = 0.5 * torch.mm(a_b0, b_b0)
            for choice in b0_choices:
                out_b0 = torch.empty(17, 67, device="mps", dtype=torch.float32)
                choice.to_callable()(nan_bias, a_b0, b_b0, out=out_b0)
                torch.mps.synchronize()
                self.assertFalse(torch.isnan(out_b0).any().item())
                self.assertEqual(out_b0, expected_b0, rtol=1e-4, atol=1e-4)

            # 3. K == 0 skipped and invalid config returns inf
            a_empty = make_buf(
                "a_empty", torch.empty(8, 0, device="mps", dtype=torch.float32)
            )
            b_empty = make_buf(
                "b_empty", torch.empty(0, 8, device="mps", dtype=torch.float32)
            )
            empty_layout = ir.FixedLayout(
                torch.device("mps"), torch.float32, [8, 8], [8, 1]
            )
            empty_choices = []
            MetalMMTemplate.add_choices(empty_choices, empty_layout, [a_empty, b_empty])
            self.assertEqual(len(empty_choices), 0)

            # 4. output_node() and MetalTemplateKernel.codegen_template_body
            a = torch.randn(32, 32, device="mps", dtype=torch.float32)
            b = torch.randn(32, 32, device="mps", dtype=torch.float32)
            a_buf = make_buf("mat_a", a)
            b_buf = make_buf("mat_b", b)
            out_layout = ir.FixedLayout(
                torch.device("mps"), torch.float32, [32, 32], [32, 1]
            )
            choices = []
            MetalMMTemplate.add_choices(choices, out_layout, [a_buf, b_buf])
            out_tb = choices[0].output_node()
            self.assertIsInstance(out_tb, ir.TensorBox)
            self.assertIsInstance(out_tb.data, ir.StorageBox)
            buf = out_tb.data.data
            self.assertIsInstance(buf, MetalTemplateBuffer)
            self.assertEqual(buf.get_outputs(), [buf])

            kernel, render = buf.make_kernel_render(buf)
            self.assertIsInstance(kernel, MetalTemplateKernel)
            src = kernel.codegen_template_body(None, None, [], {}, {}, None, render)
            self.assertIn("compile_mps_shader", src)
            self.assertIn("simdgroup_matrix<float, 8, 8>", src)

            # 5. Non-contiguous strided slice + shared buffer mm(x, x) + addmm beta=0
            a_wide = torch.randn(21, 40, device="mps", dtype=torch.float32)[:, ::2]
            b_tall = torch.randn(40, 19, device="mps", dtype=torch.float32)[::2, :]
            a_slice_buf = make_buf("a_slice", a_wide)
            b_slice_buf = make_buf("b_slice", b_tall)
            slice_layout = ir.FixedLayout(
                torch.device("mps"), torch.float32, [21, 19], [19, 1]
            )
            slice_choices = []
            MetalMMTemplate.add_choices(
                slice_choices, slice_layout, [a_slice_buf, b_slice_buf]
            )
            self.assertEqual(len(slice_choices), 3)
            self.assertNotIn(
                "mpp::tensor_ops::matmul2d", slice_choices[1]._preview_src or ""
            )
            self.assertIn(
                "simdgroup_matrix<float, 8, 8>", slice_choices[1]._preview_src or ""
            )
            out_slice = torch.empty(21, 19, device="mps", dtype=torch.float32)
            slice_choices[1].to_callable()(a_wide, b_tall, out=out_slice)
            torch.mps.synchronize()
            self.assertEqual(out_slice, torch.mm(a_wide, b_tall), rtol=1e-4, atol=1e-4)

            x_sq = torch.randn(24, 24, device="mps", dtype=torch.float32)
            x_buf = make_buf("x_sq", x_sq)
            sq_layout = ir.FixedLayout(
                torch.device("mps"), torch.float32, [24, 24], [24, 1]
            )
            sq_choices = []
            MetalMMTemplate.add_choices(sq_choices, sq_layout, [x_buf, x_buf])
            self.assertEqual(len(sq_choices), 3)
            out_sq = torch.empty(24, 24, device="mps", dtype=torch.float32)
            sq_choices[0].to_callable()(x_sq, x_sq, out=out_sq)
            torch.mps.synchronize()
            self.assertEqual(out_sq, torch.mm(x_sq, x_sq), rtol=1e-4, atol=1e-4)

            bad_caller = MetalTemplateCaller(
                name="bad_metal_mm",
                input_nodes=[a_buf, b_buf],
                layout=out_layout,
                make_kernel_render=buf.make_kernel_render,
                bm=13,
                bn=64,
                bk=16,
            )
            bad_out = torch.empty(32, 32, device="mps", dtype=torch.float32)
            self.assertEqual(bad_caller.benchmark(a, b, out=bad_out), float("inf"))

    @contextlib.contextmanager
    def _lower_mm_to_metal_template(self, *, has_bias=False, require_stride1=True):
        from torch._inductor.codegen.metal_template import MetalMMTemplate

        def prep_input(t):
            realized = ir.ExternKernel.realize_input(t)
            return ir.ExternKernel.require_stride1(realized) if require_stride1 else realized

        def mm_lowering(a, b):
            a = prep_input(a)
            b = prep_input(b)
            m_dim, _ = a.get_size()
            _, n_dim = b.get_size()
            layout = ir.FixedLayout(
                a.get_device(), a.get_dtype(), [m_dim, n_dim], [n_dim, 1]
            )
            choices = []
            MetalMMTemplate.add_choices(choices, layout, [a, b], has_bias=False)
            return choices[0].output_node()

        def addmm_lowering(bias, a, b, *, beta=1, alpha=1):
            bias = prep_input(bias)
            a = prep_input(a)
            b = prep_input(b)
            m_dim, _ = a.get_size()
            _, n_dim = b.get_size()
            layout = ir.FixedLayout(
                a.get_device(), a.get_dtype(), [m_dim, n_dim], [n_dim, 1]
            )
            choices = []
            MetalMMTemplate.add_choices(
                choices,
                layout,
                [bias, a, b],
                alpha=alpha,
                beta=beta,
                has_bias=True,
            )
            return choices[0].output_node()

        overrides = {torch.ops.aten.mm.default: (mm_lowering, False, None, False)}
        if has_bias:
            overrides[torch.ops.aten.addmm.default] = (
                addmm_lowering,
                False,
                None,
                False,
            )
        with (
            inductor_config.patch(force_disable_caches=True),
            patch_lowering(overrides),
        ):
            yield

    def test_metal_template_epilogue(self):
        from torch._inductor.codegen.mps import MetalScheduling
        from torch._inductor.debug import DebugContext
        from torch._inductor.decomposition import select_decomp_table
        from torch._inductor.graph import GraphLowering
        from torch._inductor.scheduler import Scheduler
        from torch.fx.experimental.proxy_tensor import make_fx

        # 1. Unit tests for MetalScheduling.can_fuse
        @contextlib.contextmanager
        def make_sched(fn, *args, use_external=False, cpp_wrapper=False):
            gm = make_fx(fn, decomposition_table=select_decomp_table())(*args)
            graph = GraphLowering(gm, cpp_wrapper=cpp_wrapper)
            ctx = (
                self._lower_add_to_external_template(allow_fusion=True)
                if use_external
                else self._lower_mm_to_metal_template()
            )
            with ctx, V.set_graph_handler(graph), V.set_debug_handler(DebugContext()):
                graph.run(*args)
                sched = Scheduler(graph.operations)
                yield graph, sched, MetalScheduling(sched)

        a_can = torch.randn(17, 32, device="mps", dtype=torch.float32)
        b_can = torch.randn(32, 65, device="mps", dtype=torch.float32)

        # 1a. MetalTemplateBuffer + pointwise is allowed (and blocked under cpp_wrapper)
        with make_sched(lambda a, b: torch.mm(a, b).relu(), a_can, b_can) as (
            _,
            sched_relu,
            _,
        ):
            self.assertEqual(len(sched_relu.nodes), 1)
            self.assertTrue(sched_relu.nodes[0].is_template())
            self.assertEqual(len(list(sched_relu.nodes[0].get_nodes())), 2)

        with make_sched(
            lambda a, b: torch.mm(a, b).relu(), a_can, b_can, cpp_wrapper=True
        ) as (graph_cpp, sched_cpp, mps_cpp):
            self.assertEqual(len(sched_cpp.nodes), 2)
            self.assertFalse(mps_cpp.can_fuse(sched_cpp.nodes[0], sched_cpp.nodes[1]))
            graph_cpp.cpp_wrapper = False
            self.assertTrue(mps_cpp.can_fuse(sched_cpp.nodes[0], sched_cpp.nodes[1]))

        # 1b. MetalTemplateBuffer + reduction is rejected
        with make_sched(lambda a, b: torch.mm(a, b).sum(dim=-1), a_can, b_can) as (
            _,
            sched_red,
            mps_red,
        ):
            self.assertEqual(len(sched_red.nodes), 2)
            self.assertFalse(mps_red.can_fuse(sched_red.nodes[0], sched_red.nodes[1]))

        # 1c. MetalTemplateBuffer + transposed / non-matching read is rejected
        with make_sched(
            lambda a, b: (torch.mm(a, b).t() + 1.0).contiguous(), a_can, b_can
        ) as (_, sched_t1, mps_t1):
            self.assertEqual(len(sched_t1.nodes), 2)
            self.assertFalse(mps_t1.can_fuse(sched_t1.nodes[0], sched_t1.nodes[1]))

        # Square M == N with transposed read in x + x.t()
        sq = torch.randn(32, 32, device="mps", dtype=torch.float32)

        def sq_transpose_add(x):
            m = torch.mm(x, x)
            return m + m.t()

        with make_sched(sq_transpose_add, sq) as (
            _,
            sched_sq_t,
            mps_sq_t,
        ):
            self.assertEqual(len(sched_sq_t.nodes), 2)
            self.assertFalse(
                mps_sq_t.can_fuse(sched_sq_t.nodes[0], sched_sq_t.nodes[1])
            )

        # Windowed / roll mismatched index read
        with make_sched(
            lambda a, b: torch.mm(a, b).roll(1, dims=1), a_can, b_can
        ) as (_, sched_roll, mps_roll):
            self.assertEqual(len(sched_roll.nodes), 2)
            self.assertFalse(
                mps_roll.can_fuse(sched_roll.nodes[0], sched_roll.nodes[1])
            )

        # Indirect indexing in epilogue is rejected (avoids error_buf in MetalTemplateKernel)
        tbl_ind = torch.randn(10, 65, device="mps", dtype=torch.float32)
        idx_ind = torch.randint(0, 10, (17,), device="mps")
        with make_sched(
            lambda a, b, tbl, idx: torch.mm(a, b) + tbl[idx],
            a_can,
            b_can,
            tbl_ind,
            idx_ind,
        ) as (_, sched_ind, mps_ind):
            self.assertEqual(len(sched_ind.nodes), 2)
            self.assertFalse(mps_ind.can_fuse(sched_ind.nodes[0], sched_ind.nodes[1]))
        with self._lower_mm_to_metal_template():
            act_ind, (code_ind,) = run_and_get_code(
                torch.compile(
                    lambda a, b, tbl, idx: torch.mm(a, b).relu() + tbl[idx],
                    dynamic=True,
                ),
                a_can,
                b_can,
                tbl_ind,
                idx_ind,
            )
        self.assertEqual(
            act_ind,
            torch.mm(a_can, b_can).relu() + tbl_ind[idx_ind],
            rtol=1e-4,
            atol=1e-4,
        )
        self.assertEqual(code_ind.count("async_compile.metal("), 2)

        # 1d. >30 buffer args is rejected, <=30 is allowed
        def make_many_fn(num_extra):
            def fn(a, b, *extras):
                out = torch.mm(a, b)
                for e in extras[:num_extra]:
                    out = out + e
                return out

            return fn

        extras_over = [
            torch.randn(17, 65, device="mps", dtype=torch.float32)
            for _ in range(MetalKernel.max_buffer_args - 3)
        ]
        # 28 extras + a + b + out = 31 > 30: must not fuse all into one kernel
        with make_sched(
            make_many_fn(len(extras_over)), a_can, b_can, *extras_over
        ) as (_, sched_over, _):
            self.assertGreater(len(sched_over.nodes), 1)

        extras_ok = extras_over[: MetalKernel.max_buffer_args - 7]  # fits within 30
        with make_sched(
            make_many_fn(len(extras_ok)), a_can, b_can, *extras_ok
        ) as (_, sched_ok, _):
            self.assertEqual(len(sched_ok.nodes), 1)

        # 1d-dyn. Dynamic-shape sizevars subtract from Metal's 31-arg ceiling
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        @contextlib.contextmanager
        def make_symbolic_sched(num_extra):
            shape_env = ShapeEnv()
            with FakeTensorMode(shape_env=shape_env) as fake_mode:
                a_sym = fake_mode.from_tensor(torch.empty(17, 32, device="mps"))
                b_sym = fake_mode.from_tensor(torch.empty(32, 65, device="mps"))
                ext_sym = [
                    fake_mode.from_tensor(torch.empty(17, 65, device="mps"))
                    for _ in range(num_extra)
                ]
                gm = make_fx(
                    make_many_fn(num_extra),
                    tracing_mode="symbolic",
                    decomposition_table=select_decomp_table(),
                )(a_sym, b_sym, *ext_sym)
                ph_vals = [n.meta["val"] for n in gm.graph.nodes if n.op == "placeholder"]
                graph = GraphLowering(gm, shape_env=shape_env)
                with (
                    self._lower_mm_to_metal_template(),
                    V.set_graph_handler(graph),
                    V.set_debug_handler(DebugContext()),
                ):
                    graph.run(*ph_vals)
                    sched = Scheduler(graph.operations)
                    yield sched, MetalScheduling(sched)

        # 24 extras + a + b + out (27 buffers) + 3 dynamic sizevars = 30 <= 30
        with make_symbolic_sched(24) as (sched_sym_ok, _):
            self.assertEqual(len(sched_sym_ok.nodes), 1)

        # 25 extras + a + b + out (28 buffers) + 3 dynamic sizevars = 31 > 30
        with make_symbolic_sched(25) as (sched_sym_over, mps_sym_over):
            self.assertEqual(len(sched_sym_over.nodes), 2)
            self.assertFalse(
                mps_sym_over.can_fuse(sched_sym_over.nodes[0], sched_sym_over.nodes[1])
            )

        with self._lower_mm_to_metal_template():
            extras_dyn = extras_over[:25]
            act_dyn_cap, (code_dyn_cap,) = run_and_get_code(
                torch.compile(make_many_fn(25), dynamic=True),
                a_can,
                b_can,
                *extras_dyn,
            )
        self.assertEqual(
            act_dyn_cap,
            make_many_fn(25)(a_can, b_can, *extras_dyn),
            rtol=1e-4,
            atol=1e-4,
        )
        self.assertGreater(code_dyn_cap.count("async_compile.metal("), 1)

        # 1e. External template remains rejected by can_fuse
        ext_a = torch.randn(17, 65, device="mps", dtype=torch.float32)
        ext_b = torch.randn(17, 65, device="mps", dtype=torch.float32)
        with make_sched(
            lambda x, y: (x + y).relu(), ext_a, ext_b, use_external=True
        ) as (_, sched_ext, mps_ext):
            self.assertEqual(len(sched_ext.nodes), 2)
            self.assertFalse(mps_ext.can_fuse(sched_ext.nodes[0], sched_ext.nodes[1]))

        # 1f. node2.is_template() rejected
        with make_sched(
            lambda a, b: (torch.mm(a, b).relu(), torch.mm(a, b)), a_can, b_can
        ) as (_, sched_two, mps_two):
            tpl_nodes = [n for n in sched_two.nodes if n.is_template()]
            self.assertTrue(len(tpl_nodes) >= 1)
            if len(tpl_nodes) >= 2:
                self.assertFalse(mps_two.can_fuse(tpl_nodes[0], tpl_nodes[1]))

        # 2. End-to-end fused epilogue execution & MSL codegen verification
        torch.manual_seed(0)
        m, n, k = 17, 65, 33
        for dtype, tol in [
            (torch.float32, dict(rtol=1e-4, atol=1e-4)),
            (torch.float16, dict(rtol=5e-3, atol=5e-3)),
            (torch.bfloat16, dict(rtol=2e-2, atol=2e-2)),
        ]:
            a = torch.randn(m, k, device="mps", dtype=dtype)
            b = torch.randn(k, n, device="mps", dtype=dtype)
            res_t = torch.randn(m, n, device="mps", dtype=dtype)
            scale_t = torch.randn(m, n, device="mps", dtype=dtype)
            bias_1d = torch.randn(n, device="mps", dtype=dtype)

            epilogues = [
                ("relu", lambda x, y, r, s, bi: torch.mm(x, y).relu(), False),
                (
                    "gelu_exact",
                    lambda x, y, r, s, bi: torch.nn.functional.gelu(
                        torch.mm(x, y), approximate="none"
                    ),
                    True,
                ),
                (
                    "gelu_tanh",
                    lambda x, y, r, s, bi: torch.nn.functional.gelu(
                        torch.mm(x, y), approximate="tanh"
                    ),
                    False,
                ),
                (
                    "silu",
                    lambda x, y, r, s, bi: torch.nn.functional.silu(torch.mm(x, y)),
                    False,
                ),
                (
                    "add_mul_chain",
                    lambda x, y, r, s, bi: (
                        torch.nn.functional.silu(torch.mm(x, y) + r) * s
                    ),
                    False,
                ),
                (
                    "bias_2d_epilogue",
                    lambda x, y, r, s, bi: torch.nn.functional.gelu(
                        torch.mm(x, y) + bi, approximate="none"
                    ),
                    True,
                ),
            ]
            for ep_name, fn, expects_special_math in epilogues:
                with self._lower_mm_to_metal_template():
                    actual, (code,) = run_and_get_code(
                        torch.compile(fn), a, b, res_t, scale_t, bias_1d
                    )
                expected = fn(a, b, res_t, scale_t, bias_1d)
                self.assertEqual(actual, expected, **tol, msg=f"{dtype} {ep_name}")
                self.assertEqual(code.count("async_compile.metal("), 1)
                self.assertEqual(code.count("empty_strided("), 1)
                self.assertIn("simdgroup_matrix<float, 8, 8>", code)
                frag_t = {
                    torch.float32: "float",
                    torch.float16: "half",
                    torch.bfloat16: "bfloat",
                }[dtype]
                self.assertIn(f"simdgroup_matrix<{frag_t}, 8, 8>", code)
                if expects_special_math:
                    self.assertIn("special_math", code)
                    self.assertIn("c10::metal::erf", code)

        # 3. flag_template_buffer_has_other_users=True + multi-output epilogue
        a32 = torch.randn(17, 33, device="mps", dtype=torch.float32)
        b32 = torch.randn(33, 65, device="mps", dtype=torch.float32)

        def multi_user_fn(x, y):
            mm_out = torch.mm(x, y)
            return mm_out, mm_out.relu()

        with self._lower_mm_to_metal_template():
            (act_mm, act_relu), (code_multi,) = run_and_get_code(
                torch.compile(multi_user_fn), a32, b32
            )
        exp_mm, exp_relu = multi_user_fn(a32, b32)
        self.assertEqual(act_mm, exp_mm, rtol=1e-4, atol=1e-4)
        self.assertEqual(act_relu, exp_relu, rtol=1e-4, atol=1e-4)
        self.assertEqual(code_multi.count("async_compile.metal("), 1)
        self.assertEqual(code_multi.count("empty_strided("), 2)

        # 4. Dynamic shapes + addmm + epilogue + 1x1 collapsed-0D + bool/where epilogue
        with self._lower_mm_to_metal_template():
            dyn_fn = torch.compile(
                lambda x, y, r: torch.nn.functional.gelu(
                    torch.mm(x, y) + r, approximate="none"
                ),
                dynamic=True,
            )
            r32 = torch.randn(17, 65, device="mps", dtype=torch.float32)
            act_dyn, (code_dyn,) = run_and_get_code(dyn_fn, a32, b32, r32)
            self.assertEqual(
                act_dyn,
                torch.nn.functional.gelu(torch.mm(a32, b32) + r32, approximate="none"),
                rtol=1e-4,
                atol=1e-4,
            )
            self.assertEqual(code_dyn.count("async_compile.metal("), 1)
            self.assertEqual(code_dyn.count("empty_strided("), 1)

            def where_fn(x, y, r):
                mm_out = torch.mm(x, y)
                return torch.where(mm_out > 0, mm_out, r)

            act_where, (code_where,) = run_and_get_code(
                torch.compile(where_fn), a32, b32, r32
            )
            self.assertEqual(act_where, where_fn(a32, b32, r32), rtol=1e-4, atol=1e-4)
            self.assertEqual(code_where.count("async_compile.metal("), 1)

        bias32 = torch.randn(65, device="mps", dtype=torch.float32)
        with self._lower_mm_to_metal_template(has_bias=True):
            act_addmm, (code_addmm,) = run_and_get_code(
                torch.compile(
                    lambda bi, x, y: torch.addmm(bi, x, y, alpha=0.5, beta=1.5).relu()
                ),
                bias32,
                a32,
                b32,
            )
        self.assertEqual(
            act_addmm,
            torch.addmm(bias32, a32, b32, alpha=0.5, beta=1.5).relu(),
            rtol=1e-4,
            atol=1e-4,
        )
        self.assertEqual(code_addmm.count("async_compile.metal("), 1)
        self.assertEqual(code_addmm.count("empty_strided("), 1)

        a1 = torch.randn(1, 4, device="mps", dtype=torch.float32)
        b1 = torch.randn(4, 1, device="mps", dtype=torch.float32)
        with self._lower_mm_to_metal_template():
            act_1x1, (code_1x1,) = run_and_get_code(
                torch.compile(lambda x, y: torch.mm(x, y).relu()), a1, b1
            )
        self.assertEqual(act_1x1, torch.mm(a1, b1).relu(), rtol=1e-4, atol=1e-4)
        self.assertEqual(code_1x1.count("async_compile.metal("), 1)
        self.assertEqual(code_1x1.count("empty_strided("), 1)

        # Non-coalesced 2D epilogue (len(var_ranges) == 2) via strided residual
        res_2d = torch.randn(17, 65 * 2, device="mps", dtype=torch.float32)[:, :65]

        def fn_2d(x, y, r):
            return torch.mm(x, y).relu() + r

        with make_sched(fn_2d, a32, b32, res_2d) as (_, sched_2d, _):
            self.assertEqual(len(sched_2d.nodes), 1)
            ep_nodes_2d = [
                n for n in sched_2d.nodes[0].get_nodes() if not n.is_template()
            ]
            self.assertEqual(len(ep_nodes_2d), 1)
            self.assertEqual(len(ep_nodes_2d[0]._body.var_ranges), 2)

        with self._lower_mm_to_metal_template():
            act_2d, (code_2d,) = run_and_get_code(
                torch.compile(fn_2d), a32, b32, res_2d
            )
        self.assertEqual(
            act_2d, fn_2d(a32, b32, res_2d), rtol=1e-4, atol=1e-4
        )
        self.assertEqual(code_2d.count("async_compile.metal("), 1)
        self.assertEqual(code_2d.count("empty_strided("), 1)

    def test_mps_gemm_epilogue_fusion(self):
        F = torch.nn.functional
        self.assertIn("METAL", inductor_config.max_autotune_gemm_backends)

        torch.manual_seed(0)
        m, n, k = 17, 131, 67

        def tol_for(dtype):
            if dtype == torch.float32:
                return dict(rtol=1e-4, atol=1e-4)
            if dtype == torch.float16:
                return dict(rtol=5e-3, atol=5e-3)
            return dict(rtol=2e-2, atol=2e-2)

        def run_case(
            fn,
            args,
            *,
            backend_mode,
            expected_metal_kernels=1,
            tol=None,
            dtype=torch.float32,
        ):
            torch._dynamo.reset()
            ctx = (
                inductor_config.patch(
                    force_disable_caches=True,
                    max_autotune_gemm_backends=backend_mode,
                )
                if backend_mode is not None
                else inductor_config.patch(force_disable_caches=True)
            )
            with ctx:
                compiled = torch.compile(fn, mode="max-autotune")
                actual, (code,) = run_and_get_code(compiled, *args)
            expected = fn(*args)
            tol_kwargs = tol or dict(rtol=1e-4, atol=1e-4)
            self.assertEqual(actual, expected, **tol_kwargs)
            if backend_mode == "METAL":
                self.assertNotIn("extern_kernels.mm", code)
                self.assertNotIn("extern_kernels.addmm", code)
                self.assertEqual(
                    code.count("async_compile.metal("), expected_metal_kernels
                )
                if torch.backends.mps.is_mpp_available():
                    self.assertIn("#if C10_METAL_HAS_MPP", code)
                    self.assertIn("mpp::tensor_ops::matmul2d", code)
                    self.assertIn("#else", code)
                else:
                    self.assertNotIn("mpp::tensor_ops::matmul2d", code)
                self.assertIn("simdgroup_matrix<float, 8, 8>", code)
                frag_t = {
                    torch.float32: "float",
                    torch.float16: "half",
                    torch.bfloat16: "bfloat",
                }[dtype]
                self.assertIn(f"simdgroup_matrix<{frag_t}, 8, 8>", code)
                self.assertIn("device const ", code)
            return code

        # 1. mm + epilogues, addmm + epilogues, F.linear + residual, and gated FFN
        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            tol = tol_for(dtype)
            x = torch.randn(m, k, device=self.device, dtype=dtype)
            w = torch.randn(k, n, device=self.device, dtype=dtype)
            x_t = torch.randn(k, m, device=self.device, dtype=dtype).t()
            w_t = torch.randn(n, k, device=self.device, dtype=dtype).t()
            bias = torch.randn(n, device=self.device, dtype=dtype)
            residual = torch.randn(m, n, device=self.device, dtype=dtype)
            w_lin = torch.randn(n, k, device=self.device, dtype=dtype)
            w_gate = torch.randn(k, n, device=self.device, dtype=dtype)
            w_up = torch.randn(k, n, device=self.device, dtype=dtype)

            cases = [
                ("mm_relu", lambda a, b: torch.mm(a, b).relu(), (x, w), 1),
                (
                    "mm_gelu_exact",
                    lambda a, b: F.gelu(torch.mm(a, b), approximate="none"),
                    (x_t, w_t),
                    1,
                ),
                (
                    "mm_gelu_tanh",
                    lambda a, b: F.gelu(torch.mm(a, b), approximate="tanh"),
                    (x, w),
                    1,
                ),
                ("mm_silu", lambda a, b: F.silu(torch.mm(a, b)), (x, w), 1),
                (
                    "addmm_gelu",
                    lambda bi, a, b: F.gelu(
                        torch.addmm(bi, a, b), approximate="tanh"
                    ),
                    (bias, x, w),
                    1,
                ),
                (
                    "addmm_silu",
                    lambda bi, a, b: F.silu(torch.addmm(bi, a, b)),
                    (bias, x_t, w_t),
                    1,
                ),
                (
                    "addmm_alpha_beta",
                    lambda bi, a, b: torch.addmm(bi, a, b, alpha=0.5, beta=1.5).relu(),
                    (bias, x, w),
                    1,
                ),
                (
                    "linear_residual_silu",
                    lambda a, wt, bi, res: F.silu(F.linear(a, wt, bi) + res),
                    (x, w_lin, bias, residual),
                    1,
                ),
                (
                    "gated_ffn",
                    lambda a, wg, wu: F.silu(a @ wg) * (a @ wu),
                    (x, w_gate, w_up),
                    2,
                ),
            ]
            for _, fn, args, expected_kernels in cases:
                for backend_mode in ("METAL", None):
                    run_case(
                        fn,
                        args,
                        backend_mode=backend_mode,
                        expected_metal_kernels=expected_kernels,
                        tol=tol,
                        dtype=dtype,
                    )

        # 2. Multi-user intermediate (both raw GEMM output and epilogue output returned)
        x32 = torch.randn(m, k, device=self.device, dtype=torch.float32)
        w32 = torch.randn(k, n, device=self.device, dtype=torch.float32)

        def multi_user_fn(a, b):
            y = torch.mm(a, b)
            z = F.silu(y)
            return y, z

        for backend_mode in ("METAL", None):
            code = run_case(
                multi_user_fn,
                (x32, w32),
                backend_mode=backend_mode,
                expected_metal_kernels=1,
            )
            if backend_mode == "METAL":
                self.assertEqual(code.count("empty_strided("), 2)

        # 3. Safety fallbacks: reduction NOT fused, K == 0, and cpp_wrapper=True
        code_red = run_case(
            lambda a, b: (a @ b).sum(dim=-1),
            (x32, w32),
            backend_mode="METAL",
            expected_metal_kernels=2,
        )
        self.assertEqual(code_red.count("async_compile.metal("), 2)

        a_k0 = torch.empty(8, 0, device=self.device, dtype=torch.float32)
        b_k0 = torch.empty(0, 8, device=self.device, dtype=torch.float32)
        code_k0 = run_case(
            lambda a, b: torch.mm(a, b).relu(),
            (a_k0, b_k0),
            backend_mode=None,
        )
        self.assertIn("extern_kernels.mm", code_k0)

        # cpp_wrapper=True disables MetalMMTemplate and falls back to ATen mm
        torch._dynamo.reset()
        with inductor_config.patch(force_disable_caches=True, cpp_wrapper=True):
            compiled_cpp = torch.compile(torch.mm, mode="max-autotune")
            act_cpp, code_cpp = run_and_get_cpp_code(compiled_cpp, x32, w32)
        self.assertEqual(act_cpp, torch.mm(x32, w32), rtol=1e-4, atol=1e-4)
        self.assertTrue("aoti_torch_mps_mm_out" in code_cpp or "mm" in code_cpp)
        self.assertNotIn("matmul2d_descriptor", code_cpp)
        self.assertNotIn("simdgroup_matrix", code_cpp)

        class _MMReluMod(torch.nn.Module):
            def forward(self, a, b):
                return torch.mm(a, b).relu()

        ep = torch.export.export(_MMReluMod().to(self.device), (x32, w32))
        with inductor_config.patch(force_disable_caches=True, max_autotune=True):
            pkg_path, code_aoti = run_and_get_cpp_code(
                torch._inductor.aoti_compile_and_package, ep
            )
        self.assertTrue("aoti_torch_mps_mm_out" in code_aoti or "mm" in code_aoti)
        self.assertNotIn("matmul2d_descriptor", code_aoti)
        self.assertNotIn("simdgroup_matrix", code_aoti)
        aoti_mod = torch._inductor.aoti_load_package(pkg_path)
        self.assertEqual(
            aoti_mod(x32, w32), torch.mm(x32, w32).relu(), rtol=1e-4, atol=1e-4
        )
        # Also verify MetalMMTemplate works when benchmark_template_fusion=True
        torch._dynamo.reset()
        with inductor_config.patch(
            force_disable_caches=True,
            max_autotune_gemm_backends="METAL",
            benchmark_template_fusion=True,
        ):
            act_btf, (code_btf,) = run_and_get_code(
                torch.compile(lambda a, b: torch.mm(a, b).relu(), mode="max-autotune"),
                x32,
                w32,
            )
        self.assertEqual(act_btf, torch.mm(x32, w32).relu(), rtol=1e-4, atol=1e-4)
        self.assertEqual(code_btf.count("async_compile.metal("), 1)

        # 4. Non-unit-stride 2D views exercise the simdgroup_matrix fallback path
        a_strided = torch.randn(32, 64, device=self.device, dtype=torch.float16)[:, ::2]
        b_strided = torch.randn(64, 64, device=self.device, dtype=torch.float16)[::2, :]
        run_case(
            lambda a, b: torch.mm(a, b).relu(),
            (a_strided, b_strided),
            backend_mode=None,
            tol=tol_for(torch.float16),
            dtype=torch.float16,
        )
        torch._dynamo.reset()
        with self._lower_mm_to_metal_template(require_stride1=False):
            act_simd, (code_simd,) = run_and_get_code(
                torch.compile(lambda a, b: torch.mm(a, b).relu()),
                a_strided,
                b_strided,
            )
        self.assertEqual(
            act_simd,
            torch.mm(a_strided, b_strided).relu(),
            **tol_for(torch.float16),
        )
        self.assertEqual(code_simd.count("async_compile.metal("), 1)
        self.assertNotIn("mpp::tensor_ops::matmul2d", code_simd)
        self.assertIn("simdgroup_matrix<half, 8, 8>", code_simd)

        # 5. Default MultiTemplateBuffer max-autotune selects fused MetalMMTemplate on FFN shapes
        ffn_x = torch.randn(128, 2048, device=self.device, dtype=torch.float16)
        ffn_w = torch.randn(2048, 8192, device=self.device, dtype=torch.float16)
        ffn_bias = torch.randn(8192, device=self.device, dtype=torch.float16)
        for fn_ffn, args_ffn in [
            (lambda a, b: torch.mm(a, b).relu(), (ffn_x, ffn_w)),
            (
                lambda bi, a, b: F.gelu(torch.addmm(bi, a, b), approximate="tanh"),
                (ffn_bias, ffn_x, ffn_w),
            ),
        ]:
            torch._dynamo.reset()
            with inductor_config.patch(force_disable_caches=True):
                act_ffn, (code_ffn,) = run_and_get_code(
                    torch.compile(fn_ffn, mode="max-autotune"), *args_ffn
                )
            self.assertEqual(act_ffn, fn_ffn(*args_ffn), **tol_for(torch.float16))
            if torch.backends.mps.is_mpp_available():
                self.assertEqual(code_ffn.count("async_compile.metal("), 1)
                self.assertNotIn("extern_kernels.mm", code_ffn)
                self.assertNotIn("extern_kernels.addmm", code_ffn)
                self.assertIn("mpp::tensor_ops::matmul2d", code_ffn)

        # 6. benchmark_template_fusion=True under default max_autotune_gemm_backends
        torch._dynamo.reset()
        with inductor_config.patch(
            force_disable_caches=True,
            benchmark_template_fusion=True,
        ):
            act_btf_def, (code_btf_def,) = run_and_get_code(
                torch.compile(lambda a, b: torch.mm(a, b).relu(), mode="max-autotune"),
                ffn_x,
                ffn_w,
            )
        self.assertEqual(
            act_btf_def, torch.mm(ffn_x, ffn_w).relu(), **tol_for(torch.float16)
        )
        if torch.backends.mps.is_mpp_available():
            self.assertEqual(code_btf_def.count("async_compile.metal("), 1)
            self.assertNotIn("extern_kernels.mm", code_btf_def)

        # 7. Dynamic-shape max-autotune compiles once with runtime mpp_fits check
        torch._dynamo.reset()
        with inductor_config.patch(
            force_disable_caches=True,
            max_autotune_gemm_backends="METAL",
        ):
            dyn_compiled = torch.compile(
                lambda a, b: F.silu(torch.mm(a, b)),
                mode="max-autotune",
                dynamic=True,
            )
            a_dyn1 = torch.randn(33, 65, device=self.device, dtype=torch.float32)
            b_dyn1 = torch.randn(65, 65, device=self.device, dtype=torch.float32)
            act_dyn1, (code_dyn1,) = run_and_get_code(dyn_compiled, a_dyn1, b_dyn1)
            a_dyn2 = torch.randn(129, 65, device=self.device, dtype=torch.float32)
            b_dyn2 = torch.randn(65, 65, device=self.device, dtype=torch.float32)
            act_dyn2 = dyn_compiled(a_dyn2, b_dyn2)
        self.assertEqual(
            act_dyn1, F.silu(torch.mm(a_dyn1, b_dyn1)), rtol=1e-4, atol=1e-4
        )
        self.assertEqual(
            act_dyn2, F.silu(torch.mm(a_dyn2, b_dyn2)), rtol=1e-4, atol=1e-4
        )
        if torch.backends.mps.is_mpp_available():
            self.assertIn("const bool mpp_fits", code_dyn1)
        for z_a, z_b in [((0, 65), (65, 65)), ((33, 65), (65, 0)), ((33, 0), (0, 65))]:
            da = torch.randn(*z_a, device=self.device, dtype=torch.float32)
            db = torch.randn(*z_b, device=self.device, dtype=torch.float32)
            self.assertEqual(
                dyn_compiled(da, db), F.silu(torch.mm(da, db)), rtol=1e-4, atol=1e-4
            )

        # 8. Host is_mpp_available()=False omits MPP headers and runs via simdgroup_matrix
        torch._dynamo.reset()
        with (
            patch("torch.backends.mps.is_mpp_available", return_value=False),
            inductor_config.patch(
                force_disable_caches=True,
                max_autotune_gemm_backends="METAL",
            ),
        ):
            act_no_mpp, (code_no_mpp,) = run_and_get_code(
                torch.compile(lambda a, b: F.silu(torch.mm(a, b)), mode="max-autotune"),
                a_dyn1,
                b_dyn1,
            )
        self.assertEqual(
            act_no_mpp, F.silu(torch.mm(a_dyn1, b_dyn1)), rtol=1e-4, atol=1e-4
        )
        self.assertNotIn("MetalPerformancePrimitives", code_no_mpp)
        self.assertNotIn("mpp::tensor_ops::matmul2d", code_no_mpp)
        self.assertIn("simdgroup_matrix<float, 8, 8>", code_no_mpp)

        # 9. 3D/4D Transformer F.linear epilogue fusion & transposed-read rejection
        x3d = torch.randn(2, 33, 67, device=self.device, dtype=torch.float16)
        w3d = torch.randn(131, 67, device=self.device, dtype=torch.float16)
        b3d = torch.randn(131, device=self.device, dtype=torch.float16)
        res3d = torch.randn(2, 33, 131, device=self.device, dtype=torch.float16)
        bcast_res3d = torch.randn(1, 33, 131, device=self.device, dtype=torch.float16)
        w4d = torch.randn(128, 67, device=self.device, dtype=torch.float16)
        bias4d = torch.randn(1, 1, 4, 32, device=self.device, dtype=torch.float16)

        for fn_nd, args_nd, exp_kernels in [
            (
                lambda x, w, b, r: F.gelu(F.linear(x, w, b) + r),
                (x3d, w3d, b3d, res3d),
                1,
            ),
            (
                lambda x, w, r: F.silu(F.linear(x, w) + r),
                (x3d, w3d, bcast_res3d),
                1,
            ),
            (
                lambda x, w, b4: F.silu(F.linear(x, w).view(2, 33, 4, 32) + b4),
                (x3d, w4d, bias4d),
                1,
            ),
            (
                lambda x, w: (F.linear(x, w).transpose(1, 2) + 1.0).contiguous(),
                (x3d, w3d),
                2,
            ),
        ]:
            run_case(
                fn_nd,
                args_nd,
                backend_mode="METAL",
                expected_metal_kernels=exp_kernels,
                tol=tol_for(torch.float16),
                dtype=torch.float16,
            )

        # 10. Low-precision accumulator truncation before integer cast epilogue
        a_trunc = torch.randn(33, 65, device=self.device, dtype=torch.float16)
        b_trunc = torch.randn(65, 97, device=self.device, dtype=torch.float16)
        torch._dynamo.reset()
        with inductor_config.patch(
            force_disable_caches=True,
            max_autotune_gemm_backends="METAL",
        ):
            act_int, (code_int,) = run_and_get_code(
                torch.compile(
                    lambda a, b: ((a @ b) * 4.0).to(torch.int64),
                    mode="max-autotune",
                ),
                a_trunc,
                b_trunc,
            )
        self.assertEqual(
            act_int,
            ((a_trunc @ b_trunc) * 4.0).to(torch.int64),
            rtol=0,
            atol=0,
        )
        self.assertEqual(code_int.count("async_compile.metal("), 1)

        # 11. Aliased inputs, in-graph nonzero offset slices, and autotune_in_subproc=True
        x_sq = torch.randn(67, 67, device=self.device, dtype=torch.float32)
        for fn_alias in [
            lambda x: F.silu(x @ x),
            lambda x: torch.addmm(x, x, x, alpha=0.5, beta=0.25).relu(),
        ]:
            run_case(
                fn_alias,
                (x_sq,),
                backend_mode="METAL",
                expected_metal_kernels=1,
            )

        xb = torch.randn(80, 100, device=self.device, dtype=torch.float16)
        wb = torch.randn(100, 140, device=self.device, dtype=torch.float16)
        rb = torch.randn(80, 140, device=self.device, dtype=torch.float16)
        run_case(
            lambda a, b, r: F.silu((a[5:38, 7:72] @ b[7:72, 11:108]) + r[5:38, 11:108]),
            (xb, wb, rb),
            backend_mode="METAL",
            expected_metal_kernels=1,
            tol=tol_for(torch.float16),
            dtype=torch.float16,
        )

        torch._dynamo.reset()
        with inductor_config.patch(
            force_disable_caches=True,
            autotune_in_subproc=True,
        ):
            act_subproc = torch.compile(
                lambda a, b: F.silu(a @ b), mode="max-autotune"
            )(a_trunc, b_trunc)
        self.assertEqual(
            act_subproc, F.silu(a_trunc @ b_trunc), **tol_for(torch.float16)
        )

        # 12. AOTAutograd forward + backward training with fused Metal GEMM epilogues
        class _SwiGLUMLP(torch.nn.Module):
            def __init__(self, d, h):
                super().__init__()
                self.w_gate = torch.nn.Parameter(torch.randn(d, h) * 0.05)
                self.w_up = torch.nn.Parameter(torch.randn(d, h) * 0.05)
                self.w_down = torch.nn.Parameter(torch.randn(h, d) * 0.05)
                self.b_down = torch.nn.Parameter(torch.randn(d) * 0.05)

            def forward(self, x):
                hidden = F.silu(x @ self.w_gate) * (x @ self.w_up)
                return (hidden @ self.w_down) + self.b_down + x

        torch._dynamo.reset()
        ref_mlp = _SwiGLUMLP(67, 131).to(device=self.device, dtype=torch.float32)
        test_mlp = copy.deepcopy(ref_mlp)
        x_ref = torch.randn(
            2, 17, 67, device=self.device, dtype=torch.float32, requires_grad=True
        )
        x_test = x_ref.detach().clone().requires_grad_(True)
        grad_out = torch.randn_like(x_ref)
        y_ref = ref_mlp(x_ref)
        y_ref.backward(grad_out)
        with inductor_config.patch(
            force_disable_caches=True,
            max_autotune_gemm_backends="METAL",
        ):
            y_test = torch.compile(test_mlp, mode="max-autotune")(x_test)
            y_test.backward(grad_out)
        self.assertEqual(y_test, y_ref, rtol=1e-3, atol=1e-3)
        self.assertEqual(x_test.grad, x_ref.grad, rtol=1e-3, atol=1e-3)
        for (_, p_test), (_, p_ref) in zip(
            test_mlp.named_parameters(), ref_mlp.named_parameters()
        ):
            self.assertEqual(p_test.grad, p_ref.grad, rtol=1e-3, atol=1e-3)


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS not available")
@instantiate_parametrized_tests
class MPSBasicTestsAOTI(TestCase):
    hw_classification = HardwareClassification.MPS

    @parametrize("over_cap", [False, True])
    def test_many_buffer_args(self, over_cap):
        class M(torch.nn.Module):
            def forward(self, x, *weights):
                return sum(weights, x)

        n = MetalKernel.max_buffer_args - 3 + over_cap
        dims = {0: torch.export.Dim("h"), 1: torch.export.Dim("w")}
        x = make_tensor(33, 65, device="mps", dtype=torch.float32)
        weights = make_tensor(n, 65, 33, device="mps", dtype=torch.float32).mT.unbind()
        shapes = (dims, (dims,) * n)
        _, code = run_and_get_cpp_code(self.check_model, M(), (x, *weights), shapes)
        self.assertEqual(code.count("kernel void "), 1 + over_cap)

    def check_model(self, m, inp, dynamic_shapes=None):
        res2 = m(*inp)
        ep = torch.export.export(m, inp, dynamic_shapes=dynamic_shapes)
        path = torch._inductor.aoti_compile_and_package(ep)
        m = torch._inductor.aoti_load_package(path)
        res = m(*inp)
        if not torch.allclose(res, res2):
            raise AssertionError

    def test_add_mps(self):
        class M(torch.nn.Module):
            def forward(self, x, y):
                return x + y

        inp = (torch.ones(3, 3, device="mps"), torch.ones(3, 3, device="mps"))
        m = M().to("mps")
        self.check_model(m, inp)

    def test_tanh_codegen(self):
        # Verify that tanh uses metal::precise::tanh in generated Metal shader
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.tanh()

        example_inputs = (torch.randn(1024, device="mps"),)
        model = Model()

        ep = torch.export.export(model, example_inputs)
        package_path = torch._export.aot_compile(ep.module(), example_inputs)

        with open(os.path.splitext(package_path)[0] + ".cpp") as cpp:
            src_code = cpp.read()
            # Verify metal::precise::tanh is used (not clamped version)
            FileCheck().check("metal::precise::tanh").run(src_code)

    def test_grid_stride(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x * 2 + 1

        inp = (torch.arange(20011, dtype=torch.float32, device="mps"),)
        dynamic = ({0: torch.export.Dim("n")},)
        for dynamic_shapes, bound in [(None, "20011"), (dynamic, "xnumel")]:
            with force_grid_stride():
                self.check_model(Model(), inp, dynamic_shapes=dynamic_shapes)
                package_path = torch._export.aot_compile(
                    Model(), inp, dynamic_shapes=dynamic_shapes
                )
            with open(os.path.splitext(package_path)[0] + ".cpp") as cpp:
                loop = f"xindex < {bound}; xindex += {FORCED_GRID_STRIDE})"
                self.assertEqual(cpp.read().count(loop), 1)

    def test_fallback_mps(self):
        class M(torch.nn.Module):
            def forward(self, x, y):
                return torch.nn.functional.linear(x, y)

        inp = (
            torch.randn(10, 10, device="mps"),
            torch.randn(10, 10, device="mps"),
        )
        m = M().to("mps")
        self.check_model(m, inp)

    def test_c10(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x):
                return torch.cat(tensors=torch.split(x, 4, dim=1), dim=-2)

        inp = (torch.randn(2, 8, device="mps"),)
        m = M().to("mps")
        self.check_model(m, inp)

    def test_two_const(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.y = torch.ones(3, 3, device="mps")
                self.z = torch.full((3, 3), 2, device="mps")

            def forward(self, x):
                return x + self.y + self.z

        inp = (torch.ones(3, 3, device="mps"),)
        m = Model().to(device="mps")
        self.check_model(m, inp)

    def test_simple_dynamic(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                add_0 = x + y
                return torch.nn.functional.relu(input=add_0, inplace=False)

        x = torch.randn(128, 2048, device="mps")
        y = torch.randn(128, 2048, device="mps")
        inp = (x, y)

        m = Model().to(device="mps")
        dim0_x = torch.export.Dim("dim0_x", min=1, max=2048)
        dynamic_shapes = {"x": {0: dim0_x}, "y": {0: dim0_x}}

        self.check_model(m, inp, dynamic_shapes)

    def test_dynamic_cat(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, a, b):
                return torch.cat([a, b], dim=0)

        a = torch.randn(2, 4, device="mps")
        b = torch.randn(3, 4, device="mps")
        inp = (a, b)
        m = Model().to(device="mps")

        dim0_a = torch.export.Dim("dim0_a", min=1, max=10)
        dim0_b = torch.export.Dim("dim0_b", min=1, max=20)
        dynamic_shapes = {"a": {0: dim0_a}, "b": {0: dim0_b}}
        self.check_model(m, inp, dynamic_shapes)

    def test_reuse_kernel(self):
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x, y):
                a = torch.sin(x)
                b = torch.mm(a, y)
                c = torch.sin(b)
                d = torch.mm(b, c)
                return d

        example_inputs = (
            torch.randn(87, 87, device="mps"),
            torch.randn(87, 87, device="mps"),
        )
        model = Model()

        ep = torch.export.export(model, example_inputs)
        package_path = torch._export.aot_compile(ep.module(), example_inputs)

        target_str = "aoti_torch_mps_get_kernel_function("
        target_count = 1

        with open(os.path.splitext(package_path)[0] + ".cpp") as cpp:
            src_code = cpp.read()
            FileCheck().check_count(
                target_str,
                target_count,
                exactly=True,
            ).run(src_code)

    def test_shader_compile_error_raises(self):
        # A shader that fails to compile must surface as an exception rather
        # than killing the process. The shader library is built lazily inside
        # the generated handle getter, so the failure lands on the first run,
        # not at compile time. Without AOTI_TORCH_ERROR_CODE_CHECK the null
        # library handle reaches aoti_torch_mps_get_kernel_function, which
        # dereferences it and segfaults.
        class M(torch.nn.Module):
            def forward(self, x, y):
                return x - y

        inp = (torch.ones(3, 3, device="mps"), torch.ones(3, 3, device="mps"))
        ep = torch.export.export(M().to("mps"), inp)

        with patch(
            "torch._inductor.codegen.mps._embed_headers",
            return_value="__DELIBERATE_MSL_SYNTAX_ERROR__;",
        ):
            path = torch._inductor.aoti_compile_and_package(ep)

        m = torch._inductor.aoti_load_package(path)
        # The Metal compiler diagnostic must reach Python, not just some error.
        with self.assertRaisesRegex(RuntimeError, "__DELIBERATE_MSL_SYNTAX_ERROR__"):
            m(*inp)

    def test_kernel_function_lookup_error_raises(self):
        # Covers the second shim call, which the test above never reaches
        # because it fails at the first. Renaming the kernel symbol leaves a
        # library that compiles but contains no "generated_kernel", so the
        # lookup fails. Without AOTI_TORCH_ERROR_CODE_CHECK the null function
        # handle reaches aoti_torch_mps_run_command_block and segfaults.
        class M(torch.nn.Module):
            def forward(self, x, y):
                return x * y

        inp = (torch.ones(3, 3, device="mps"), torch.ones(3, 3, device="mps"))
        ep = torch.export.export(M().to("mps"), inp)

        headers = (
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "#define generated_kernel renamed_kernel\n"
        )
        with patch("torch._inductor.codegen.mps._embed_headers", return_value=headers):
            path = torch._inductor.aoti_compile_and_package(ep)

        m = torch._inductor.aoti_load_package(path)
        with self.assertRaisesRegex(
            RuntimeError, "Failed to create function state object"
        ):
            m(*inp)

    def test_compiled_model_does_not_depend_on_unused_openmp(self):
        # An MPS model runs on the GPU and calls no OpenMP function, but
        # _get_openmp_args asks for OpenMP on every macOS build, so without
        # -dead_strip_dylibs the library ends up in the load commands under the
        # absolute path it had on this machine. The artifact then loads nowhere
        # else. Reading the load commands rather than the link line is what
        # makes this fail if the flag stops having the effect it is added for.
        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1

        example_inputs = (torch.randn(8, device="mps"),)
        ep = torch.export.export(Model(), example_inputs)
        # Without libtorch is the configuration the stray dependency actually
        # hurts, an artifact meant to be opened somewhere else, and it is the
        # only one the flag is added for. At the default the flag does not
        # apply and this would be asserting against a build it says nothing
        # about.
        with inductor_config.patch({"aot_inductor.link_libtorch": False}):
            so_path = torch._export.aot_compile(ep.module(), example_inputs)

        listed = subprocess.run(
            ["otool", "-L", so_path], capture_output=True, check=True
        ).stdout.decode()
        deps = [
            line.split(" (compatibility", 1)[0].strip()
            for line in listed.splitlines()
            if " (compatibility" in line
        ]
        if not deps:
            raise AssertionError(f"otool reported no dependencies for {so_path}")

        # Named rather than counted, because a bare count tells whoever reads
        # the failure nothing about which library came back.
        openmp = [d for d in deps if "omp" in os.path.basename(d).lower()]
        if openmp:
            raise AssertionError(f"unused OpenMP dependency in {so_path}: {openmp}")

        # The other half of the property: a library the model does reach has to
        # survive. Every Mach-O object links libSystem, so if that is gone the
        # flag is stripping things it should not.
        if not any(os.path.basename(d).startswith("libSystem") for d in deps):
            raise AssertionError(f"expected libSystem among {deps}")


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    if torch.backends.mps.is_available():
        run_tests(needs="filelock")
