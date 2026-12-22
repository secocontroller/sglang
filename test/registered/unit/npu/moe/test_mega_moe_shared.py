"""Regression tests for the Ascend 950 shared expert MegaMoE path."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")

maybe_stub_modules("sgl_kernel_npu")

from sglang.srt.hardware_backend.npu.moe import (  # noqa: E402
    mega_moe as mega,
    topk as npu_topk,
)
from sglang.srt.hardware_backend.npu.moe.mega_moe_shared import (  # noqa: E402
    MegaMoEForward,
    shared_expert_args,
)
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState  # noqa: E402
from sglang.srt.layers.moe.topk import TopKConfig  # noqa: E402
from sglang.srt.runtime_context import get_context, get_forward  # noqa: E402


class TestMegaMoEShared(CustomTestCase):
    def test_shared_fusion_keeps_xql_provider(self):
        with envs.SGLANG_NPU_USE_MEGA_MOE_XQL.override(True):
            for shared in (False, True):
                with envs.SGLANG_ENABLE_NPU_MEGA_MOE_SHARED.override(shared):
                    self.assertEqual(
                        mega._mega_moe_ops(),
                        (mega._mega_moe_xql, mega._get_symm_buffer_xql),
                    )

    def test_shared_mxfp8_layout_and_reload(self):
        def projection(n, k):
            weight = (torch.arange(n * k) % 17).reshape(n, k).to(torch.float8_e4m3fn)
            scale = torch.arange(n * k // 32).to(torch.uint8).reshape(n, k // 64, 2)
            return SimpleNamespace(
                weight=weight.T, weight_scale_inv=scale.transpose(0, 1), bias=None
            )

        config = SimpleNamespace(hidden_size=192, intermediate_size_per_partition=64)
        shared = SimpleNamespace(
            gate_up_proj=projection(128, 192), down_proj=projection(192, 64)
        )
        nd_args = shared_expert_args(shared, config)
        self.assertIs(nd_args, shared_expert_args(shared, config))
        args = shared_expert_args(shared, config, torch.clone)
        self.assertIs(args, shared_expert_args(shared, config, torch.clone))
        for i, proj in enumerate((shared.gate_up_proj, shared.down_proj), 1):
            w = args[f"shared_l{i}_weights"][0]
            sf = args[f"shared_l{i}_weights_sf"][0]
            nd_weight = nd_args[f"shared_l{i}_weights"][0]
            self.assertEqual(nd_weight.data_ptr(), proj.weight.data_ptr())
            self.assertNotEqual(w.data_ptr(), nd_weight.data_ptr())
            self.assertTrue(w.is_contiguous() and sf.is_contiguous())
            self.assertEqual(sf.dtype, torch.float8_e8m0fnu)
            torch.testing.assert_close(w[0].float().T, proj.weight.float())
            torch.testing.assert_close(
                sf[0].view(torch.uint8).transpose(0, 1), proj.weight_scale_inv
            )

        shared.down_proj.weight = torch.zeros_like(
            shared.down_proj.weight, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        new = shared_expert_args(shared, config, torch.clone)
        self.assertFalse(new["shared_l2_weights"][0].float().any())
        shared.gate_up_proj.weight_scale_inv = torch.ones(3, 128, 2)
        with self.assertRaisesRegex(ValueError, "MXFP8 projection 1"):
            shared_expert_args(shared, config, torch.clone)

    def test_shared_empty_rank_and_padding(self):
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUMXFP8MoEMethod,
        )

        layer = SimpleNamespace(
            w2_kernel=object.__new__(NPUMXFP8MoEMethod),
            w13_weight=torch.empty(2, 64, 128, dtype=torch.float8_e4m3fn),
            w13_weight_scale=torch.ones(2, 1, 128, 2, dtype=torch.uint8),
            w2_weight=torch.empty(2, 64, 64, dtype=torch.float8_e4m3fn),
            w2_weight_scale=torch.ones(2, 1, 64, 2, dtype=torch.uint8),
        )
        config = SimpleNamespace(
            layer=layer,
            activation="silu",
            gemm1_clamp_limit=None,
            gemm1_alpha=None,
            swiglu_limit=10.0,
        )

        def provider(
            x,
            topk_ids,
            topk_weights,
            l1_weights,
            l2_weights,
            sym_buffer,
            *,
            l1_weights_sf,
            l2_weights_sf,
            l1_weights_shared,
            l2_weights_shared,
            l1_weights_shared_sf,
            l2_weights_shared_sf,
        ):
            # Model the provider's unweighted shared add with a scalar MLP.
            self.assertGreater(x.shape[0], 0)
            self.assertEqual(topk_weights.dtype, torch.bfloat16)
            self.assertEqual(
                (l2_weights_shared, l1_weights_shared_sf, l2_weights_shared_sf),
                ([1.0], [2.0], [4.0]),
            )
            return x * (topk_weights.sum(1, keepdim=True) + l1_weights_shared[0]), None

        for rows in (0, 3):
            x = torch.ones(rows, 64)
            x[1:] = float("nan")
            ids = torch.tensor([[0, 1], [3, 1], [2, 0]], dtype=torch.int32)[:rows]
            weights = torch.full((rows, 2), 1.25)
            state = _MegaMoEState("ep", ids, weights, buffer_capacity=8)
            ctx = MegaMoEForward(
                {
                    "shared_l1_weights": [3.0],
                    "shared_l2_weights": [1.0],
                    "shared_l1_weights_sf": [2.0],
                    "shared_l2_weights_sf": [4.0],
                },
                fast_prep=True,
            )
            ctx.valid_ids = ids
            ctx.mask_weights(weights, torch.tensor(1))
            with (
                envs.SGLANG_NPU_USE_MEGA_MOE_XQL.override(True),
                envs.SGLANG_ENABLE_NPU_MEGA_MOE_SHARED.override(True),
                get_forward().scoped(npu_mega_moe_forward=ctx),
                patch.dict(
                    "sys.modules",
                    {
                        "npu_ops_transformer.ops.mega_moe": SimpleNamespace(
                            mega_moe=provider
                        )
                    },
                ),
                patch.object(mega, "_get_symm_buffer", return_value=object()),
                patch(
                    "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                    return_value=True,
                ),
            ):
                output = mega.run_mega_moe(x, config, state)
            torch.testing.assert_close(output, x.nan_to_num() * 5.5)


class TestMegaMoEForward(CustomTestCase):
    def test_fast_prep_keeps_valid_ids_without_recording(self):
        cfg = TopKConfig(top_k=2, scoring_func="sigmoid")
        ids = torch.tensor([[0, 1], [1, 2], [2, 0]], dtype=torch.int32)
        mega = MegaMoEForward(shared_args=None, fast_prep=True)
        with (
            get_context().override_server_args(expert_distribution_recorder_mode=None),
            get_forward().scoped(npu_mega_moe_forward=mega),
            patch.object(npu_topk, "capture_routed_experts_if_allowed"),
            patch.object(
                npu_topk, "get_global_expert_distribution_recorder"
            ) as recorder,
        ):
            result = npu_topk._finalize_topk_npu(
                topk_ids=ids,
                topk_weights=torch.ones(3, 2),
                router_logits=torch.zeros(3, 3),
                topk_config=cfg,
                num_token_non_padded=torch.tensor(2),
                expert_location_dispatch_info=None,
                layer_id=0,
            )
        self.assertIs(mega.valid_ids, result.topk_ids)
        self.assertEqual(mega.padding.tolist(), [[False], [False], [True]])
        self.assertEqual(result.topk_weights.tolist(), [[1, 1], [1, 1], [0, 0]])
        recorded = recorder.return_value.on_select_experts.call_args.kwargs["topk_ids"]
        self.assertIs(recorded, result.topk_ids)

    def test_shared_scale_and_padding(self):
        cfg = TopKConfig(top_k=2, scoring_func="sigmoid", routed_scaling_factor=2.5)
        x = torch.tensor([[2.0], [float("nan")]])
        ids = torch.tensor([[1, 2], [2, 0]], dtype=torch.int32)
        recorder = MagicMock()

        def gate(*, routed_scaling_factor, **kwargs):
            weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
            return weights * routed_scaling_factor, ids, None

        for already_scaled in (False, True):
            cfg.apply_routed_scaling_factor_on_output = already_scaled
            mega = MegaMoEForward(shared_args={}, fast_prep=True)
            with (
                get_context().override_server_args(
                    expert_distribution_recorder_mode="stat",
                ),
                get_forward().scoped(npu_mega_moe_forward=mega),
                patch.object(npu_topk, "moe_gating_top_k", gate),
                patch.object(npu_topk, "capture_routed_experts_if_allowed"),
                patch.object(
                    npu_topk,
                    "get_global_expert_distribution_recorder",
                    return_value=recorder,
                ),
            ):
                result = npu_topk.fused_topk_npu(
                    x, torch.zeros(2, 3), cfg, num_token_non_padded=torch.tensor(1)
                )
                inputs, routes, weights, mask = mega.prepare_inputs(
                    x, result.topk_ids, result.topk_weights
                )
            self.assertIsNone(mask)
            self.assertIsNone(get_forward().npu_mega_moe_forward)
            self.assertTrue(torch.equal(routes, ids))
            self.assertEqual(weights.tolist(), [[0.625, 1.875], [0.0, 0.0]])
            self.assertEqual(inputs.tolist(), [[2.0], [0.0]])
            recorded = recorder.on_select_experts.call_args.kwargs["topk_ids"]
            self.assertEqual(recorded.tolist(), [[1, 2], [-1, -1]])


if __name__ == "__main__":
    unittest.main()
