import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention import ascend_dsa_backend as dsa
from sglang.srt.hardware_backend.npu.attention.ascend_backend import AscendAttnBackend
from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (
    AscendDSAAttnBackend,
)
from sglang.srt.hardware_backend.npu.attention.ascend_kda_backend import (
    AscendKDAAttnBackend,
)
from sglang.srt.managers import overlap_utils
from sglang.srt.managers.overlap_utils import decide_needs_cpu_seq_lens
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=1, suite="extra-a-test-npu")


def _make_dsa_backend(
    *,
    env_needs_mirror: bool = False,
    base_needs_cpu: bool = False,
    use_fia: bool = False,
    is_hybrid_swa: bool = False,
    use_quant_flash_attn: bool = False,
    enable_sparsity_driven_kv_offload: bool = False,
    enable_multi_layer_eagle: bool = False,
    topk: int = 1,
    algo: SpeculativeAlgorithm = SpeculativeAlgorithm.EAGLE,
    kpool: int = 1,
    max_kv_len: int = 1024,
) -> AscendDSAAttnBackend:
    def _fake_base_init(self, model_runner, speculative_step_id=0):
        self.needs_cpu_seq_lens = base_needs_cpu
        self.use_fia = use_fia
        self.is_hybrid_swa = is_hybrid_swa
        self.use_quant_flash_attn = use_quant_flash_attn
        self.enable_sparsity_driven_kv_offload = enable_sparsity_driven_kv_offload
        self.page_size = 128 * kpool
        self.max_kv_len = max_kv_len
        self.max_num_pages = (max_kv_len + self.page_size - 1) // self.page_size

    runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        spec_algorithm=algo,
    )
    spec_cfg = SimpleNamespace(
        enable_multi_layer_eagle=enable_multi_layer_eagle,
        speculative_eagle_topk=topk,
    )
    with ExitStack() as stack:
        stack.enter_context(
            envs.SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS.override(env_needs_mirror)
        )
        stack.enter_context(
            patch.object(AscendAttnBackend, "__init__", _fake_base_init)
        )
        stack.enter_context(patch.object(dsa, "get_spec", return_value=spec_cfg))
        stack.enter_context(
            patch.object(dsa, "get_dsa_index_kpool", return_value=kpool)
        )
        return AscendDSAAttnBackend(runner)


class TestAscendDSAMirrorlessGate(unittest.TestCase):
    def test_clean_eagle_topk1_opts_out_of_mirror(self):
        backend = _make_dsa_backend()
        self.assertFalse(backend.needs_cpu_seq_lens)

    def test_env_flag_keeps_mirror(self):
        self.assertTrue(_make_dsa_backend(env_needs_mirror=True).needs_cpu_seq_lens)

    def test_base_needs_cpu_keeps_mirror(self):
        self.assertTrue(_make_dsa_backend(base_needs_cpu=True).needs_cpu_seq_lens)

    def test_host_mirror_consumers_keep_mirror(self):
        for flag in (
            "use_fia",
            "is_hybrid_swa",
            "use_quant_flash_attn",
            "enable_sparsity_driven_kv_offload",
            "enable_multi_layer_eagle",
        ):
            with self.subTest(flag=flag):
                self.assertTrue(_make_dsa_backend(**{flag: True}).needs_cpu_seq_lens)

    def test_topk_gt_1_and_non_eagle_keep_mirror(self):
        self.assertTrue(_make_dsa_backend(topk=2).needs_cpu_seq_lens)
        self.assertTrue(
            _make_dsa_backend(algo=SpeculativeAlgorithm.NONE).needs_cpu_seq_lens
        )

    def test_frozen_kv_mtp_keeps_mirror(self):
        # is_eagle() also returns True for FROZEN_KV_MTP.
        backend = _make_dsa_backend(algo=SpeculativeAlgorithm.FROZEN_KV_MTP)
        self.assertTrue(backend.needs_cpu_seq_lens)

    def test_kpool_recomputes_max_num_pages(self):
        backend = _make_dsa_backend(kpool=4, max_kv_len=513)
        self.assertEqual(backend.page_size, 128)
        self.assertEqual(backend.max_num_pages, 5)

    def test_decide_needs_cpu_seq_lens_integration(self):
        clean_dsa = _make_dsa_backend()
        kda = AscendKDAAttnBackend.__new__(AscendKDAAttnBackend)
        exec_cfg = SimpleNamespace(
            overlap=SimpleNamespace(enable_two_batch_overlap=False)
        )
        spec_cfg = SimpleNamespace(speculative_algorithm="EAGLE")
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(overlap_utils, "get_exec", return_value=exec_cfg)
            )
            stack.enter_context(
                patch.object(overlap_utils, "get_spec", return_value=spec_cfg)
            )
            self.assertFalse(decide_needs_cpu_seq_lens((clean_dsa, kda)))
            self.assertTrue(decide_needs_cpu_seq_lens((clean_dsa, object())))

        exec_tbo = SimpleNamespace(
            overlap=SimpleNamespace(enable_two_batch_overlap=True)
        )
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(overlap_utils, "get_exec", return_value=exec_tbo)
            )
            stack.enter_context(
                patch.object(overlap_utils, "get_spec", return_value=spec_cfg)
            )
            self.assertTrue(decide_needs_cpu_seq_lens((clean_dsa,)))

    def test_batch_max_kv_len_mirrorless_bounds(self):
        backend = AscendDSAAttnBackend.__new__(AscendDSAAttnBackend)
        backend.max_kv_len = 512

        fb_with_hint = SimpleNamespace(seq_lens_cpu=None, max_seq_len_host=256)
        self.assertEqual(backend._batch_max_kv_len(fb_with_hint), 256)

        fb_no_hint = SimpleNamespace(seq_lens_cpu=None, max_seq_len_host=None)
        self.assertEqual(backend._batch_max_kv_len(fb_no_hint), 512)

        fb_overflow = SimpleNamespace(seq_lens_cpu=None, max_seq_len_host=640)
        with self.assertRaises(RuntimeError):
            backend._batch_max_kv_len(fb_overflow)


if __name__ == "__main__":
    unittest.main()
