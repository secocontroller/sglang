import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (
    AscendDSAAttnBackend,
)
from sglang.srt.managers.overlap_utils import FutureMap
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


def resolve_decode(prefix):
    relay = FutureMap.__new__(FutureMap)
    relay.needs_cpu_seq_lens = True
    relay.can_skip_decode_cpu_lens = False
    relay.publish_ready = relay.fwd_prepare_d2h_stream = None
    relay.new_seq_lens_buf = torch.tensor([0, prefix], device="npu")
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        spec_info=SimpleNamespace(future_indices=torch.tensor([1], device="npu")),
    )
    relay.resolve_seq_lens_cpu(batch)
    return batch


def capture_verify():
    backend = AscendDSAAttnBackend.__new__(AscendDSAAttnBackend)
    backend.page_size = 128
    backend.max_kv_len = 257
    backend.speculative_num_draft_tokens = 6
    backend.dsa_index_kpool = 1
    # Physical page IDs 8, 9 and 10; none can be mistaken for zero padding.
    backend.req_to_token_pool = SimpleNamespace(
        req_to_token=(torch.arange(257, dtype=torch.int32, device="npu") + 1024)[None]
    )
    backend.forward_metadata = backend._create_forward_metadata()
    batch = SimpleNamespace(
        batch_size=1,
        forward_mode=ForwardMode.TARGET_VERIFY,
        req_pool_indices=torch.tensor([0], device="npu"),
        seq_lens=torch.tensor([1], device="npu"),
        seq_lens_cpu=torch.tensor([1]),
    )
    backend._initialize_dsa_metadata(batch, capture=True)
    return backend, batch


class TestDSAVerifyPages(unittest.TestCase):
    def test_overlap_decode_preserves_required_mirror(self):
        batch = resolve_decode(127)
        self.assertIsNotNone(batch.seq_lens_cpu)
        self.assertEqual(batch.seq_lens_cpu.device.type, "cpu")
        self.assertEqual(batch.seq_lens_cpu.tolist(), [127])
        self.assertEqual(batch.seq_lens_sum, 127)

    def test_verify_crosses_page_despite_stale_host_hint(self):
        backend, batch = capture_verify()
        decode = resolve_decode(127)
        batch.seq_lens, batch.seq_lens_cpu = decode.seq_lens, decode.seq_lens_cpu
        batch.max_seq_len_host = 122 + 6  # Prior host prefix + verify width.
        backend._replay_dsa_metadata(batch)
        md = backend.forward_metadata
        self.assertEqual(md.cache_lens_int32.tolist(), [133])
        self.assertEqual(md.real_page_table[0, :2].tolist(), [8, 9])

    def test_verify_reaches_last_partial_page(self):
        backend, batch = capture_verify()
        batch.seq_lens.fill_(251)
        batch.seq_lens_cpu.fill_(251)
        backend._replay_dsa_metadata(batch)
        md = backend.forward_metadata
        self.assertEqual(md.cache_lens_int32.tolist(), [257])
        self.assertEqual(md.real_page_table[0].tolist(), [8, 9, 10])


if __name__ == "__main__":
    unittest.main()
