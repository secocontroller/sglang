import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from sglang.srt.hardware_backend.npu.attention import ascend_dsa_backend as dsa
from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (
    AscendDSAAttnBackend,
    AscendAttnBackend,
    can_skip_eagle_decode_cpu_lens,
    _iter_leaf_attn_backends,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=1, suite="extra-a-test-npu")


class _Leaf:
    """Minimal stand-in for an undeclared attention backend."""

    def __init__(self, **attrs):
        for key, value in attrs.items():
            setattr(self, key, value)


class _MultiStep:
    def __init__(self, *children):
        self.attn_backends = list(children)


class _Hybrid:
    def __init__(self, full, linear):
        self.full_attn_backend = full
        self.linear_attn_backend = linear


class MultiLayerEagleWorkerV2:
    """Name-matched stand-in for the multi-layer draft worker guard."""


def _clean_dsa(**attrs):
    backend = AscendDSAAttnBackend.__new__(AscendDSAAttnBackend)
    backend.supports_mirrorless_eagle_decode = True
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


def _clean_ascend(**attrs):
    backend = AscendAttnBackend.__new__(AscendAttnBackend)
    backend.supports_mirrorless_eagle_decode = True
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


class TestIterLeafBackends(unittest.TestCase):
    def test_flattens_multi_step_and_hybrid(self):
        tree = _MultiStep(_Hybrid(_Leaf(), _Leaf()), _Leaf())
        leaves = list(_iter_leaf_attn_backends([tree]))
        self.assertEqual(len(leaves), 3)
        self.assertTrue(all(isinstance(leaf, _Leaf) for leaf in leaves))

    def test_skips_none_entries(self):
        leaves = list(_iter_leaf_attn_backends([None, _Leaf()]))
        self.assertEqual(len(leaves), 1)

    def test_empty_input_yields_nothing(self):
        self.assertEqual(list(_iter_leaf_attn_backends([])), [])


class TestCanSkipEagleDecodeCpuLens(unittest.TestCase):
    def _run(self, *, env_needs_mirror=False, tbo=False, topk=1,
             algo="EAGLE", worker=None, backends=None):
        exec_mock = MagicMock()
        exec_mock.overlap.enable_two_batch_overlap = tbo
        spec_mock = MagicMock()
        spec_mock.speculative_eagle_topk = topk
        spec_mock.speculative_algorithm = algo
        with ExitStack() as stack:
            stack.enter_context(patch.object(dsa, "_is_npu", True))
            stack.enter_context(
                patch.object(dsa, "get_exec", return_value=exec_mock)
            )
            stack.enter_context(
                patch.object(dsa, "get_spec", return_value=spec_mock)
            )
            envs_mock = MagicMock()
            envs_mock.SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS.get.return_value = (
                env_needs_mirror
            )
            stack.enter_context(patch.object(dsa, "envs", envs_mock))
            return can_skip_eagle_decode_cpu_lens(
                backends if backends is not None else [_clean_dsa()],
                draft_worker=worker,
            )

    def test_clean_config_allows(self):
        self.assertTrue(self._run())

    def test_env_forces_mirror(self):
        self.assertFalse(self._run(env_needs_mirror=True))

    def test_tbo_keeps_mirror(self):
        self.assertFalse(self._run(tbo=True))

    def test_topk_gt_1_keeps_mirror(self):
        self.assertFalse(self._run(topk=2))

    def test_multi_layer_worker_keeps_mirror(self):
        self.assertFalse(self._run(worker=MultiLayerEagleWorkerV2()))

    def test_non_eagle_algorithm_keeps_mirror(self):
        self.assertFalse(self._run(algo="NONE"))

    def test_no_backends_keeps_mirror(self):
        self.assertFalse(self._run(backends=[]))

    def test_one_disallowed_leaf_vetoes_whole_tree(self):
        tree = _MultiStep(
            _Hybrid(_clean_dsa(), _clean_ascend(supports_mirrorless_eagle_decode=False)),
            _clean_dsa(),
        )
        self.assertFalse(self._run(backends=[tree]))

    def test_all_allowed_leaves_pass(self):
        tree = _MultiStep(
            _Hybrid(_clean_dsa(), _clean_ascend()),
            _clean_dsa(),
        )
        self.assertTrue(self._run(backends=[tree]))

    def test_undeclared_leaf_keeps_mirror(self):
        # Backends without the declaration (older / unknown classes) are
        # rejected: the declaration is opt-in, absence keeps the mirror.
        self.assertFalse(self._run(backends=[_Leaf()]))
        self.assertFalse(
            self._run(backends=[_Leaf(supports_mirrorless_eagle_decode=None)])
        )

    def test_kda_leaf_declares_support(self):
        # AscendKDAAttnBackend is not an AscendAttnBackend subclass, so it
        # must carry its own declaration (class attribute, no construction
        # needed); its shared base sets needs_cpu_seq_lens = False.
        from sglang.srt.hardware_backend.npu.attention.ascend_kda_backend import (
            AscendKDAAttnBackend,
        )

        self.assertIs(AscendKDAAttnBackend.supports_mirrorless_eagle_decode, True)


if __name__ == "__main__":
    unittest.main()
