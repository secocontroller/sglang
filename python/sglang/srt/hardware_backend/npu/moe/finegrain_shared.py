"""GLM shared-MXFP8 experts interleaved with the Ascend routed MoE stages.

Only stream dependencies change. Quantization and linear/activation operators
are the same ones used by the serial ModelSlim shared MLP.
"""

import torch


_STREAMS = {}
SCHEDULE_ATTRIBUTE = "_npu_finegrained_shared_schedule"


def get_shared_stream():
    device = torch.npu.current_device()
    if device not in _STREAMS:
        _STREAMS[device] = torch.npu.Stream(device=device)
    return _STREAMS[device]


def supports_finegrained(moe, hidden_states):
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUMXFP8LinearMethod,
    )
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUMXFP8MoEMethod,
    )
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.layers.quantization.modelslim.modelslim import (
        ModelSlimFusedMoEMethod,
        ModelSlimLinearMethod,
    )
    from sglang.srt.layers.quantization.modelslim.schemes.modelslim_mxfp8 import (
        ModelSlimMXFP8Scheme,
    )
    from sglang.srt.runtime_context import get_forward, get_lora

    shared = moe.shared_experts
    experts = moe.experts
    # The tuple/prequant branch of the native linear kernel returns BF16.
    # Preserve FP16 and unfamiliar backends through the original serial path.
    if (
        hidden_states.device.type != "npu"
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 2
        or getattr(get_forward(), "sp_active", False)
        or get_lora().enable_lora
        or get_lora().lora_paths
        or moe.is_hash
        or type(experts) is not FusedMoE
        or type(experts.quant_method) is not ModelSlimFusedMoEMethod
        or not experts.runner_backend.is_ascend()
        or type(experts.w13_kernel) is not NPUMXFP8MoEMethod
        or type(experts.w2_kernel) is not NPUMXFP8MoEMethod
        or type(experts.dispatcher) is not StandardDispatcher
        or experts.dispatcher.fp4_allgather
        or experts.moe_runner_config.swiglu_limit is None
        or experts.moe_runner_config.swiglu_limit <= 0
        or shared.swiglu_limit is None
        or shared.swiglu_limit <= 0
        or shared.down_proj.reduce_results
        or not shared.down_proj.input_is_parallel
        or shared.gate_up_proj.gather_output
        or hidden_states.shape[-1] % 64
        or shared.gate_up_proj.output_size_per_partition % 128
    ):
        return False
    for linear in (shared.gate_up_proj, shared.down_proj):
        if (
            type(linear.quant_method) is not ModelSlimLinearMethod
            or type(linear.scheme) is not ModelSlimMXFP8Scheme
            or type(linear.scheme.kernel) is not NPUMXFP8LinearMethod
            or getattr(linear, "mxfp8_tp_padding", None)
            or linear.bias is not None
        ):
            return False
    # Standard Ascend routing/GMM/finalize is functional even when the generic
    # `inplace` hint is True. Do not mutate that hint: GLM also uses it to select
    # an outer output-buffer policy.
    return True


class FineGrainedSharedSchedule:
    """One invocation's tensors/events; no state leaks between graph captures."""

    def __init__(self, shared_mlp, stream, hidden_states):
        from sgl_kernel_npu.operators import quant as npu_quant_ops

        self.mlp = shared_mlp
        self.stream = stream
        self.main = torch.npu.current_stream()
        self.output = None
        self.completed = False
        self._quant = npu_quant_ops.dynamic_mx_quant

        # Shared input quantization (Vector) overlaps the router gate (Cube).
        self.stream.wait_stream(self.main)
        with torch.npu.stream(self.stream):
            self.input_quant = self._quant(
                hidden_states.reshape(-1, hidden_states.shape[-1]),
                dst_type=torch.float8_e4m3fn,
            )
            self.input_ready = self.stream.record_event()
        hidden_states.record_stream(self.stream)

    def after_router_gate(self):
        gate_done = self.main.record_event()
        # Avoid input-quant vs topk/routing Vector contention.
        self.main.wait_event(self.input_ready)
        with torch.npu.stream(self.stream):
            self.stream.wait_event(gate_done)
            # Prequant tuple bypasses only the identical DynamicMxQuant call.
            self.gate_up, _ = self.mlp.gate_up_proj(self.input_quant)
            self.gate_up_ready = self.stream.record_event()

    def before_routed_gmm1(self):
        # Gate-up GEMM must finish before the routed Cube stage starts.
        self.main.wait_event(self.gate_up_ready)
        routing_done = self.main.record_event()
        with torch.npu.stream(self.stream):
            self.stream.wait_event(routing_done)
            # Shared Vector stages run alongside routed GMM1 (Cube), after
            # routed topk/init-routing Vector work has completed.
            activation = torch.ops.npu.npu_clipped_swiglu(
                self.gate_up,
                alpha=1,
                limit=self.mlp.swiglu_limit,
                bias=0,
                interleaved=False,
            )
            self.down_quant = self._quant(
                activation.reshape(-1, activation.shape[-1]),
                dst_type=torch.float8_e4m3fn,
            )
            self.activation_ready = self.stream.record_event()

    def after_routed_gmm1(self):
        gmm1_done = self.main.record_event()
        # Both Vector branches must not compete during routed activation.
        self.main.wait_event(self.activation_ready)
        with torch.npu.stream(self.stream):
            self.stream.wait_event(gmm1_done)
            # Shared down GEMM (Cube) runs alongside routed activation (Vector).
            self.output, _ = self.mlp.down_proj(self.down_quant)
            self.shared_done = self.stream.record_event()

    def before_routed_gmm2(self):
        # The last fence prevents shared down GEMM vs routed GMM2 Cube overlap.
        # It also joins the result to its eventual main-stream consumer.
        self.main.wait_event(self.shared_done)
        self.output.record_stream(self.main)
        self.completed = True

    def result(self):
        if not self.completed:
            raise RuntimeError("Fine-grained shared expert did not traverse Ascend GMM stages")
        return self.output
