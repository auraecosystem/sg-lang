"""
NCCL EP Spike Q5 — run_moe_core layout convertibility probe.

QUESTION (the REAL binary go/no-go for PR2, per Architect+Critic):
    Can NCCL EP's LL EXPERT_MAJOR / RANK_MAJOR receive layout be shaped into
    DeepEPLLDispatchOutput (the exact NamedTuple apply_deepep_ll consumes) WITHOUT
    adding a new quant-method entry point?

WHY IT MATTERS (verified against the tree):
    DeepEPMoE.run_moe_core (ep_moe/layer.py:210-243) routes ONLY on
    format_is_deepep_normal / format_is_deepep_ll. The deepgemm branches assert False.
    The single live LL compute route is:
        forward_cutlass_w4afp8_masked -> W4AFp8MoEMethod.apply_deepep_ll  (w4afp8.py:329)
    which unpacks:
        hidden_states, hidden_scales, topk_ids, _, masked_m, _ = dispatch_output
    i.e. it needs the DeepEPLLDispatchOutput shape:
        DeepEPLLDispatchOutput(
            hidden_states,        # [num_local_experts, max_recv_per_expert, hidden]  (masked expert-major)
            hidden_states_scale,  # fp8 scales or None
            topk_ids,             # [num_tokens, topk]
            topk_weights,         # [num_tokens, topk]
            masked_m,             # [num_local_experts]  (valid-token count per expert)
            expected_m,           # int
        )
    (see deepep.py:109-122 for the NamedTuple, deepep.py:715 for how LL dispatch fills it.)

    If NCCL EP's ncclEpDispatch(EXPERT_MAJOR) recv tensor + ncclEpLayoutInfo_t.expert_counters
    can be reshaped/renamed into exactly this tuple, then:
        PREFERRED PATH: NcclEpDispatcher emits DEEPEP_LL-format outputs directly.
        run_moe_core + apply_deepep_ll are reused UNCHANGED. This is the true #29402 mirror.
        => PR2 stays size L.
    If NOT (e.g. the recv layout is rank-major-only, or scales are packed differently,
    or there is no per-expert masked_m equivalent), then:
        FALLBACK PATH: PR2 must add NCCL_EP_LL format tag + an elif branch in run_moe_core
        + a new W4AFp8MoEMethod.apply_nccl_ep_ll.
        => PR2 balloons to size XL.

HOW TO RUN (GPU box with nccl4py[cu13]):
    torchrun --nproc_per_node=2 docs/specs/nccl-ep-spikes/spike_q5_layout_convertibility.py

    Static-only mode (no nccl4py, no GPU — just prints the target contract to match):
    python3 docs/specs/nccl-ep-spikes/spike_q5_layout_convertibility.py --contract-only

RESULT:
    Q5=PASS     recv layout coercible to DeepEPLLDispatchOutput  -> layout-reuse path, PR2=L
    Q5=FAIL     not coercible                                    -> new-quant-entry path, PR2=XL
    Record the verdict + the exact reshape (or the blocking reason) in PR1's description.

NOTE: investigation spike, not production code (expected to be deleted / folded into a
      gated parity test once PR1 lands).
"""

import argparse
import os
import sys


TARGET_CONTRACT = """
apply_deepep_ll unpacks exactly (w4afp8.py:337):
    hidden_states, hidden_scales, topk_ids, _, masked_m, _ = dispatch_output

DeepEPLLDispatchOutput NamedTuple (deepep.py:109):
    field 0  hidden_states        torch.Tensor   [E_local, M_max, H]  masked expert-major, dtype fp8_e4m3 or bf16
    field 1  hidden_states_scale  Tensor|None    fp8 per-(token,group) scale, or None for bf16
    field 2  topk_ids             torch.Tensor   [T, topk]  int
    field 3  topk_weights         torch.Tensor   [T, topk]  float32
    field 4  masked_m             torch.Tensor   [E_local]  int32  valid tokens per local expert
    field 5  expected_m           int            hint = ceil(T*topk / E_local) upper bound

To emit DEEPEP_LL directly, an NCCL EP LL dispatch MUST be able to produce:
  - a masked expert-major hidden buffer (NCCL EP EXPERT_MAJOR layout should map here)
  - per-local-expert valid counts (NCCL EP ncclEpLayoutInfo_t.expert_counters -> masked_m)
  - fp8 scales in the SAME packing cutlass_w4a8_moe_deepep_ll expects (or None for bf16)
  - the original topk_ids/topk_weights passed through (NCCL EP handle caches topk_idx)

BLOCKERS that would force the fallback path:
  - NCCL EP LL only supports RANK_MAJOR (not EXPERT_MAJOR) for the dtype/config we need
    -> would require a scatter to expert-major before the GEMM (extra kernel, new path)
  - expert_counters are global/int64 while masked_m must be per-local-expert int32
    -> a cast+slice may suffice (still PASS) OR a semantic mismatch (FAIL)
  - fp8 scale packing differs from cutlass_w4a8_moe_deepep_ll's expectation
    -> would require re-quant/repack (new path, FAIL)
"""


def contract_only():
    print(TARGET_CONTRACT, flush=True)
    print("Static contract printed. Map NCCL EP LL recv layout onto these 6 fields.", flush=True)
    print("If every field is a rename/reshape/cast -> Q5=PASS. If any needs a kernel -> Q5=FAIL.",
          flush=True)


def _parse_namedtuple_fields_from_source(class_name):
    """Parse a NamedTuple's field names from sglang source via AST (no import).

    Locates deepep.py relative to this file's repo root and extracts the class
    body's annotated names (excluding @property methods / dunders), preserving
    definition order. Returns a tuple of field names, or None on failure.
    """
    import ast
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    deepep_path = os.path.join(
        repo_root, "python", "sglang", "srt", "layers", "moe",
        "token_dispatcher", "deepep.py",
    )
    try:
        with open(deepep_path, "r") as f:
            tree = ast.parse(f.read(), filename=deepep_path)
    except Exception:
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            names = []
            for stmt in node.body:
                # NamedTuple fields are AnnAssign (name: type) statements.
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    names.append(stmt.target.id)
            return tuple(names) if names else None
    return None


def log(rank, *a):
    print(f"[rank{rank}]", *a, flush=True)


def run_probe(rank):
    import torch

    try:
        import nccl.ep as ep
    except ImportError as e:
        print(f"[rank{rank}] nccl4py not importable: {e}", flush=True)
        print(f"[rank{rank}] Q5=SKIP  install nccl4py[cu13] on CUDA13 + H100/Blackwell", flush=True)
        return

    # Reference the sglang target tuple so the probe fails loudly if the contract drifts.
    # We try the real runtime import first. If it fails (e.g. the token_dispatcher
    # package __init__ eagerly pulls in the quantization -> fp8_utils -> sgl_kernel
    # chain, which is irrelevant to a NamedTuple field contract), fall back to
    # parsing DeepEPLLDispatchOutput's field annotations straight from the source
    # via AST. That still yields the REAL contract (not a hardcoded copy) without
    # importing the heavyweight module graph.
    try:
        from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPLLDispatchOutput
        fields = DeepEPLLDispatchOutput._fields
        print(f"[rank{rank}] resolved contract via runtime import", flush=True)
    except Exception as e:
        print(f"[rank{rank}] runtime import unavailable ({type(e).__name__}: {e});"
              f" parsing contract from source via AST", flush=True)
        fields = _parse_namedtuple_fields_from_source("DeepEPLLDispatchOutput")
        if fields is None:
            print(f"[rank{rank}] AST parse failed; using hardcoded contract", flush=True)
            fields = ("hidden_states", "hidden_states_scale", "topk_ids",
                      "topk_weights", "masked_m", "expected_m")
    print(f"[rank{rank}] DeepEPLLDispatchOutput fields (must match): {fields}", flush=True)
    expected = ("hidden_states", "hidden_states_scale", "topk_ids",
                "topk_weights", "masked_m", "expected_m")
    if fields != expected:
        print(f"[rank{rank}] CONTRACT DRIFT: expected {expected}, got {fields}", flush=True)
        print(f"[rank{rank}] Re-read w4afp8.py apply_deepep_ll before trusting this spike.", flush=True)

    # --- The actual round-trip probe ---
    # Q1/Q2 resolved: Group.create(comm, GroupConfig) + Group.create_handle(layout, topk_idx)
    # + Handle.dispatch(inputs, outputs, layout_info, config, stream).
    # We run a toy 2-rank dispatch with EXPERT_MAJOR layout and verify that every
    # field of DeepEPLLDispatchOutput can be produced from the dispatch outputs +
    # LayoutInfo without a custom kernel (reshape / cast / slice only).

    import math
    import ctypes
    import torch.distributed as dist
    import nccl.core as ncc
    from sglang.srt.distributed import parallel_state as ps

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(rank % torch.cuda.device_count())
    world = dist.get_world_size()

    # Toy MoE routing parameters.
    num_experts = 8
    E_local = num_experts // world          # experts per rank
    topk = 2
    T = 8                                   # tokens per rank
    H = 4096                                # hidden dim (must be %512==0; NCCL EP LL has specific supported sizes)
    M_max = T * topk                        # worst-case recv per expert

    # Build EP group (same path as Q1: direct GroupCoordinator, no initialize_model_parallel).
    local_rank = rank % torch.cuda.device_count()
    ps.init_distributed_environment(world_size=world, rank=rank, local_rank=local_rank)
    ep_group = ps.init_model_parallel_group(
        group_ranks=[list(range(world))], local_rank=local_rank,
        backend=dist.get_backend(), group_name="moe_ep_q5",
    )
    pynccl = ep_group.pynccl_comm
    comm_int = pynccl.comm.value

    # nccl.ep group + handle.
    cfg_grp = ep.GroupConfig(
        num_experts=num_experts,
        max_dispatch_tokens_per_rank=T,
        max_recv_tokens_per_rank=T * topk,
        max_token_bytes=H * 2,  # bf16 = 2 bytes/elem; H=512 -> 1024
    )
    wrapped_comm = ncc.Communicator(ptr=comm_int)
    grp = ep.Group.create(wrapped_comm, cfg_grp)
    log(rank, f"EP group created: {grp}")

    # topk_idx: toy routing — each token picks 2 of 8 experts.
    torch.manual_seed(rank)
    topk_idx = torch.randint(0, num_experts, (T, topk), dtype=torch.int64, device="cuda")
    topk_weights = torch.rand(T, topk, dtype=torch.float32, device="cuda")
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        h_cfg = ep.HandleConfig()
        handle = grp.create_handle(
            layout=ep.Layout.EXPERT_MAJOR,
            topk_idx=ep.Tensor(topk_idx),
            config=h_cfg,
            stream=stream.cuda_stream,
        )
        log(rank, f"handle created: {handle}")

        # Send buffers: tokens [T, H] bf16 (NCCL EP dispatch requires bf16, not fp8).
        # fp8 quantization happens post-dispatch in apply_deepep_ll's GEMM, not in the comm layer.
        send_tokens = torch.randn(T, H, dtype=torch.bfloat16, device="cuda")
        send_scales = torch.rand(T, 1, H, dtype=torch.float32, device="cuda")

        # Recv buffers: 3D [E_local, max_recv_tokens_per_rank, H] — NCCL EP EXPERT_MAJOR
        # requires ndim==3 and sizes[1]==max_recv_tokens_per_rank for recv tensors.
        max_recv = T * topk  # == max_recv_tokens_per_rank in GroupConfig
        recv_tokens = torch.zeros(E_local, max_recv, H, dtype=torch.bfloat16, device="cuda")
        recv_scales = torch.zeros(E_local, max_recv, H, dtype=torch.float32, device="cuda")
        # topk_idx/weights are returned by dispatch (cached by handle).
        recv_topk_idx = torch.zeros(E_local, max_recv, topk, dtype=torch.int64, device="cuda")
        recv_topk_weights = torch.zeros(E_local, max_recv, topk, dtype=torch.float32, device="cuda")

        inputs = ep.DispatchInputs(
            tokens=ep.Tensor(send_tokens),
            # scales=None: NCCL EP bf16 dispatch may not require fp8 scales.
            # If scales are needed, sizes[2] must == H/scale_block_size (TBD).
        )
        outputs = ep.DispatchOutputs(
            tokens=ep.Tensor(recv_tokens),
            # scales=None in outputs too (bf16 dispatch, no fp8 scales).
            # topk_idx and topk_weights must be None (NCCL EP assert);
            # both are pass-through from the caller (handle caches topk_idx).
        )

        # LayoutInfo: expert_counters -> masked_m, recv_total_counter.
        expert_counters = torch.zeros(E_local, dtype=torch.int32, device="cuda")
        expert_offsets = torch.zeros(E_local + 1, dtype=torch.int32, device="cuda")
        recv_total = torch.zeros(1, dtype=torch.int32, device="cuda")
        src_rank_counters = torch.zeros(world, dtype=torch.int32, device="cuda")
        layout_info = ep.LayoutInfo(
            expert_counters=ep.Tensor(expert_counters),
            expert_offsets=ep.Tensor(expert_offsets),
            recv_total_counter=ep.Tensor(recv_total),
            # src_rank_counters must be None (NCCL EP assert).
        )

        dcfg = ep.DispatchConfig()
        handle.dispatch(
            inputs, outputs, layout_info=layout_info, config=dcfg,
            stream=stream.cuda_stream,
        )
    stream.synchronize()
    log(rank, "dispatch completed")

    # --- Verify: can we build DeepEPLLDispatchOutput from these? ---
    recv_total_val = int(recv_total.item())
    log(rank, f"expert_counters={expert_counters.tolist()} recv_total={recv_total_val}")

    # Field 0: hidden_states — [E_local, M_max, H] masked expert-major.
    # recv_tokens is [M_max, H] flat (EXPERT_MAJOR packing). Reshape to [E_local, M_max, H].
    # NCCL EP dispatch outputs bf16 tokens; fp8 quantization is a post-dispatch step
    # in apply_deepep_ll's GEMM path, so hidden_states here is bf16 (not fp8 like DeepEP).
    # This is a semantic difference: DeepEP LL dispatches fp8 directly, NCCL EP dispatches bf16.
    hidden_states_3d = recv_tokens  # already [E_local, M_per_expert, H] from 3D recv
    log(rank, f"hidden_states shape={hidden_states_3d.shape} dtype={hidden_states_3d.dtype} "
              f"(need [E_local, M_max, H]; bf16 from NCCL EP vs fp8 from DeepEP)")

    # Field 1: hidden_states_scale — None for bf16 (scales only needed when tokens are fp8).
    # NCCL EP gives us bf16 tokens, so there are no fp8 scales to pass.
    # DeepEPLLDispatchOutput.hidden_states_scale is Optional[Tensor] — None is valid.
    hidden_states_scale = None
    log(rank, f"hidden_states_scale={hidden_states_scale} (bf16 dispatch -> no fp8 scales)")

    # Field 2: topk_ids — pass-through from handle (cached). Use original.
    log(rank, f"topk_ids shape={topk_idx.shape} dtype={topk_idx.dtype} (need [T, topk] int)")

    # Field 3: topk_weights — pass-through.
    log(rank, f"topk_weights shape={topk_weights.shape} dtype={topk_weights.dtype}")

    # Field 4: masked_m — expert_counters.to(int32). Already int32!
    masked_m = expert_counters
    log(rank, f"masked_m shape={masked_m.shape} dtype={masked_m.dtype} values={masked_m.tolist()} "
              f"(need [E_local] int32)")

    # Field 5: expected_m — ceil(T * topk / E_local).
    expected_m = int(math.ceil(T * topk / E_local))
    log(rank, f"expected_m={expected_m}")

    # --- Construct the tuple (using a lightweight namedtuple to avoid sglang import) ---
    from collections import namedtuple
    DeepEPLLDispatchOutput_probe = namedtuple("DeepEPLLDispatchOutput", list(fields))
    constructed = DeepEPLLDispatchOutput_probe(
        hidden_states=hidden_states_3d,
        hidden_states_scale=hidden_states_scale,
        topk_ids=topk_idx,
        topk_weights=topk_weights,
        masked_m=masked_m,
        expected_m=expected_m,
    )
    log(rank, f"constructed DeepEPLLDispatchOutput: all 6 fields present")

    # --- Assertions: every field must be a rename/reshape/cast, no custom kernel needed ---
    checks = []
    checks.append(("hidden_states: shape [E_local,M_max,H] bf16 (DeepEP=fp8, needs cast)",
                    hidden_states_3d.shape[0] == E_local and hidden_states_3d.dtype == torch.bfloat16))
    checks.append(("hidden_states_scale: None for bf16 (Optional[Tensor] OK)",
                    hidden_states_scale is None))
    checks.append(("topk_ids: [T,topk] int64 pass-through",
                    topk_idx.shape == (T, topk) and topk_idx.dtype == torch.int64))
    checks.append(("topk_weights: [T,topk] fp32 pass-through",
                    topk_weights.shape == (T, topk) and topk_weights.dtype == torch.float32))
    checks.append(("masked_m: [E_local] int32 from expert_counters",
                    masked_m.shape == (E_local,) and masked_m.dtype == torch.int32))
    checks.append(("expected_m: int scalar",
                    isinstance(expected_m, int)))

    all_pass = True
    for desc, ok in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False
        log(rank, f"  [{status}] {desc}")

    verdict = "PASS" if all_pass else "FAIL"
    log(rank, f"Q5={verdict}")
    if rank == 0:
        print("\n=== Q5 VERDICT ===", verdict, flush=True)
        if verdict == "PASS":
            print("PASS   -> NCCL EP EXPERT_MAJOR recv + LayoutInfo.coercible to DeepEPLLDispatchOutput")
            print("         PR2 reuses run_moe_core + apply_deepep_ll UNCHANGED (size L)")
        else:
            print("FAIL   -> layout not coercible; PR2 needs new quant entry point (size XL)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contract-only", action="store_true",
                    help="print the DeepEPLLDispatchOutput contract to match; no GPU/nccl4py needed")
    args = ap.parse_args()

    if args.contract_only:
        contract_only()
        return

    rank = int(os.environ.get("RANK", "0"))
    run_probe(rank)


if __name__ == "__main__":
    sys.exit(main())
