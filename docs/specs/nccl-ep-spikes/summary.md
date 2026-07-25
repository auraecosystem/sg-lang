# NCCL EP Spike 总结 — 实现指南

## 1. Spike 验证结论

### Q1 = PASS — 外部 ncclComm_t 绑定
- **nccl.ep `Group.create(comm, config)` 接受 sglang 现有的 `pynccl_comm.comm`**（ncclComm_t c_void_p）
- 需用 `nccl.core.Communicator(ptr=comm_int)` 包装后传入
- PR2 **直接复用** `get_moe_ep_group().pynccl_comm.comm`，无需新建 communicator 生命周期

### Q2 = 已解 — GroupConfig 签名
12 个字段，关键必填项：
- `num_experts`：必须 >0（C 层 assert）
- `max_dispatch_tokens_per_rank`：必须 >0
- `max_token_bytes`：>= H * sizeof(dtype)
- `max_recv_tokens_per_rank`：LL 模式下 0=auto（= nRanks * max_dispatch_tokens_per_rank）
- `algorithm`：默认 `LOW_LATENCY`

### Q5 = PASS — Layout 可转换性
**NCCL EP LL EXPERT_MAJOR dispatch 的输出可直接塑成 DeepEPLLDispatchOutput**，PR2 = size L（reuses run_moe_core + apply_deepep_ll）。

字段映射：

| DeepEPLLDispatchOutput 字段 | NCCL EP 来源 | 转换方式 |
|---|---|---|
| `hidden_states` | `DispatchOutputs.tokens` `[E_local, max_recv, H]` bf16 | 直接用（注意：DeepEP 是 fp8，NCCL EP 是 bf16，需额外量化步骤） |
| `hidden_states_scale` | None（bf16 dispatch 无 fp8 scales） | 直接 None（Optional[Tensor] 合法） |
| `topk_ids` | 调用方 pass-through `[T, topk]` int64 | 直接用原始 topk_idx |
| `topk_weights` | 调用方 pass-through `[T, topk]` fp32 | 直接用原始 topk_weights |
| `masked_m` | `LayoutInfo.expert_counters` `[E_local]` int32 | 直接用 |
| `expected_m` | `ceil(T * topk / E_local)` | 计算 |

## 2. NCCL EP API 完整参考（v2.30.7-1，LL 模式）

### 2.1 初始化链

```
sglang pynccl_comm.comm (ncclComm_t)
  → nccl.core.Communicator(ptr=comm_int)
  → ep.Group.create(wrapped_comm, GroupConfig) → Group
  → Group.create_handle(layout=EXPERT_MAJOR, topk_idx=Tensor, stream) → Handle
  → Handle.dispatch(inputs, outputs, layout_info, config, stream)
  → Handle.combine(inputs, outputs, config, stream)  [反向]
  → Handle.complete(config, stream)  [send_only 模式]
  → Handle.destroy() / Group.destroy()
```

### 2.2 GroupConfig（12 字段）

```python
cfg = ep.GroupConfig(
    algorithm=ep.Algorithm.LOW_LATENCY,   # 默认
    num_experts=8,                         # 必须 >0
    max_dispatch_tokens_per_rank=T,        # 必须 >0
    max_recv_tokens_per_rank=0,            # 0=auto (nRanks * max_dispatch)
    max_token_bytes=H * 2,                 # bf16: H*2; 必须 >= H*sizeof(dtype)
    rdma_buffer_size=0,                    # 0=auto
    num_qp_per_rank=0,                     # 0=auto
    num_channels=0,                        # 0=auto
    max_num_sms=0,                         # 0=auto
    alloc=ep.AllocConfig(),                # 默认 cudaMalloc/cudaFree
    enable_mask=False,                     # 故障容错 mask
    timeout_ns=0,                          # 0=默认 ~100s
)
```

### 2.3 Dispatch 调用（LL EXPERT_MAJOR）

```python
# 1. 创建 handle（绑定 topk_idx 路由）
handle = group.create_handle(
    layout=ep.Layout.EXPERT_MAJOR,         # 或 RANK_MAJOR
    topk_idx=ep.Tensor(topk_idx_tensor),   # [T, topk] int64（必须）
    stream=stream.cuda_stream,             # int (torch stream handle)
)

# 2. 准备 send/recv tensors
# Send: tokens [T, H] bf16（NCCL EP LL 只接受 bf16，不接 fp8）
send_tokens = torch.randn(T, H, dtype=torch.bfloat16, device="cuda")

# Recv: 3D [E_local, max_recv_tokens_per_rank, H] bf16
#   - ndim 必须 == 3
#   - sizes[1] 必须 == max_recv_tokens_per_rank (GroupConfig)
recv_tokens = torch.zeros(E_local, max_recv, H, dtype=torch.bfloat16, device="cuda")

# 3. dispatch
inputs = ep.DispatchInputs(
    tokens=ep.Tensor(send_tokens),
    # topk_weights 必须 None（LL 模式 assert）
    # scales 可选（bf16 无需）
)
outputs = ep.DispatchOutputs(
    tokens=ep.Tensor(recv_tokens),
    # topk_idx 必须 None（pass-through）
    # topk_weights 必须 None（pass-through）
    # scales 可选
)

# LayoutInfo: LL EXPERT_MAJOR 需要 expert_counters
expert_counters = torch.zeros(E_local, dtype=torch.int32, device="cuda")
expert_offsets = torch.zeros(E_local + 1, dtype=torch.int32, device="cuda")
recv_total = torch.zeros(1, dtype=torch.int32, device="cuda")
layout_info = ep.LayoutInfo(
    expert_counters=ep.Tensor(expert_counters),
    expert_offsets=ep.Tensor(expert_offsets),
    recv_total_counter=ep.Tensor(recv_total),
    # src_rank_counters 必须 None（LL EXPERT_MAJOR assert）
)

cfg = ep.DispatchConfig()  # 默认: send_only=0, round_scales=0, pass_direction=FWD
handle.dispatch(inputs, outputs, layout_info=layout_info, config=cfg, stream=stream.cuda_stream)
```

### 2.4 Combine 调用（LL EXPERT_MAJOR，反向 gather）

```python
# Combine inputs: expert outputs [E_local, max_recv, H] bf16
# Combine outputs: [T, H] bf16 (original token order)
combine_inputs = ep.CombineInputs(
    tokens=ep.Tensor(expert_outputs),   # [E_local, max_recv, H]
)
combine_outputs = ep.CombineOutputs(
    tokens=ep.Tensor(combined_tokens),  # [T, H]
    # topk_weights: LL expert-major 需要提供 [T, topk] fp32（用于 receive-side reduction）
)
ccfg = ep.CombineConfig()
handle.combine(combine_inputs, combine_outputs, config=ccfg, stream=stream.cuda_stream)
```

### 2.5 Staged Execution（LL 模式通信/计算 overlap）

```python
dcfg = ep.DispatchConfig(send_only=1)  # 只发起传输，不等待
handle.dispatch(inputs, outputs, layout_info=layout_info, config=dcfg, stream=stream.cuda_stream)
# ... 在此期间可做计算 ...
handle.complete(stream=stream.cuda_stream)  # 完成接收
```

## 3. C 层 Assert 约束汇总（从 spike 调试中学到）

| 约束 | 要求 | 来源 |
|------|------|------|
| `num_experts` | > 0 | nccl_ep.cc:1247 |
| `topk_idx->datatype` | ncclInt64 | nccl_ep.cc:2186 |
| `tokens->datatype` | ncclBfloat16（LL 模式） | nccl_ep.cc:2446 |
| `max_token_bytes` | >= H * sizeof(dtype) | nccl_ep.cc:2451 |
| `recv_tokens->ndim` | == 3 | nccl_ep.cc:2498 |
| `recv_tokens->sizes[1]` | == max_recv_tokens_per_rank | nccl_ep.cc:2500 |
| `inputs.topk_weights` | 必须 nullptr | nccl_ep.cc:2502 |
| `outputs.topk_weights` | 必须 nullptr | nccl_ep.cc:2503 |
| `outputs.topk_idx` | 必须 nullptr | nccl_ep.cc:2504 |
| `layout_info.src_rank_counters` | 必须 nullptr（EXPERT_MAJOR） | nccl_ep.cc:2505 |
| `hidden` | % 512 == 0 | nccl_ep.cc:2511 |
| `hidden` | 仅支持特定值（512 不行，4096 OK） | low_latency.cu:1102 |

## 4. sglang 集成实现方案

### 4.1 目标
- **打包**：nccl4py/nccl.ep 作为可选依赖，运行时 capability detection
- **LL path**：decode 工作负载的 LL dispatch/combine，与 DeepEP 路径正确性对等

### 4.2 打包与运行时检测

```
# python/pyproject.toml — 新增可选 extra
[project.optional-dependencies]
nccl_ep = ["nccl4py[cu13]"]

# 运行时检测
# python/sglang/srt/distributed/device_communicators/nccl_ep.py
import importlib.util
def is_nccl_ep_available() -> bool:
    return importlib.util.find_spec("nccl.ep") is not None

# NCCL 版本检测：需要 >= 2.29（ncclTeamRail 符号）
# torch 自带 NCCL 可能不够（如 torch 2.8 自带 2.27.7），需独立安装 nvidia-nccl-cu13
```

### 4.3 NcclEpCommunicator 类

```python
# python/sglang/srt/distributed/device_communicators/nccl_ep.py

class NcclEpCommunicator:
    """NCCL EP LL dispatcher — wraps nccl4py's Group + Handle for MoE EP."""

    def __init__(self, comm: int, group_config: dict):
        """
        Args:
            comm: ncclComm_t from sglang's PyNcclCommunicator.comm.value
            group_config: {num_experts, max_dispatch_tokens_per_rank, hidden, ...}
        """
        import nccl.ep as ep
        import nccl.core as ncc

        wrapped = ncc.Communicator(ptr=comm)
        cfg = ep.GroupConfig(
            algorithm=ep.Algorithm.LOW_LATENCY,
            num_experts=group_config["num_experts"],
            max_dispatch_tokens_per_rank=group_config["max_dispatch_tokens_per_rank"],
            max_recv_tokens_per_rank=0,  # auto
            max_token_bytes=group_config["hidden"] * 2,  # bf16
        )
        self.group = ep.Group.create(wrapped, cfg)
        self.handle = None
        self.layout = ep.Layout.EXPERT_MAJOR

    def dispatch(self, hidden_states, topk_idx, stream):
        """LL dispatch: send tokens to experts, return expert-major recv + counters."""
        import nccl.ep as ep

        # Create/update handle with current routing
        self.handle = self.group.create_handle(
            layout=self.layout,
            topk_idx=ep.Tensor(topk_idx),
            stream=stream,
        )

        E_local = ...
        max_recv = ...
        H = hidden_states.shape[-1]

        recv_tokens = torch.zeros(E_local, max_recv, H, dtype=torch.bfloat16, device="cuda")
        expert_counters = torch.zeros(E_local, dtype=torch.int32, device="cuda")
        expert_offsets = torch.zeros(E_local + 1, dtype=torch.int32, device="cuda")
        recv_total = torch.zeros(1, dtype=torch.int32, device="cuda")

        inputs = ep.DispatchInputs(tokens=ep.Tensor(hidden_states))
        outputs = ep.DispatchOutputs(tokens=ep.Tensor(recv_tokens))
        layout_info = ep.LayoutInfo(
            expert_counters=ep.Tensor(expert_counters),
            expert_offsets=ep.Tensor(expert_offsets),
            recv_total_counter=ep.Tensor(recv_total),
        )
        self.handle.dispatch(inputs, outputs, layout_info=layout_info, stream=stream)

        return recv_tokens, expert_counters  # → 构建 DeepEPLLDispatchOutput

    def combine(self, expert_outputs, topk_weights, stream):
        """LL combine: gather expert outputs back to original token order."""
        import nccl.ep as ep

        combined = torch.zeros(T, H, dtype=torch.bfloat16, device="cuda")
        inputs = ep.CombineInputs(tokens=ep.Tensor(expert_outputs))
        outputs = ep.CombineOutputs(
            tokens=ep.Tensor(combined),
            topk_weights=ep.Tensor(topk_weights),  # LL EM: needed for reduction
        )
        self.handle.combine(inputs, outputs, stream=stream)
        return combined
```

### 4.4 Token Dispatcher 集成

在 `token_dispatcher/` 下新增 `nccl_ep.py`，实现 `NcclEpTokenDispatcher`，接口对齐 `DeepEPTokenDispatcher`：

```python
class NcclEpTokenDispatcher:
    """NCCL EP LL token dispatcher — mirrors DeepEPLLDispatchOutput contract."""

    def dispatch(self, hidden_states, topk_idx, topk_weights):
        """Returns DeepEPLLDispatchOutput-compatible tuple."""
        recv_tokens, expert_counters = self.ep_comm.dispatch(hidden_states, topk_idx, self.stream)

        # Build DeepEPLLDispatchOutput (6 fields, all PASS from Q5 spike)
        return DeepEPLLDispatchOutput(
            hidden_states=recv_tokens,           # [E_local, max_recv, H] bf16
            hidden_states_scale=None,            # bf16 dispatch, no fp8 scales
            topk_ids=topk_idx,                   # pass-through [T, topk] int64
            topk_weights=topk_weights,           # pass-through [T, topk] fp32
            masked_m=expert_counters,            # [E_local] int32
            expected_m=expected_m,               # int
        )

    def combine(self, expert_outputs):
        """Gather expert outputs back to original token order."""
        return self.ep_comm.combine(expert_outputs, self.topk_weights, self.stream)
```

### 4.5 关键差异：NCCL EP vs DeepEP

| 维度 | DeepEP LL | NCCL EP LL | 影响 |
|------|-----------|------------|------|
| token dtype | fp8_e4m3 | **bf16 only** | NCCL EP dispatch 后需额外 fp8 量化（如果下游 GEMM 需要 fp8） |
| hidden 限制 | 无特殊 | **%512==0，仅特定值**（如 4096 OK, 512 不行） | 需在 init 时校验 |
| scales | dispatch 时传 fp8 scales | **dispatch 时不传 scales** | bf16 → fp8 量化在 dispatch 后做 |
| topk_idx dtype | int32 | **int64** | 需类型转换 |
| topk_weights | dispatch 传递 | **dispatch 不传，pass-through** | 调用方自行管理 |
| comm 来源 | 自建 | **复用 sglang pynccl_comm.comm** | Q1=PASS 确认可直接复用 |
| NDCL 版本 | 无要求 | **NCCL >= 2.29**（ncclTeamRail） | 需独立安装 nvidia-nccl-cu13 |

### 4.6 实现清单

1. **打包**（`python/pyproject.toml`）
   - 新增 `nccl_ep` optional extra: `nccl4py[cu13]`
   - 文档说明需 NCCL >= 2.29（可能需 `nvidia-nccl-cu13` 独立安装）

2. **运行时检测**（`nccl_ep.py` 或 `environ.py`）
   - `is_nccl_ep_available()`: 检测 `nccl.ep` 可导入
   - NCCL 版本检测：`nccl.core.get_lib_version()` >= (2, 29, 0)
   - hidden 校验：`H % 512 == 0` 且在 NCCL EP 支持列表内

3. **NcclEpCommunicator**（`device_communicators/nccl_ep.py`）
   - `__init__`: Group.create（复用 pynccl_comm.comm）
   - `dispatch`: Handle.create_handle + Handle.dispatch
   - `combine`: Handle.combine
   - `complete`: staged execution (send_only + complete)
   - `destroy`: Handle.destroy + Group.destroy

4. **NcclEpTokenDispatcher**（`token_dispatcher/nccl_ep.py`）
   - `dispatch()`: 返回 DeepEPLLDispatchOutput 兼容 tuple
   - `combine()`: 返回 [T, H] original order
   - 与 `run_moe_core` 集成：走 DEEPEP_LL format tag（Q5=PASS 确认可复用）

5. **配置开关**（`server_args.py`）
   - `--moe-ep-backend nccl_ep`（或 auto-detect: nccl_ep > deepep > none）
   - 环境变量 `SGLANG_NCCL_EP_BACKEND`

6. **正确性 parity 测试**
   - 小模型 MoE forward：NCCL EP vs DeepEP vs standard
   - 验证 dispatch → GEMM → combine 全链路输出一致
   - CUDA Graph 兼容性测试（staged execution 模式）

7. **LD_PRELOAD 处理**
   - 如果 torch 自带 NCCL < 2.29，需 `nvidia-nccl-cu13` 独立安装
   - 通过 `LD_PRELOAD` 或 RPATH 让 nccl4py 加载正确版本
   - 在启动脚本中自动设置（或文档说明）

## 5. Spike 脚本位置

- `docs/specs/nccl-ep-spikes/spike_q1_comm_binding.py` — Q1 comm binding（PASS）
- `docs/specs/nccl-ep-spikes/spike_q5_layout_convertibility.py` — Q5 layout round-trip（PASS）
- `docs/specs/nccl-ep-spikes/probe_env.py` — 环境探测
- `docs/specs/nccl-ep-spikes/run_all.sh` — 一键执行

## 6. 运行环境

- Pod: `chenxiansen-sglang-lj-2qd201986` (node0, H20 x8)
- torch 2.8.0a0 (原版 NGC 25.08)
- NCCL 2.30.7 (via `nvidia-nccl-cu13` + LD_PRELOAD)
- nccl4py 0.3.1, cuda-core 1.1.0, cuda-python 13.0.0
- sglang editable install (`--no-deps` + 手动补依赖)
- LD_PRELOAD: `/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2`
