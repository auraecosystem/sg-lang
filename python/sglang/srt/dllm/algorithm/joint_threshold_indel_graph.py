import os

import torch

try:
    from sglang.srt.hardware_backend.npu.norm.argmax_softmax_prob import (
        argmax_softmax_prob_fused,
        scrub_argmax_fused,
    )
except (ImportError, OSError):
    argmax_softmax_prob_fused = None
    scrub_argmax_fused = None


def init_graph_state(
    input_ids: torch.Tensor,
    *,
    mask_id: int,
    vocab_size: int,
    max_steps: int,
):
    batch_size, block_size = input_ids.shape
    history_capacity = 1 << (max_steps - 1).bit_length()
    return {
        "prompt_mask": input_ids != mask_id,
        "is_orig_mask": input_ids == mask_id,
        "sampled_mask": torch.zeros(
            (batch_size, block_size, vocab_size),
            dtype=torch.bool,
            device=input_ids.device,
        ),
        "input_history": torch.empty(
            (batch_size, history_capacity, block_size),
            dtype=input_ids.dtype,
            device=input_ids.device,
        ),
        "input_history_valid": torch.zeros(
            (batch_size, history_capacity),
            dtype=torch.bool,
            device=input_ids.device,
        ),
        "input_history_hash1": torch.zeros(
            (batch_size, history_capacity),
            dtype=torch.int32,
            device=input_ids.device,
        ),
        "input_history_hash2": torch.zeros(
            (batch_size, history_capacity),
            dtype=torch.int32,
            device=input_ids.device,
        ),
        "history_pos": torch.zeros(
            batch_size, dtype=torch.long, device=input_ids.device
        ),
        "post_edit_steps": torch.zeros(
            batch_size, dtype=torch.long, device=input_ids.device
        ),
        "active": torch.ones(batch_size, dtype=torch.bool, device=input_ids.device),
        "last_delete_count": torch.zeros(
            batch_size, dtype=torch.long, device=input_ids.device
        ),
        "last_split_count": torch.zeros(
            batch_size, dtype=torch.long, device=input_ids.device
        ),
        "last_original_mask_count": torch.zeros(
            batch_size, dtype=torch.long, device=input_ids.device
        ),
        "last_new_mask_count": torch.zeros(
            batch_size, dtype=torch.long, device=input_ids.device
        ),
        "last_high_conf_count": torch.zeros(
            batch_size, dtype=torch.long, device=input_ids.device
        ),
        "last_mask_transfer_count": torch.zeros(
            batch_size, dtype=torch.long, device=input_ids.device
        ),
        "last_edit_transfer_count": torch.zeros(
            batch_size, dtype=torch.long, device=input_ids.device
        ),
        "last_repeated": torch.zeros(
            batch_size, dtype=torch.bool, device=input_ids.device
        ),
        "last_force_finish": torch.zeros(
            batch_size, dtype=torch.bool, device=input_ids.device
        ),
    }


def graph_step(
    input_ids: torch.Tensor,
    full_logits: torch.Tensor,
    state: dict[str, torch.Tensor],
    *,
    mask_id: int,
    delete_token_id: int,
    split_token_id: int,
    threshold: float,
    edit_threshold: float,
    post_edit_threshold: float,
    max_post_edit_steps: int,
    min_mask_transfer: int = 1,
    min_indel_confidence: float = 0.0,
    trace_stats: bool = False,
    precomputed_x: torch.Tensor | None = None,
    precomputed_p: torch.Tensor | None = None,
    precomputed_top_ids: torch.Tensor | None = None,
    precomputed_interleaved: bool = False,
    logical_block_size: int | None = None,
    valid_block_size: int | None = None,
    return_input_ids: bool = False,
):
    if (
        os.environ.get("SGLANG_NPU_JTI_FUSED", "0") == "1"
        and not trace_stats
        and valid_block_size is None
    ):
        from sglang.srt.hardware_backend.npu.norm.jti_fused import (
            jti_graph_step_fused,
        )

        return jti_graph_step_fused(
            input_ids,
            full_logits,
            state,
            mask_id=mask_id,
            delete_token_id=delete_token_id,
            split_token_id=split_token_id,
            threshold=threshold,
            edit_threshold=edit_threshold,
            post_edit_threshold=post_edit_threshold,
            max_post_edit_steps=max_post_edit_steps,
            min_mask_transfer=min_mask_transfer,
            min_indel_confidence=min_indel_confidence,
        )

    if logical_block_size is not None:
        input_ids = input_ids[:, :logical_block_size]
        full_logits = full_logits[:, :logical_block_size]
        state = dict(state)
        state["prompt_mask"] = state["prompt_mask"][:, :logical_block_size]
        state["is_orig_mask"] = state["is_orig_mask"][:, :logical_block_size]
        state["sampled_mask"] = state["sampled_mask"][:, :logical_block_size]
        state["input_history"] = state["input_history"][:, :, :logical_block_size]

    batch_size, block_size = input_ids.shape
    vocab_size = full_logits.shape[-1]
    device = input_ids.device

    scrub_x = None
    if precomputed_x is not None:
        if precomputed_interleaved:
            x = precomputed_x[:, : block_size * 2 : 2]
            p = precomputed_p[:, : block_size * 2 : 2]
            top_ids = precomputed_top_ids[:, : block_size * 2 : 2]
        else:
            x = precomputed_x[:, :block_size]
            p = precomputed_p[:, :block_size]
            top_ids = precomputed_top_ids[:, :block_size]
    elif (
        argmax_softmax_prob_fused is not None
        and scrub_argmax_fused is not None
        and full_logits.device.type == "npu"
        and os.environ.get("SGLANG_NPU_JTI_FUSED_SCRUB", "0") == "1"
    ):
        flat_logits = full_logits.view(-1, vocab_size)
        x_flat, p_flat = argmax_softmax_prob_fused(flat_logits)
        scrub_flat = scrub_argmax_fused(
            flat_logits,
            delete_token_id,
            split_token_id,
        )
        x = x_flat.view(batch_size, block_size)
        p = p_flat.view(batch_size, block_size)
        scrub_x = scrub_flat.view(batch_size, block_size)
    else:
        # Fixed top-3 gives both the normal argmax and the best candidate
        # after DELETE/SPLIT are forbidden at force-finish time.
        _, top_ids = torch.topk(full_logits, k=3, dim=-1)
        # Keep the reference algorithm's exact confidence expression.
        if (
            argmax_softmax_prob_fused is not None
            and full_logits.device.type == "npu"
            and os.environ.get("SGLANG_NPU_JTI_DISABLE_FUSED_ARGMAX", "0") != "1"
        ):
            x_flat, p_flat = argmax_softmax_prob_fused(full_logits.view(-1, vocab_size))
            x = x_flat.view(batch_size, block_size)
            p = p_flat.view(batch_size, block_size)
        else:
            x = torch.argmax(full_logits, dim=-1)
            p = torch.gather(
                torch.softmax(full_logits, dim=-1),
                dim=-1,
                index=x.unsqueeze(-1),
            ).squeeze(-1)

    if scrub_x is None:
        valid_scrub = (top_ids != delete_token_id) & (
            top_ids != split_token_id
        )
        scrub_rank = valid_scrub.to(torch.int32).argmax(
            dim=-1, keepdim=True
        )
        scrub_x = top_ids.gather(-1, scrub_rank).squeeze(-1)

    valid_token = torch.arange(block_size, device=device).view(1, block_size) < (
        valid_block_size if valid_block_size is not None else block_size
    )
    mask_index = (input_ids == mask_id) & valid_token
    if min_indel_confidence > 0:
        low_conf_indel = (
            mask_index
            & ((x == delete_token_id) | (x == split_token_id))
            & (p <= min_indel_confidence)
        )
        x = torch.where(low_conf_indel, scrub_x, x)
    is_orig_mask = state["is_orig_mask"]
    confidence = torch.where(mask_index, p, torch.full_like(p, float("-inf")))
    high_conf = (confidence > threshold) & mask_index

    original_mask_count = (is_orig_mask & mask_index).sum(dim=1)
    total_mask = mask_index.sum(dim=1)
    high_conf_count = high_conf.sum(dim=1)
    new_mask_count = total_mask - original_mask_count
    num_need = min_mask_transfer + new_mask_count
    select_count = torch.minimum(num_need, total_mask)

    # A full block_size top-k has static shape.  Convert ordering to ranks so
    # each request can select its tensor-valued select_count without dynamic k.
    sorted_index = torch.topk(confidence, k=block_size, dim=1).indices
    rank = torch.empty_like(sorted_index)
    rank.scatter_(
        1,
        sorted_index,
        torch.arange(block_size, device=device)
        .view(1, block_size)
        .expand(batch_size, block_size),
    )
    fallback_transfer = mask_index & (rank < select_count.unsqueeze(1))
    mask_transfer = torch.where(
        (original_mask_count > 0).unsqueeze(1),
        torch.where(
            (high_conf_count >= num_need).unsqueeze(1),
            high_conf,
            fallback_transfer,
        ),
        mask_index,
    )

    active = state["active"]
    no_original_mask = original_mask_count == 0
    state["post_edit_steps"].add_(
        (active & no_original_mask).to(state["post_edit_steps"].dtype)
    )
    force_finish = (
        active & no_original_mask & (state["post_edit_steps"] > max_post_edit_steps)
    )
    indel_prediction = (x == delete_token_id) | (x == split_token_id)
    x = torch.where(force_finish.unsqueeze(1) & indel_prediction, scrub_x, x)

    edit_mask = valid_token & ~mask_index & ~state["prompt_mask"]
    effective_edit_threshold = torch.where(
        no_original_mask.unsqueeze(1),
        torch.full_like(p, post_edit_threshold),
        torch.full_like(p, edit_threshold),
    )
    edit_transfer = (p > effective_edit_threshold) & (input_ids != x) & edit_mask
    transfer = mask_transfer | edit_transfer
    has_transfer = transfer.to(torch.int32).sum(dim=1) > 0
    do_update = active & has_transfer
    if trace_stats:
        state["last_original_mask_count"].copy_(original_mask_count)
        state["last_new_mask_count"].copy_(new_mask_count)
        state["last_high_conf_count"].copy_(high_conf_count)
        state["last_mask_transfer_count"].copy_(
            (mask_transfer & do_update.unsqueeze(1)).sum(dim=1)
        )
        state["last_edit_transfer_count"].copy_(
            (edit_transfer & do_update.unsqueeze(1)).sum(dim=1)
        )
        state["last_force_finish"].copy_(force_finish)

    pre_write_ids = input_ids.clone()
    skip_cycle_guard = os.environ.get("SGLANG_NPU_JTI_SKIP_CYCLE_GUARD", "0") == "1"
    if skip_cycle_guard:
        repeated = torch.zeros_like(do_update)
    else:
        repeated_rows = (
            (state["input_history"] == pre_write_ids.unsqueeze(1))
            .to(torch.int32)
            .sum(dim=2)
            == block_size
        ).logical_and(state["input_history_valid"])
        repeated = repeated_rows.to(torch.int32).sum(dim=1) > 0
    if trace_stats:
        state["last_repeated"].copy_(repeated & do_update)

    if not skip_cycle_guard:
        history_rows = (
            torch.arange(state["input_history"].shape[1], device=device).view(1, -1)
            == state["history_pos"].unsqueeze(1)
        ) & do_update.unsqueeze(1)
        state["input_history"].copy_(
            torch.where(
                history_rows.unsqueeze(2),
                pre_write_ids.unsqueeze(1),
                state["input_history"],
            )
        )
        state["input_history_valid"].logical_or_(history_rows)
        state["history_pos"].add_(do_update.to(state["history_pos"].dtype))

    if not skip_cycle_guard:
        changing = transfer & (x != input_ids)
        chosen_pos = torch.where(changing, p, torch.full_like(p, float("inf"))).argmin(
            dim=1
        )
        batch_index = torch.arange(batch_size, device=device)
        chosen_logits = full_logits[batch_index, chosen_pos]
        chosen_sampled = state["sampled_mask"][batch_index, chosen_pos]
        alternative = chosen_logits.masked_fill(chosen_sampled, float("-inf")).argmax(
            dim=1
        )
        choose_alternative = (
            do_update
            & repeated
            & (changing.to(torch.int32).sum(dim=1) > 0)
            & ~force_finish
        )
        chosen_mask = torch.arange(block_size, device=device).view(
            1, block_size
        ) == chosen_pos.unsqueeze(1)
        x = torch.where(
            choose_alternative.unsqueeze(1) & chosen_mask,
            alternative.unsqueeze(1),
            x,
        )

        selected_col = x.unsqueeze(-1)
        previous_bit = state["sampled_mask"].gather(2, selected_col)
        new_bit = previous_bit | (transfer & do_update.unsqueeze(1)).unsqueeze(-1)
        state["sampled_mask"].scatter_(2, selected_col, new_bit)

    written_ids = torch.where(transfer & do_update.unsqueeze(1), x, input_ids)

    is_delete = written_ids == delete_token_id
    is_split = written_ids == split_token_id
    if trace_stats:
        state["last_delete_count"].copy_(
            (is_delete & do_update.unsqueeze(1)).sum(dim=1)
        )
        state["last_split_count"].copy_((is_split & do_update.unsqueeze(1)).sum(dim=1))
    counts = torch.where(
        is_delete,
        torch.zeros_like(written_ids),
        torch.where(
            is_split,
            torch.full_like(written_ids, 2),
            torch.ones_like(written_ids),
        ),
    )
    dest_start = torch.cumsum(counts, dim=1) - counts
    # Build the compacted block with a deterministic source/destination
    # matching matrix.  The previous scatter implementation sent every
    # DELETE and inactive second emission to one dummy index.  Duplicate
    # scatter writes are intentionally unordered and npugraph_ex could let
    # that collision corrupt the final valid destination.  At block size 32
    # this static 32x32 formulation is small, compiler-friendly, and gives
    # each valid destination exactly one producer.
    interleave_compaction = (
        os.environ.get("SGLANG_NPU_JTI_PAD_COMPACTION_ROW", "0") == "1"
    )
    if interleave_compaction:
        destination_values = torch.repeat_interleave(
            torch.arange(block_size, device=device),
            repeats=2,
        )
    else:
        destination_values = torch.arange(block_size, device=device)
    compaction_size = destination_values.shape[0]
    destination = destination_values.view(1, 1, compaction_size)
    source_match = (destination >= dest_start.unsqueeze(2)) & (
        destination < (dest_start + counts).unsqueeze(2)
    )
    # Each valid destination has exactly one source.  Selecting that source
    # directly avoids the compiler's faulty tail reduction for 32-wide
    # `sum`/`any` compaction matrices.
    source_index = source_match.to(torch.int32).argmax(dim=1)
    source_written = written_ids.gather(1, source_index)
    source_pre_write = pre_write_ids.gather(1, source_index)
    source_is_split = is_split.gather(1, source_index)
    source_dest_start = dest_start.gather(1, source_index)
    source_count = counts.gather(1, source_index)
    source_tracking = is_orig_mask.gather(1, source_index)
    flat_destination = destination.squeeze(1)
    has_emission_full = (flat_destination >= source_dest_start) & (
        flat_destination < source_dest_start + source_count
    )
    is_second_emission = source_is_split & (flat_destination == source_dest_start + 1)
    gathered_ids = torch.where(
        is_second_emission,
        source_pre_write,
        torch.where(
            source_is_split,
            torch.full_like(source_written, mask_id),
            source_written,
        ),
    )
    edited_ids_full = torch.where(
        has_emission_full,
        gathered_ids,
        torch.full_like(gathered_ids, mask_id),
    )
    edited_tracking_full = has_emission_full & torch.where(
        source_is_split,
        is_second_emission & source_tracking,
        source_tracking,
    )
    if interleave_compaction:
        has_emission = has_emission_full[:, ::2]
        edited_ids = edited_ids_full[:, ::2]
        edited_tracking = edited_tracking_full[:, ::2]
    else:
        has_emission = has_emission_full
        edited_ids = edited_ids_full
        edited_tracking = edited_tracking_full
    next_input_ids = torch.where(do_update.unsqueeze(1), edited_ids, input_ids)
    if not return_input_ids:
        input_ids.copy_(next_input_ids)
    state["is_orig_mask"].copy_(
        torch.where(
            do_update.unsqueeze(1),
            edited_tracking,
            state["is_orig_mask"],
        )
    )

    finished = active & (~has_transfer | force_finish)
    state["active"].logical_and_(~finished)
    done = ~state["active"]
    if return_input_ids:
        return done, next_input_ids
    return done


class NPUJointThresholdGraphRunner:
    """Capture and replay one fixed-width JointThresholdInDel update.

    The model graph owns the logits buffer.  This runner captures directly
    against that stable buffer and owns a reusable 32-token input/state
    buffer.  A new generation resets the state tensors without recapturing.
    """

    def __init__(
        self,
        *,
        full_logits: torch.Tensor,
        batch_size: int,
        block_size: int,
        mask_id: int,
        delete_token_id: int,
        split_token_id: int,
        threshold: float,
        edit_threshold: float,
        post_edit_threshold: float,
        max_post_edit_steps: int,
        min_mask_transfer: int,
        min_indel_confidence: float,
        done_check_interval: int,
        max_steps: int,
    ):
        self.batch_size = batch_size
        self.block_size = block_size
        self.mask_id = mask_id
        self.delete_token_id = delete_token_id
        self.split_token_id = split_token_id
        self.threshold = threshold
        self.edit_threshold = edit_threshold
        self.post_edit_threshold = post_edit_threshold
        self.max_post_edit_steps = max_post_edit_steps
        self.min_mask_transfer = min_mask_transfer
        self.min_indel_confidence = min_indel_confidence
        self.done_check_interval = done_check_interval
        self.max_steps = max_steps
        self.trace_stats = (
            os.environ.get("SGLANG_JTI_TRACE_ITERATIONS", "0") == "1"
            or os.environ.get("SGLANG_JTI_TRACE_INDEL", "0") == "1"
        )
        self.source_full_logits = full_logits.view(
            batch_size, block_size, full_logits.shape[-1]
        )
        self.logits_data_ptr = self.source_full_logits.data_ptr()
        self.pad_logit_row = os.environ.get("SGLANG_NPU_JTI_PAD_LOGIT_ROW", "0") == "1"
        if self.pad_logit_row:
            self.full_logits = torch.zeros(
                (
                    batch_size,
                    block_size * 2,
                    full_logits.shape[-1],
                ),
                dtype=full_logits.dtype,
                device=full_logits.device,
            )
        else:
            self.full_logits = self.source_full_logits
        self.pad_state_row = os.environ.get("SGLANG_NPU_JTI_PAD_STATE_ROW", "0") == "1"
        self.full_padded_block = (
            os.environ.get("SGLANG_NPU_JTI_FULL_PADDED_BLOCK", "0") == "1"
        )
        physical_block_size = block_size * 2 if self.pad_state_row else block_size
        self.graph_input_ids = torch.empty(
            (batch_size, physical_block_size),
            dtype=torch.long,
            device=full_logits.device,
        )
        self.input_ids = self.graph_input_ids[:, :block_size]
        self.state = init_graph_state(
            self.graph_input_ids,
            mask_id=mask_id,
            vocab_size=full_logits.shape[-1],
            max_steps=max_steps,
        )
        self.use_torchair = os.environ.get("SGLANG_NPU_JTI_TORCHAIR", "0") == "1"
        self.capture_vocab = os.environ.get("SGLANG_NPU_JTI_CAPTURE_VOCAB", "0") == "1"
        self.return_compiled_ids = (
            os.environ.get("SGLANG_NPU_JTI_RETURN_COMPILED_IDS", "0") == "1"
        )
        self.graph = None
        self.stream = None
        self.vocab_graph = None
        self.vocab_stream = None
        self.debug_block_index = -1
        self.debug_iteration = 0
        self.replay_count = 0

        if self.use_torchair:
            compile_backend = os.environ.get("SGLANG_NPU_JTI_COMPILE_BACKEND", "npu")
            self.compile_backend = compile_backend
            self._compiled_step = torch.compile(
                graph_step,
                backend=compile_backend,
                fullgraph=True,
                dynamic=False,
            )
            # torch.compile is lazy.  Do not trigger its first execution
            # against the uninitialized input_ids buffer here: npugraph_ex
            # specializes its static replay buffers from that call.  The
            # owner resets real request state immediately after construction,
            # so compile on the first replay instead.
            self.done = torch.zeros(
                self.batch_size,
                dtype=torch.bool,
                device=full_logits.device,
            )
            if self.capture_vocab:
                self.vocab_graph = torch.npu.NPUGraph()
                self.vocab_stream = torch.npu.Stream()
                self.vocab_input_ready = torch.npu.Event()
                self.vocab_output_ready = torch.npu.Event()
                torch.npu.synchronize()
                with torch.npu.graph(
                    self.vocab_graph,
                    stream=self.vocab_stream,
                ):
                    _, vocab_top_ids = torch.topk(self.source_full_logits, k=3, dim=-1)
                    vocab_x = torch.argmax(self.source_full_logits, dim=-1)
                    vocab_p = torch.gather(
                        torch.softmax(self.source_full_logits, dim=-1),
                        dim=-1,
                        index=vocab_x.unsqueeze(-1),
                    ).squeeze(-1)
                    self.vocab_x = torch.repeat_interleave(vocab_x, repeats=2, dim=1)
                    self.vocab_p = torch.repeat_interleave(vocab_p, repeats=2, dim=1)
                    self.vocab_top_ids = torch.repeat_interleave(
                        vocab_top_ids, repeats=2, dim=1
                    )
                torch.npu.synchronize()
        else:
            self.graph = torch.npu.NPUGraph()
            self.stream = torch.npu.Stream()
            torch.npu.synchronize()
            with torch.npu.graph(
                self.graph,
                stream=self.stream,
                auto_dispatch_capture=(
                    os.environ.get("SGLANG_NPU_JTI_DIRECT_CAPTURE", "0") != "1"
                ),
            ):
                self.done = graph_step(
                    self.graph_input_ids,
                    self.full_logits,
                    self.state,
                    mask_id=self.mask_id,
                    delete_token_id=self.delete_token_id,
                    split_token_id=self.split_token_id,
                    threshold=self.threshold,
                    edit_threshold=self.edit_threshold,
                    post_edit_threshold=self.post_edit_threshold,
                    max_post_edit_steps=self.max_post_edit_steps,
                    min_mask_transfer=self.min_mask_transfer,
                    min_indel_confidence=self.min_indel_confidence,
                    trace_stats=self.trace_stats,
                    logical_block_size=(
                        self.block_size
                        if self.pad_state_row and not self.full_padded_block
                        else None
                    ),
                    valid_block_size=(
                        self.block_size if self.full_padded_block else None
                    ),
                )
            torch.npu.synchronize()

    def matches_logits(self, full_logits: torch.Tensor) -> bool:
        return (
            full_logits.data_ptr() == self.logits_data_ptr
            and full_logits.shape[-1] == self.full_logits.shape[-1]
        )

    def reset(
        self,
        input_ids: torch.Tensor,
        *,
        prompt_mask: torch.Tensor,
        is_orig_mask: torch.Tensor,
    ) -> None:
        self.graph_input_ids.fill_(self.mask_id)
        self.input_ids.copy_(input_ids.view(self.batch_size, self.block_size))
        self.state["prompt_mask"].fill_(self.full_padded_block)
        self.state["prompt_mask"][:, : self.block_size].copy_(prompt_mask)
        self.state["is_orig_mask"].zero_()
        self.state["is_orig_mask"][:, : self.block_size].copy_(is_orig_mask)
        self.state["sampled_mask"].zero_()
        self.state["input_history_valid"].zero_()
        self.state["input_history_hash1"].zero_()
        self.state["input_history_hash2"].zero_()
        self.state["history_pos"].zero_()
        self.state["post_edit_steps"].zero_()
        self.state["active"].fill_(True)
        self.state["last_delete_count"].zero_()
        self.state["last_split_count"].zero_()
        self.state["last_original_mask_count"].zero_()
        self.state["last_new_mask_count"].zero_()
        self.state["last_high_conf_count"].zero_()
        self.state["last_mask_transfer_count"].zero_()
        self.state["last_edit_transfer_count"].zero_()
        self.state["last_repeated"].zero_()
        self.state["last_force_finish"].zero_()
        self.debug_block_index += 1
        self.debug_iteration = 0
        self.replay_count = 0

    def replay(self) -> list[bool]:
        if self.use_torchair:
            if self.pad_logit_row:
                self.full_logits[:, : self.block_size].copy_(self.source_full_logits)
            if os.environ.get("SGLANG_NPU_JTI_COMPILE_PRE_SYNC", "0") == "1":
                # The model NPUGraph and npugraph_ex may use independent
                # streams.  Establish visibility of the freshly written
                # logits before the compiled reduction graph consumes them.
                torch.npu.synchronize()
            compile_kwargs = dict(
                mask_id=self.mask_id,
                delete_token_id=self.delete_token_id,
                split_token_id=self.split_token_id,
                threshold=self.threshold,
                edit_threshold=self.edit_threshold,
                post_edit_threshold=self.post_edit_threshold,
                max_post_edit_steps=self.max_post_edit_steps,
                min_mask_transfer=self.min_mask_transfer,
                min_indel_confidence=self.min_indel_confidence,
                trace_stats=self.trace_stats,
                logical_block_size=(
                    self.block_size
                    if self.pad_state_row and not self.full_padded_block
                    else None
                ),
                valid_block_size=(self.block_size if self.full_padded_block else None),
                return_input_ids=self.return_compiled_ids,
            )
            if self.capture_vocab:
                producer_stream = torch.npu.current_stream()
                producer_stream.record_event(self.vocab_input_ready)
                with torch.npu.stream(self.vocab_stream):
                    self.vocab_stream.wait_event(self.vocab_input_ready)
                    self.vocab_graph.replay()
                    self.vocab_stream.record_event(self.vocab_output_ready)
                producer_stream.wait_event(self.vocab_output_ready)
                if os.environ.get("SGLANG_NPU_JTI_CAPTURE_VOCAB_POST_SYNC", "0") == "1":
                    torch.npu.synchronize()
                compile_kwargs.update(
                    precomputed_x=self.vocab_x,
                    precomputed_p=self.vocab_p,
                    precomputed_top_ids=self.vocab_top_ids,
                    precomputed_interleaved=True,
                )
            elif os.environ.get("SGLANG_NPU_JTI_PRECOMPUTE_VOCAB", "0") == "1":
                _, top_ids = torch.topk(self.full_logits, k=3, dim=-1)
                x = torch.argmax(self.full_logits, dim=-1)
                p = torch.gather(
                    torch.softmax(self.full_logits, dim=-1),
                    dim=-1,
                    index=x.unsqueeze(-1),
                ).squeeze(-1)
                compile_kwargs.update(
                    precomputed_x=torch.cat((x, x), dim=1),
                    precomputed_p=torch.cat((p, p), dim=1),
                    precomputed_top_ids=torch.cat((top_ids, top_ids), dim=1),
                )
            if self.compile_backend == "npugraphs":
                torch.compiler.npugraph_mark_step_begin()
            compiled_result = self._compiled_step(
                self.graph_input_ids,
                self.full_logits,
                self.state,
                **compile_kwargs,
            )
            if self.return_compiled_ids:
                self.done, compiled_input_ids = compiled_result
                self.input_ids.copy_(compiled_input_ids)
            else:
                self.done = compiled_result
            if os.environ.get("SGLANG_NPU_JTI_COMPILE_POST_STREAM_SYNC", "0") == "1":
                # Compiled NPU graphs may replay through an internal stream.
                # Wait once after the algorithm graph so its in-place token
                # updates are visible to the following model iteration.
                # This is narrower than a device-wide pre-sync and avoids
                # splitting model and algorithm work with two host barriers.
                torch.npu.current_stream().synchronize()
        else:
            self.graph.replay()
        self.replay_count += 1
        if (
            self.trace_stats
            and os.environ.get("SGLANG_JTI_TRACE_ITERATIONS", "0") == "1"
        ):
            iteration_stats = torch.stack(
                (
                    self.state["last_original_mask_count"],
                    self.state["last_new_mask_count"],
                    self.state["last_high_conf_count"],
                    self.state["last_mask_transfer_count"],
                    self.state["last_edit_transfer_count"],
                    self.state["last_delete_count"],
                    self.state["last_split_count"],
                    self.state["post_edit_steps"],
                    self.state["last_repeated"].to(torch.long),
                    self.state["last_force_finish"].to(torch.long),
                    self.done.to(torch.long),
                ),
                dim=1,
            ).cpu()
            for request_index, values in enumerate(iteration_stats.tolist()):
                (
                    original_masks,
                    new_masks,
                    high_conf,
                    mask_transfers,
                    edit_transfers,
                    delete_count,
                    split_count,
                    post_edit_steps,
                    repeated,
                    force_finish,
                    done,
                ) = values
                print(
                    "JTI_ITERATION "
                    f"block={self.debug_block_index} "
                    f"iteration={self.debug_iteration} "
                    f"request={request_index} "
                    f"original_masks={original_masks} "
                    f"new_masks={new_masks} "
                    f"high_conf={high_conf} "
                    f"m2t={mask_transfers} "
                    f"t2t={edit_transfers} "
                    f"delete={delete_count} split={split_count} "
                    f"post_edit_steps={post_edit_steps} "
                    f"repeated={repeated} force_finish={force_finish} "
                    f"done={done}",
                    flush=True,
                )
        if self.trace_stats and os.environ.get("SGLANG_JTI_TRACE_INDEL", "0") == "1":
            edit_counts = torch.stack(
                (
                    self.state["last_delete_count"],
                    self.state["last_split_count"],
                ),
                dim=1,
            ).cpu()
            for request_index, (delete_count, split_count) in enumerate(
                edit_counts.tolist()
            ):
                if delete_count or split_count:
                    message = (
                        "JTI_INDEL_EVENT "
                        f"block={self.debug_block_index} "
                        f"iteration={self.debug_iteration} "
                        f"request={request_index} "
                        f"delete={delete_count} split={split_count}"
                    )
                    print(message, flush=True)
                    event_file = os.environ.get("SGLANG_JTI_INDEL_EVENT_FILE", "")
                    if event_file:
                        with open(event_file, "a", encoding="utf-8") as stream:
                            stream.write(message + "\n")
        self.debug_iteration += 1
        if self.replay_count % self.done_check_interval:
            return [False] * self.batch_size
        # The synchronous algorithm loop needs one completion decision per
        # check interval.  Finished rows are inactive in the captured graph,
        # so delaying the check preserves their state while allowing the host
        # to enqueue subsequent model/algorithm replays without a D2H sync.
        return self.done.cpu().tolist()
