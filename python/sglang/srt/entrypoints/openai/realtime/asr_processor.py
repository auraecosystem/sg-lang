"""Application service for realtime ASR inference.

The processor is connection-scoped but keeps no stream progress itself. Each call
plans and executes one stateless backend request, then commits the result to the
explicit ``RealtimeASRState`` supplied by the realtime endpoint.
"""

from __future__ import annotations

import asyncio
import logging
import math
import secrets
from enum import Enum, auto
from typing import Any, Dict, Optional

import msgspec
import numpy as np

from sglang.srt.entrypoints.openai.realtime.audio_buffer import (
    PCM_SAMPLE_WIDTH,
    AudioBuffer,
    is_near_silent_pcm,
    pcm_to_float_samples,
)
from sglang.srt.entrypoints.openai.streaming_asr import (
    DecoderSuffixDecision,
    StreamingASRState,
    generate_asr_text,
    is_cjk_char,
    reconcile_sliced_hypothesis,
)
from sglang.srt.entrypoints.openai.transcription_adapters.base import (
    TranscriptionAdapter,
)
from sglang.srt.environ import envs
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.multimodal.audio_encoder_windowing import (
    AudioEncoderWindowConfig,
    AudioEncoderWindowRequest,
)
from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

# Leave headroom above conversational speech while preventing intermediate
# requests from spending the adapter's full final-commit decode budget.
_MIN_DECODER_SUFFIX_TOKENS = 24
_MAX_DECODER_SUFFIX_TOKENS_PER_SECOND = 16


def decoder_suffix_token_budget(
    new_audio_bytes: int, bytes_per_second: int, pending_suffix: str
) -> int:
    """Bound suffix decoding without truncating text pending confirmation."""
    new_audio_tokens = math.ceil(
        new_audio_bytes / bytes_per_second * _MAX_DECODER_SUFFIX_TOKENS_PER_SECOND
    )
    pending_words = len(pending_suffix.split())
    pending_cjk_chars = sum(is_cjk_char(char) for char in pending_suffix)
    return max(
        _MIN_DECODER_SUFFIX_TOKENS,
        new_audio_tokens + 2 * pending_words + pending_cjk_chars,
    )


class TranscriptDelta(msgspec.Struct, frozen=True):
    text: str
    defer_trailing_sentence_punctuation: bool = False


class RealtimeASRState(msgspec.Struct):
    """Mutable audio and transcript progress for the current input buffer."""

    audio: AudioBuffer
    transcript: StreamingASRState
    encoder_window_cache_namespace: bytes
    # No-whitespace CJK cannot safely use the word-based decoder-prefix path.
    encoder_cache_disabled: bool = False
    # True after cumulative transcript state has handed off to suffix decoding.
    encoder_cache_started: bool = False

    @property
    def has_audio(self) -> bool:
        return self.audio.received_bytes > 0

    @property
    def has_transcript(self) -> bool:
        return bool(self.transcript.full_transcript)

    @property
    def has_new_audio(self) -> bool:
        return self.audio.received_bytes > self.audio.inferred_offset_bytes

    @property
    def should_infer(self) -> bool:
        return (
            self.audio.received_bytes - self.audio.scheduled_offset_bytes
            >= self.audio.chunk_size_bytes
        )


class _InferenceMode(Enum):
    CUMULATIVE = auto()
    SLICED = auto()
    SLICED_ENCODER_CACHE = auto()


class _InferencePlan(msgspec.Struct, frozen=True):
    is_last: bool
    mode: _InferenceMode
    dedupe_against: Optional[str]
    overlap_seconds: float
    start_offset_bytes: int
    end_offset_bytes: int
    decoder_prefix: str = ""

    @property
    def uses_encoder_cache(self) -> bool:
        return self.mode is _InferenceMode.SLICED_ENCODER_CACHE


class _InferenceResult(msgspec.Struct, frozen=True):
    advance_audio_cursor: bool
    direct_delta: str = ""
    decoder_decision: Optional[DecoderSuffixDecision] = None

    @property
    def delta(self) -> str:
        if self.decoder_decision is not None:
            return self.decoder_decision.delta
        return self.direct_delta


class _EncoderCachePolicy(msgspec.Struct, frozen=True):
    window_config: AudioEncoderWindowConfig
    decoder_prefix_max_tokens: int
    decoder_prefix_holdback_words: int
    activation_min_audio_bytes: int
    context_window_count: int

    @property
    def window_bytes(self) -> int:
        return self.window_config.window_samples * PCM_SAMPLE_WIDTH


class RealtimeASRProcessor:
    """Plan and execute realtime ASR requests for explicit stream state."""

    def __init__(
        self,
        tokenizer_manager: TokenizerManager,
        adapter: TranscriptionAdapter,
        server_args: ServerArgs,
    ) -> None:
        self.tokenizer_manager = tokenizer_manager
        self.adapter = adapter
        self.model_sample_rate = adapter.model_sample_rate
        self.bytes_per_second = self.model_sample_rate * PCM_SAMPLE_WIDTH
        self.max_buffer_seconds = server_args.asr_max_buffer_seconds

        state = self._new_transcript_state()
        self.chunk_size_bytes = int(state.chunk_size_sec * self.bytes_per_second)
        if self.chunk_size_bytes <= 0:
            raise RuntimeError(
                "adapter.chunked_streaming_config produced non-positive "
                f"chunk_size_sec; got {state.chunk_size_sec!r}"
            )
        if state.unfixed_chunk_num < 0 or state.unfixed_token_num < 0:
            raise RuntimeError(
                "adapter.chunked_streaming_config produced negative holdback "
                f"values; got unfixed_chunk_num={state.unfixed_chunk_num!r}, "
                f"unfixed_token_num={state.unfixed_token_num!r}"
            )

        (
            self.overlap_bytes,
            self.slicing_min_chunk_index,
            self.slicing_enabled,
        ) = self._resolve_slicing(state)
        self._encoder_cache_policy = self._resolve_encoder_cache_config(
            server_args, state
        )

    def _new_transcript_state(self) -> StreamingASRState:
        return StreamingASRState(**self.adapter.chunked_streaming_config)

    def create_state(self) -> RealtimeASRState:
        return RealtimeASRState(
            audio=AudioBuffer(
                max_buffer_bytes=self.max_buffer_seconds * self.bytes_per_second,
                chunk_size_bytes=self.chunk_size_bytes,
                overlap_bytes=self.overlap_bytes,
            ),
            transcript=self._new_transcript_state(),
            encoder_window_cache_namespace=secrets.token_bytes(16),
        )

    def _resolve_encoder_cache_config(
        self, server_args: ServerArgs, state: StreamingASRState
    ) -> Optional[_EncoderCachePolicy]:
        declared = self.adapter.realtime_encoder_cache_config
        if not self.slicing_enabled or not isinstance(declared, dict) or not declared:
            return None
        try:
            activation_min_audio_bytes = (
                self.slicing_min_chunk_index * self.chunk_size_bytes
            )
            # The existing item cap is also the long-item opt-in. At its
            # default, no request can cross the shared slicing/cache gate.
            if (
                self.max_buffer_seconds * self.bytes_per_second
                <= activation_min_audio_bytes
            ):
                return None
            if (
                server_args.tp_size != 1
                or server_args.dp_size != 1
                or server_args.pp_size != 1
                or server_args.nnodes != 1
                or server_args.disaggregation_mode != "null"
                or envs.SGLANG_MM_SKIP_COMPUTE_HASH.get()
            ):
                logger.warning(
                    "[realtime] encoder-cache capability requires a single-GPU "
                    "server with deterministic MM hashes; using audio slicing"
                )
                return None
            mm_processor = self.tokenizer_manager.mm_processor
            if mm_processor is None or self.tokenizer_manager.tokenizer is None:
                return None
            holdback_words = int(
                declared.get("decoder_prefix_holdback_words", state.unfixed_token_num)
            )
            if holdback_words < 0:
                raise ValueError("decoder-prefix holdback must be non-negative")
            prefix_max_tokens = int(declared.get("decoder_prefix_max_tokens", 192))
            if prefix_max_tokens <= 0:
                raise ValueError("decoder-prefix token limit must be positive")
            context_window_count = int(declared.get("max_audio_context_windows", 0))
            if context_window_count < 0:
                raise ValueError(
                    "encoder-cache context window count must be non-negative"
                )
            window_config = mm_processor.resolve_audio_encoder_window_config(
                declared, self.model_sample_rate
            )
            window_bytes = window_config.window_samples * PCM_SAMPLE_WIDTH
            if window_bytes <= 0 or window_bytes % PCM_SAMPLE_WIDTH:
                raise ValueError("encoder-cache window is not PCM16 aligned")
            return _EncoderCachePolicy(
                window_config=window_config,
                decoder_prefix_max_tokens=prefix_max_tokens,
                decoder_prefix_holdback_words=holdback_words,
                activation_min_audio_bytes=activation_min_audio_bytes,
                context_window_count=context_window_count,
            )
        except (AttributeError, TypeError, ValueError):
            logger.warning(
                "[realtime] encoder-cache capability is invalid; using the default ASR path",
                exc_info=True,
            )
            return None

    def _resolve_slicing(self, state: StreamingASRState) -> tuple[int, int, bool]:
        config = self.adapter.realtime_slicing_config
        if not isinstance(config, dict):
            logger.warning(
                "[realtime] invalid realtime_slicing_config; audio slicing disabled"
            )
            return 0, 0, False
        requested = bool(config)
        try:
            overlap_ms = int(config.get("left_overlap_ms", 0))
            min_audio_sec = float(config.get("min_audio_sec", 0.0))
        except (TypeError, ValueError):
            logger.warning(
                "[realtime] invalid realtime_slicing_config; audio slicing disabled"
            )
            return 0, 0, False
        invalid = []
        if overlap_ms < 0:
            invalid.append(f"left_overlap_ms={overlap_ms!r}")
        if min_audio_sec < 0:
            invalid.append(f"min_audio_sec={min_audio_sec!r}")
        if requested and invalid:
            logger.warning(
                "[realtime] invalid realtime_slicing_config (%s); "
                "audio slicing disabled, falling back to cumulative inference",
                ", ".join(invalid),
            )
            requested = False

        overlap_ms = max(overlap_ms, 0)
        min_audio_sec = max(min_audio_sec, 0.0)
        overlap_bytes = int(overlap_ms / 1000 * self.bytes_per_second)
        overlap_bytes -= overlap_bytes % PCM_SAMPLE_WIDTH
        min_chunk_index = (
            math.ceil(min_audio_sec / state.chunk_size_sec) if requested else 0
        )
        enabled = requested and (
            overlap_bytes < state.unfixed_chunk_num * self.chunk_size_bytes
        )
        if requested and not enabled:
            logger.warning(
                "[realtime] left_overlap=%dms >= unfixed_chunks_duration=%dms; "
                "audio slicing disabled, falling back to cumulative inference",
                overlap_ms,
                state.unfixed_chunk_num * int(state.chunk_size_sec * 1000),
            )
        return overlap_bytes, min_chunk_index, enabled

    def uses_encoder_cache(self, state: RealtimeASRState) -> bool:
        return (
            self._encoder_cache_policy is not None and not state.encoder_cache_disabled
        )

    def duration_seconds(self, state: RealtimeASRState) -> float:
        return state.audio.received_bytes / self.bytes_per_second

    def finalize(self, state: RealtimeASRState) -> str:
        if state.encoder_cache_started:
            return state.transcript.finalize_decoder_suffix()
        return state.transcript.finalize()

    def _encoder_cache_active(self, state: RealtimeASRState) -> bool:
        if not self.uses_encoder_cache(state):
            return False
        if (
            not state.encoder_cache_started
            and not state.transcript.can_start_decoder_prefix()
        ):
            state.encoder_cache_disabled = True
            return False
        policy = self._encoder_cache_policy
        assert policy is not None
        return (
            state.encoder_cache_started
            or state.audio.received_bytes > policy.activation_min_audio_bytes
        )

    async def process(
        self,
        state: RealtimeASRState,
        *,
        is_last: bool,
        sampling_params: Dict[str, Any],
    ) -> list[TranscriptDelta]:
        plan, flushed_delta = self._prepare(state, is_last)
        result = await self._execute(state, plan, sampling_params)

        # Decoder-prefix reconciliation is word based. Fall back before its
        # first emission when a no-whitespace transcript cannot use that rule.
        if (
            self.uses_encoder_cache(state)
            and not state.encoder_cache_started
            and result.decoder_decision is not None
            and state.transcript.decision_needs_cumulative_fallback(
                result.decoder_decision
            )
        ):
            state.encoder_cache_disabled = True
            state.encoder_cache_started = False
            plan, flushed_delta = self._prepare(state, is_last)
            result = await self._execute(state, plan, sampling_params)

        self._commit(state, plan, result)
        deltas = []
        if flushed_delta:
            deltas.append(
                TranscriptDelta(
                    text=flushed_delta,
                    defer_trailing_sentence_punctuation=True,
                )
            )
        if result.delta:
            deltas.append(
                TranscriptDelta(
                    text=result.delta,
                    defer_trailing_sentence_punctuation=(
                        plan.mode is _InferenceMode.SLICED and not plan.is_last
                    ),
                )
            )
        return deltas

    def _prepare(
        self,
        state: RealtimeASRState,
        is_last: bool,
    ) -> tuple[_InferencePlan, str]:
        transcript = state.transcript
        audio = state.audio
        committed_text = transcript.get_prefix_text()
        if self._encoder_cache_active(state) and (
            state.encoder_cache_started or not is_last
        ):
            mode = _InferenceMode.SLICED_ENCODER_CACHE
        elif (
            self.slicing_enabled
            and bool(committed_text)
            and transcript.chunk_index >= self.slicing_min_chunk_index
        ):
            mode = _InferenceMode.SLICED
        else:
            mode = _InferenceMode.CUMULATIVE

        flushed_delta = ""
        if mode is _InferenceMode.SLICED:
            if transcript.confirmed_text != transcript.full_transcript:
                flushed_delta = transcript.finalize(cumulative=True)
                committed_text = transcript.get_prefix_text()
            dedupe_against: Optional[str] = committed_text
            start_offset_bytes = max(
                0, audio.inferred_offset_bytes - audio.overlap_bytes
            )
            decoder_prefix = ""
        elif mode is _InferenceMode.SLICED_ENCODER_CACHE:
            policy = self._encoder_cache_policy
            assert policy is not None
            dedupe_against = None
            decoder_prefix, _ = transcript.get_bounded_decoder_prefix(
                self.tokenizer_manager.tokenizer,
                policy.decoder_prefix_max_tokens,
                include_unconfirmed=not state.encoder_cache_started,
            )
            start_offset_bytes = self._plan_encoder_window_range(state, decoder_prefix)
        else:
            dedupe_against = None
            start_offset_bytes = 0
            decoder_prefix = ""

        return (
            _InferencePlan(
                is_last=is_last,
                mode=mode,
                dedupe_against=dedupe_against,
                overlap_seconds=(
                    audio.overlap_bytes / self.bytes_per_second
                    if mode is _InferenceMode.SLICED
                    else 0.0
                ),
                start_offset_bytes=start_offset_bytes,
                end_offset_bytes=audio.received_bytes,
                decoder_prefix=decoder_prefix,
            ),
            flushed_delta,
        )

    def _plan_encoder_window_range(
        self, state: RealtimeASRState, decoder_prefix: str
    ) -> int:
        policy = self._encoder_cache_policy
        assert policy is not None
        audio = state.audio

        # Establish suffix state against the cumulative audio once. Later
        # requests can drop encoder-aligned history represented by the prefix.
        if not state.encoder_cache_started or policy.context_window_count == 0:
            return 0
        if not decoder_prefix:
            raise RuntimeError("windowed encoder-cache state lost its decoder prefix")

        window_bytes = policy.window_bytes
        complete_end = audio.received_bytes // window_bytes * window_bytes
        candidate_start = max(
            0,
            complete_end - policy.context_window_count * window_bytes,
        )
        # Deferred audio must remain inside the next rolling request even when
        # the nominal context horizon advances.
        unresolved_start = audio.inferred_offset_bytes // window_bytes * window_bytes
        return max(
            audio.base_offset_bytes,
            min(candidate_start, unresolved_start),
        )

    async def _execute(
        self,
        state: RealtimeASRState,
        plan: _InferencePlan,
        sampling_params: Dict[str, Any],
    ) -> _InferenceResult:
        audio = state.audio
        start_offset = max(audio.base_offset_bytes, plan.start_offset_bytes)
        pcm = audio.snapshot(start_offset, plan.end_offset_bytes)
        is_sliced = plan.mode is _InferenceMode.SLICED
        too_short = is_sliced and len(pcm) < audio.chunk_size_bytes
        near_silent = is_sliced and not too_short and is_near_silent_pcm(pcm)

        # Keep skipped audio resident so a later slice or commit can re-cover it.
        if (too_short or near_silent) and not plan.is_last:
            return _InferenceResult(advance_audio_cursor=False)

        if (too_short or near_silent) and plan.is_last:
            pcm = audio.snapshot(audio.base_offset_bytes, plan.end_offset_bytes)
            if not pcm or is_near_silent_pcm(pcm):
                return _InferenceResult(advance_audio_cursor=True)
            samples = await asyncio.to_thread(pcm_to_float_samples, pcm)
            return await self._infer_and_reconcile(
                state, plan, samples, sampling_params, overlap_seconds=0.0
            )

        samples = await asyncio.to_thread(pcm_to_float_samples, pcm)
        return await self._infer_and_reconcile(
            state,
            plan,
            samples,
            sampling_params,
            overlap_seconds=plan.overlap_seconds,
        )

    async def _infer_and_reconcile(
        self,
        state: RealtimeASRState,
        plan: _InferencePlan,
        samples: np.ndarray,
        sampling_params: Dict[str, Any],
        *,
        overlap_seconds: float,
    ) -> _InferenceResult:
        uses_encoder_cache = plan.uses_encoder_cache
        if plan.mode is _InferenceMode.SLICED:
            prompt = self.adapter.prompt_template
        elif uses_encoder_cache:
            prompt = self.adapter.prompt_template + plan.decoder_prefix
        else:
            prompt = self.adapter.prompt_template + state.transcript.get_prefix_text()

        request_sampling_params = sampling_params
        # Intermediate requests only need the new suffix. The final commit may
        # first replay the decoder prefix, so it needs the adapter's full budget
        # to reach audio that has not been emitted yet.
        if uses_encoder_cache and not plan.is_last:
            max_suffix_tokens = decoder_suffix_token_budget(
                plan.end_offset_bytes - state.audio.inferred_offset_bytes,
                self.bytes_per_second,
                state.transcript.pending_suffix,
            )
            request_sampling_params = dict(sampling_params)
            configured_max = request_sampling_params.get("max_new_tokens")
            request_sampling_params["max_new_tokens"] = (
                min(configured_max, max_suffix_tokens)
                if configured_max is not None
                else max_suffix_tokens
            )

        audio_window_request = None
        if uses_encoder_cache:
            policy = self._encoder_cache_policy
            assert policy is not None
            if plan.start_offset_bytes % policy.window_bytes:
                raise RuntimeError("encoder-window request is not window aligned")
            audio_window_request = AudioEncoderWindowRequest(
                config=policy.window_config,
                cache_namespace=state.encoder_window_cache_namespace,
                first_window_index=plan.start_offset_bytes // policy.window_bytes,
            )

        text = await self._generate_text(
            samples=samples,
            sampling_params=request_sampling_params,
            prompt=prompt,
            audio_window_request=audio_window_request,
        )

        if uses_encoder_cache:
            starting_encoder_cache = not state.encoder_cache_started
            if starting_encoder_cache:
                text = state.transcript.prepare_decoder_suffix_transition(text)
            if state.encoder_cache_started and not plan.is_last and not text:
                new_pcm = state.audio.snapshot(
                    state.audio.inferred_offset_bytes, plan.end_offset_bytes
                )
                if new_pcm and not is_near_silent_pcm(new_pcm):
                    return _InferenceResult(
                        advance_audio_cursor=False,
                    )
            policy = self._encoder_cache_policy
            assert policy is not None
            decision = state.transcript.preview_decoder_suffix(
                text,
                is_last=plan.is_last,
                holdback_words=policy.decoder_prefix_holdback_words,
            )
            transition_pending = (
                starting_encoder_cache
                and not state.transcript.decoder_suffix_transition_has_new_text(
                    decision
                )
            )
            return _InferenceResult(
                advance_audio_cursor=not transition_pending,
                decoder_decision=decision,
            )

        cumulative = plan.mode is _InferenceMode.CUMULATIVE
        if not cumulative:
            text, verified = reconcile_sliced_hypothesis(
                plan.dedupe_against or "",
                text,
                samples,
                self.model_sample_rate,
                overlap_seconds,
            )
            if not plan.is_last and not verified:
                return _InferenceResult(advance_audio_cursor=False)

        delta = state.transcript.apply_hypothesis(
            text,
            is_last=plan.is_last,
            cumulative=cumulative,
        )
        return _InferenceResult(
            advance_audio_cursor=True,
            direct_delta=delta,
        )

    async def _generate_text(
        self,
        *,
        samples: np.ndarray,
        sampling_params: Dict[str, Any],
        prompt: str,
        audio_window_request: Optional[AudioEncoderWindowRequest],
    ) -> str:
        text = await generate_asr_text(
            tokenizer_manager=self.tokenizer_manager,
            adapter=self.adapter,
            audio_data=samples,
            sampling_params=sampling_params,
            prompt=prompt,
            mm_processor_kwargs=(
                {"audio_encoder_window_request": audio_window_request}
                if audio_window_request is not None
                else None
            ),
        )
        if text is None:
            raise RuntimeError("realtime ASR request returned no response")
        return text

    def _commit(
        self,
        state: RealtimeASRState,
        plan: _InferencePlan,
        result: _InferenceResult,
    ) -> None:
        audio = state.audio
        audio.scheduled_offset_bytes = plan.end_offset_bytes
        if result.decoder_decision is not None:
            # The first handoff can establish suffix state while leaving audio
            # unresolved; the next request then re-covers it with that prefix.
            state.transcript.commit_decoder_suffix(
                result.decoder_decision,
                is_last=plan.is_last,
            )
            state.encoder_cache_started = True
        if not result.advance_audio_cursor:
            return
        audio.inferred_offset_bytes = plan.end_offset_bytes
        if plan.is_last:
            return
        if plan.mode is _InferenceMode.SLICED:
            keep_bytes = audio.overlap_bytes + audio.chunk_size_bytes
            audio.discard_before(max(0, audio.inferred_offset_bytes - keep_bytes))
        elif plan.mode is _InferenceMode.SLICED_ENCODER_CACHE:
            audio.discard_before(plan.start_offset_bytes)
