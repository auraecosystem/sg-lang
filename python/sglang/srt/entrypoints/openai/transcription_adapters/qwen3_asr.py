from __future__ import annotations

from sglang.srt.entrypoints.openai.protocol import (
    TranscriptionRequest,
    TranscriptionUsage,
    TranscriptionVerboseResponse,
)
from sglang.srt.entrypoints.openai.transcription_adapters.base import (
    TranscriptionAdapter,
    register_transcription_adapter,
)
from sglang.srt.multimodal.processors.qwen3_asr import DEFAULT_ASR_PROMPT

_LONG_AUDIO_GATE_SEC = 60.0


@register_transcription_adapter("Qwen3ASR")
class Qwen3ASRAdapter(TranscriptionAdapter):
    ASR_TEXT_TAG = "<asr_text>"

    @property
    def supports_chunked_streaming(self) -> bool:
        return True

    @property
    def chunked_streaming_config(self) -> dict:
        # Qwen3-ASR paper (arXiv:2601.21337), Table 8 uses 4 unfixed chunks.
        # We use 2 here for lower latency; tune based on quality needs.
        # TODO: allow users to override these via API request parameters.
        return {
            "chunk_size_sec": 2.0,
            "unfixed_chunk_num": 2,
            "unfixed_token_num": 5,
        }

    @property
    def prompt_template(self) -> str:
        return DEFAULT_ASR_PROMPT

    @property
    def realtime_slicing_config(self) -> dict:
        # The endpoint defaults to a 60s item cap. Preserve its cumulative path;
        # slicing is only relevant when an operator explicitly raises that cap.
        return {
            "left_overlap_ms": 2000,
            "min_audio_sec": _LONG_AUDIO_GATE_SEC,
        }

    @property
    def realtime_encoder_cache_config(self) -> dict:
        # The encoder chunks mel features in 2 * n_window-frame blocks, so a
        # reusable attention window must contain an integral number of them.
        return {
            "strategy": "whisper_fixed_window",
            "encoder_config_path": ("thinker_config", "audio_config"),
            "window_frames_attr": "n_window_infer",
            "alignment_frames_attr": "n_window",
            "alignment_frames_multiplier": 2,
            # Retain 64 seconds of encoder-aligned acoustic context. Older
            # windows are represented by the decoder prefix after handoff.
            "max_audio_context_windows": 8,
            # A longer lexical anchor keeps long recordings from matching an
            # earlier, similar passage and restarting generation from there.
            "decoder_prefix_max_tokens": 512,
            # Suffix words must already agree across consecutive decodes. Keep
            # one more word out of the prefix to avoid committing a premature
            # sentence end without repeatedly decoding the 5-word ASR tail.
            "decoder_prefix_holdback_words": 1,
        }

    def build_sampling_params(self, request: TranscriptionRequest) -> dict:
        temperature = request.temperature
        if temperature == 0.0:
            temperature = 0.01  # Qwen3-ASR recommended near-greedy temperature
        return {
            "temperature": temperature,
            "max_new_tokens": 256,  # Qwen3-ASR default
        }

    def postprocess_text(self, text: str) -> str:
        # Qwen3-ASR outputs "language <lang><asr_text>transcription" format;
        # strip the prefix to return clean transcription text.
        if self.ASR_TEXT_TAG in text:
            return text.split(self.ASR_TEXT_TAG, 1)[-1]
        return text

    def build_verbose_response(
        self,
        request: TranscriptionRequest,
        text: str,
        ret: dict,
        tokenizer,
        usage: TranscriptionUsage,
    ) -> TranscriptionVerboseResponse:
        # TODO: Qwen3-ASR needs ForcedAligner to produce timestamps
        return TranscriptionVerboseResponse(
            language=request.language or "auto",
            duration=round(request.audio_duration_s, 2),
            text=text,
            segments=[],
            usage=usage,
        )
