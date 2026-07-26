"""Prepare fixed audio windows for multimodal encoder reuse.

Adapters declare model geometry; this module implements the shared
Whisper-feature-extractor strategy. Embedding storage and eviction remain owned
by SGLang's existing multimodal cache.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

import msgspec
import numpy as np
import torch

from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem


class AudioEncoderWindowConfig(msgspec.Struct, frozen=True):
    min_input_samples: int
    window_samples: int
    window_tokens: int


class AudioEncoderWindowRequest(msgspec.Struct, frozen=True):
    """Request-local geometry and stable identity for one rolling audio range."""

    config: AudioEncoderWindowConfig
    cache_namespace: bytes
    first_window_index: int


class _AudioEncoderWindowBatch(msgspec.Struct, frozen=True):
    entries: list[_CachedAudioEncoderWindow]
    complete_window_count: int


class _CachedAudioEncoderWindow(msgspec.Struct, frozen=True):
    feature: torch.Tensor
    attention_mask: torch.Tensor
    token_count: int
    feature_hash: int


class AudioEncoderWindowFeatureCache:
    """Bounded CPU cache for deterministic complete-window preprocessing."""

    def __init__(self, max_entries: int = 64):
        if max_entries <= 0:
            raise ValueError("audio feature-cache size must be positive")
        self.max_entries = max_entries
        self._entries: OrderedDict[bytes, _CachedAudioEncoderWindow] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: bytes) -> _CachedAudioEncoderWindow | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def set(
        self,
        key: bytes,
        entry: _CachedAudioEncoderWindow,
    ) -> None:
        if entry.feature.is_cuda or entry.attention_mask.is_cuda:
            return
        with self._lock:
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def _logical_window_cache_key(namespace: bytes, window_index: int) -> bytes:
    """Identify an immutable append-only window without rehashing its samples."""
    if not namespace:
        raise ValueError("audio window cache namespace is empty")
    if window_index < 0:
        raise ValueError("audio window cache index must be non-negative")
    return (
        b"sglang-audio-window-item-v1\0"
        + namespace
        + window_index.to_bytes(8, byteorder="big", signed=False)
    )


def resolve_audio_encoder_window_config(
    declared_config: dict,
    *,
    encoder_config: Any,
    processor: Any,
    model_sample_rate: int,
) -> AudioEncoderWindowConfig:
    """Resolve a model adapter's attribute names into validated geometry."""
    if declared_config.get("strategy") != "whisper_fixed_window":
        raise ValueError("unsupported realtime encoder-cache strategy")

    def read_positive_attr(config_key: str) -> int:
        attr_name = declared_config.get(config_key)
        if not isinstance(attr_name, str) or not attr_name:
            raise ValueError(f"encoder-cache {config_key} is not declared")
        try:
            value = int(getattr(encoder_config, attr_name))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"encoder-cache {config_key} is invalid") from exc
        if value <= 0:
            raise ValueError(f"encoder-cache {config_key} is invalid")
        return value

    window_frames = read_positive_attr("window_frames_attr")
    alignment_frames = read_positive_attr("alignment_frames_attr")
    alignment_multiplier = int(declared_config.get("alignment_frames_multiplier", 1))
    if alignment_multiplier <= 0:
        raise ValueError("encoder-cache alignment multiplier must be positive")
    alignment_frames *= alignment_multiplier
    if window_frames % alignment_frames:
        raise ValueError("encoder-cache window is not encoder-block aligned")

    feature_extractor = processor.feature_extractor
    try:
        sampling_rate = int(feature_extractor.sampling_rate)
        hop_length = int(feature_extractor.hop_length)
        min_input_samples = int(feature_extractor.n_fft)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("audio feature extractor geometry is invalid") from exc
    if sampling_rate <= 0 or hop_length <= 0 or min_input_samples <= 0:
        raise ValueError("audio feature extractor geometry is invalid")
    if sampling_rate != model_sample_rate:
        raise ValueError("encoder-cache and realtime model sample rates differ")

    window_tokens = int(processor._get_feat_extract_output_lengths([window_frames])[0])
    if window_tokens <= 0:
        raise ValueError("encoder-cache window produces no encoder tokens")

    return AudioEncoderWindowConfig(
        min_input_samples=min_input_samples,
        window_samples=window_frames * hop_length,
        window_tokens=window_tokens,
    )


def _preprocess_audio_encoder_windows(
    samples: Any,
    config: AudioEncoderWindowConfig,
    *,
    processor: Any,
    cache_namespace: bytes,
    first_window_index: int,
    feature_cache: AudioEncoderWindowFeatureCache | None = None,
) -> _AudioEncoderWindowBatch:
    """Extract one feature row per complete window plus a mutable tail."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError("encoder-cache audio must be mono")

    complete_count, tail_samples = divmod(samples.size, config.window_samples)
    sample_counts = [config.window_samples] * complete_count
    if tail_samples:
        sample_counts.append(tail_samples)
    if not sample_counts:
        raise ValueError("encoder-cache audio is empty")

    windows = []
    offset = 0
    for sample_count in sample_counts:
        window = samples[offset : offset + sample_count]
        if sample_count < config.min_input_samples:
            # Whisper-style feature extractors reject inputs shorter than n_fft.
            window = np.pad(window, (0, config.min_input_samples - sample_count))
        windows.append(window)
        offset += sample_count

    entries: list[_CachedAudioEncoderWindow | None] = [None] * len(windows)
    cache_keys = [
        _logical_window_cache_key(
            cache_namespace,
            first_window_index + index,
        )
        for index in range(complete_count)
    ]
    miss_indices = []
    if feature_cache is not None:
        for index in range(complete_count):
            entries[index] = feature_cache.get(cache_keys[index])
            if entries[index] is None:
                miss_indices.append(index)
    else:
        miss_indices.extend(range(complete_count))

    process_indices = list(miss_indices)
    if tail_samples:
        process_indices.append(complete_count)
        # A complete anchor preserves Whisper's padding geometry when every
        # stable window hit but the mutable tail still needs preprocessing.
        if complete_count and not miss_indices:
            process_indices.insert(0, 0)

    if process_indices:
        feature_extractor = processor.feature_extractor
        audio_inputs = feature_extractor(
            [windows[index] for index in process_indices],
            sampling_rate=feature_extractor.sampling_rate,
            return_attention_mask=True,
            return_tensors="pt",
            truncation=False,
            padding="longest",
        )
        processed_features = audio_inputs["input_features"]
        processed_masks = audio_inputs["attention_mask"]
        feature_lengths = processed_masks.sum(dim=-1)
        processed_token_counts = [
            int(count)
            for count in processor._get_feat_extract_output_lengths(feature_lengths)
        ]
        from sglang.srt.managers.mm_utils import hash_feature

        for row, index in enumerate(process_indices):
            if entries[index] is not None:
                continue
            feature = processed_features[row : row + 1].clone()
            attention_mask = processed_masks[row : row + 1].clone()
            entry = _CachedAudioEncoderWindow(
                feature=feature,
                attention_mask=attention_mask,
                token_count=processed_token_counts[row],
                feature_hash=hash_feature(feature),
            )
            entries[index] = entry
            if index < complete_count and feature_cache is not None:
                feature_cache.set(cache_keys[index], entry)

    if any(entry is None for entry in entries):
        raise RuntimeError("audio feature cache left an unresolved window")
    resolved_entries = [entry for entry in entries if entry is not None]
    token_counts = [entry.token_count for entry in resolved_entries]
    if token_counts[:complete_count] != [config.window_tokens] * complete_count:
        raise ValueError("encoder-cache window token geometry changed")
    if any(count <= 0 for count in token_counts):
        raise ValueError("encoder-cache audio window produced no encoder tokens")

    return _AudioEncoderWindowBatch(
        entries=resolved_entries,
        complete_window_count=complete_count,
    )


def _assemble_audio_encoder_windows(
    input_ids: torch.Tensor,
    placeholder_token_id: int,
    batch: _AudioEncoderWindowBatch,
) -> tuple[list[MultimodalDataItem], torch.Tensor]:
    """Expand one audio placeholder and create feature-backed window items."""
    input_ids = input_ids.flatten()
    token_counts = [entry.token_count for entry in batch.entries]

    placeholder_positions = (input_ids == placeholder_token_id).nonzero(as_tuple=True)[
        0
    ]
    if placeholder_positions.numel() != 1:
        raise ValueError("encoder-cache input requires one audio placeholder")
    placeholder_position = int(placeholder_positions[0])
    expanded_ids = torch.cat(
        [
            input_ids[:placeholder_position],
            torch.full(
                (sum(token_counts),),
                placeholder_token_id,
                dtype=input_ids.dtype,
                device=input_ids.device,
            ),
            input_ids[placeholder_position + 1 :],
        ]
    )

    mm_items = []
    offset_start = placeholder_position
    for index, entry in enumerate(batch.entries):
        token_count = entry.token_count
        offset_end = offset_start + token_count - 1
        use_embedding_cache = index < batch.complete_window_count
        item_hash = None
        if use_embedding_cache:
            from sglang.srt.managers.mm_utils import hash_mm_item

            item_hash = hash_mm_item(
                entry.feature_hash,
                Modality.AUDIO,
                [(offset_start, offset_end)],
            )
        mm_items.append(
            MultimodalDataItem(
                modality=Modality.AUDIO,
                hash=item_hash,
                offsets=[(offset_start, offset_end)],
                feature=entry.feature,
                use_embedding_cache=use_embedding_cache,
                model_specific_data={
                    "feature_attention_mask": entry.attention_mask,
                },
            )
        )
        offset_start = offset_end + 1

    return mm_items, expanded_ids


def build_audio_encoder_windows(
    samples: Any,
    input_ids: torch.Tensor,
    placeholder_token_id: int,
    config: AudioEncoderWindowConfig,
    *,
    processor: Any,
    cache_namespace: bytes,
    first_window_index: int,
    feature_cache: AudioEncoderWindowFeatureCache | None = None,
) -> tuple[list[MultimodalDataItem], torch.Tensor]:
    """Convert one audio input into reusable complete windows and a mutable tail."""
    batch = _preprocess_audio_encoder_windows(
        samples,
        config,
        processor=processor,
        cache_namespace=cache_namespace,
        first_window_index=first_window_index,
        feature_cache=feature_cache,
    )
    return _assemble_audio_encoder_windows(input_ids, placeholder_token_id, batch)
