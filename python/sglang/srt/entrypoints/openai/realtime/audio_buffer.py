"""Rolling PCM buffer and audio helpers for realtime ASR.

Owns the current input buffer's PCM byte timeline. Resident bytes may be
compacted after inference, but offsets remain absolute until commit or clear, so
inference policy can keep valid cursors after bytes are dropped.
Input is PCM16 throughout, so byte offsets are kept sample-aligned.
"""

import msgspec
import numpy as np

# Realtime input is validated as PCM16; keep all byte offsets sample-aligned.
PCM_SAMPLE_WIDTH = 2

# Only skip windows that are effectively digital silence. This avoids empty
# audio-feature requests without treating low-volume speech as silence.
SLICED_SILENCE_RMS_THRESHOLD = 0.005


def resample_to_target_rate(pcm: bytes, src_rate: int, target_rate: int) -> bytes:
    if src_rate == target_rate or not pcm:
        return pcm
    import torch
    import torchaudio

    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    audio = torch.from_numpy(samples).unsqueeze(0)
    audio = torchaudio.functional.resample(
        audio, orig_freq=src_rate, new_freq=target_rate
    )
    samples = audio.squeeze(0).numpy()
    # Clip to int16 range via 2^15 - 1 so a clipped 1.0 stays representable.
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def pcm_to_float_samples(pcm: bytes) -> np.ndarray:
    # /32768.0 matches soundfile.read's default int16 normalization so the
    # samples are bit-equal to the prior PCM->WAV->sf.read path.
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def is_near_silent_pcm(pcm: bytes) -> bool:
    if not pcm:
        return True
    samples = np.frombuffer(pcm, dtype=np.int16)
    float_samples = samples.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(float_samples * float_samples)))
    return rms < SLICED_SILENCE_RMS_THRESHOLD


class AudioBuffer(msgspec.Struct):
    """Rolling PCM16 storage with input-absolute inference cursors."""

    max_buffer_bytes: int
    chunk_size_bytes: int
    overlap_bytes: int
    data: bytearray = bytearray()
    # Resident bytes may start after offset zero once slicing compacts them.
    base_offset_bytes: int = 0
    received_bytes: int = 0
    # Scheduled prevents a deferred slice from busy-looping; inferred advances
    # only when audio is accepted and therefore remains the next slice anchor.
    scheduled_offset_bytes: int = 0
    inferred_offset_bytes: int = 0

    def append_pcm(self, pcm: bytes) -> None:
        self.data.extend(pcm)
        self.received_bytes += len(pcm)

    def snapshot(self, start_offset_bytes: int, end_offset_bytes: int) -> bytes:
        """Copy an absolute range before later compaction moves resident bytes."""
        start = start_offset_bytes - self.base_offset_bytes
        end = end_offset_bytes - self.base_offset_bytes
        if not (0 <= start <= end <= len(self.data)):
            raise ValueError(
                "audio range "
                f"[{start_offset_bytes}, {end_offset_bytes}) is outside resident "
                f"[{self.base_offset_bytes}, {self.received_bytes})"
            )
        return bytes(memoryview(self.data)[start:end])

    def discard_before(self, offset_bytes: int) -> None:
        """Discard resident PCM before an absolute, sample-aligned offset."""
        if offset_bytes < self.base_offset_bytes or offset_bytes > self.received_bytes:
            raise ValueError(
                f"discard offset {offset_bytes} is outside resident range "
                f"[{self.base_offset_bytes}, {self.received_bytes}]"
            )
        drop_bytes = offset_bytes - self.base_offset_bytes
        drop_bytes -= drop_bytes % PCM_SAMPLE_WIDTH
        if drop_bytes <= 0:
            return

        del self.data[:drop_bytes]
        self.base_offset_bytes += drop_bytes

    @property
    def resident_bytes(self) -> int:
        return len(self.data)
