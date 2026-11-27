from __future__ import annotations

import shutil
import subprocess

import numpy as np
from scipy import signal

from .audio import AudioBuffer, load_audio, wav_bytes


def _phase_vocoder_channel(samples: np.ndarray, sample_rate: int, speed: float) -> np.ndarray:
    if abs(speed - 1.0) < 1e-5:
        return samples.astype(np.float32, copy=True)
    n_fft, hop = 2048, 512
    _, _, transformed = signal.stft(samples, fs=sample_rate, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros", padded=True)
    frames = transformed.shape[1]
    if frames < 3:
        return samples.astype(np.float32, copy=True)
    positions = np.arange(0, max(1, frames - 1), speed, dtype=np.float64)
    output = np.empty((transformed.shape[0], len(positions)), dtype=np.complex64)
    phase = np.angle(transformed[:, 0]).astype(np.float64)
    omega = 2.0 * np.pi * hop * np.arange(transformed.shape[0]) / n_fft
    for out_index, position in enumerate(positions):
        left = min(int(position), frames - 2)
        alpha = float(position - left)
        mag = np.abs(transformed[:, left]) * (1.0 - alpha) + np.abs(transformed[:, left + 1]) * alpha
        if out_index:
            delta = np.angle(transformed[:, left + 1]) - np.angle(transformed[:, left]) - omega
            delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
            phase += speed * (omega + delta)
        output[:, out_index] = (mag * np.exp(1j * phase)).astype(np.complex64)
    _, stretched = signal.istft(output, fs=sample_rate, window="hann", nperseg=n_fft, noverlap=n_fft - hop, input_onesided=True, boundary=True)
    target_length = max(1, int(round(len(samples) / speed)))
    if len(stretched) < target_length:
        stretched = np.pad(stretched, (0, target_length - len(stretched)))
    return np.asarray(stretched[:target_length], dtype=np.float32)


def phase_vocoder(samples: np.ndarray, sample_rate: int, speed: float) -> np.ndarray:
    if not 0.67 <= speed <= 1.5:
        raise ValueError("Pitch-preserving sync is limited to a 0.67–1.50 speed ratio for audio quality.")
    return np.stack([_phase_vocoder_channel(samples[:, channel], sample_rate, speed) for channel in range(samples.shape[1])], axis=1)


def tempo_stretch(samples: np.ndarray, sample_rate: int, speed: float) -> tuple[np.ndarray, str]:
    """Change tempo while preserving pitch, favoring transient-aligned WSOLA."""
    if not 0.67 <= speed <= 1.5:
        raise ValueError("Pitch-preserving sync is limited to a 0.67–1.50 speed ratio for audio quality.")
    if abs(speed - 1.0) < 1e-5:
        return samples.astype(np.float32, copy=True), "no stretch (1:1 tempo)"

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel", "error",
            "-i", "pipe:0",
            "-af", f"atempo={speed:.9f}",
            "-acodec", "pcm_f32le",
            "-f", "wav",
            "pipe:1",
        ]
        try:
            result = subprocess.run(
                command,
                input=wav_bytes(samples, sample_rate, "FLOAT"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120,
                check=False,
            )
            if result.returncode == 0 and result.stdout:
                rendered = load_audio(result.stdout, "tempo-stretched.wav")
                if rendered.sample_rate == sample_rate and rendered.samples.shape[1] == samples.shape[1]:
                    return rendered.samples, "FFmpeg atempo (WSOLA)"
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass

    return phase_vocoder(samples, sample_rate, speed), "SciPy phase vocoder (fallback)"


def render_sync(master: AudioBuffer, master_grid: dict, partner: AudioBuffer, partner_grid: dict, start_bar: int = 1, seconds: float = 60.0) -> tuple[bytes, dict]:
    if start_bar < 1:
        raise ValueError("The master start bar uses one-based numbering.")
    if not 5 <= seconds <= 120:
        raise ValueError("The overlap duration must be between 5 and 120 seconds.")
    master_anchor = next(((index, beat) for index, beat in enumerate(master_grid["beats"]) if beat["is_downbeat"] and beat["bar"] == start_bar), None)
    if master_anchor is None:
        raise ValueError(f"Master bar {start_bar} has no detected downbeat. Choose a bar present in the grid.")
    master_anchor_index, master_downbeat = master_anchor
    partner_anchor = next(((index, beat) for index, beat in enumerate(partner_grid["beats"]) if beat.get("is_downbeat")), None)
    if partner_anchor is None:
        partner_anchor_index, partner_downbeat = 0, partner_grid["beats"][0]
    else:
        partner_anchor_index, partner_downbeat = partner_anchor
    master_bpm = float(master_grid["tempo_bpm"])
    partner_bpm = float(partner_grid["tempo_bpm"])
    speed = master_bpm / max(partner_bpm, 1e-8)
    master_start = float(master_downbeat["time"])
    partner_start = float(partner_downbeat["time"])

    # Calibrate the rendered phase from corresponding analyzed beats. The
    # center of the first 32 pulse offsets is robust to a single poor beat.
    paired_offsets = []
    pair_count = min(32, len(master_grid["beats"]) - master_anchor_index, len(partner_grid["beats"]) - partner_anchor_index)
    for offset_index in range(max(0, pair_count)):
        master_time = float(master_grid["beats"][master_anchor_index + offset_index]["time"])
        partner_time = float(partner_grid["beats"][partner_anchor_index + offset_index]["time"])
        master_relative = master_time - master_start
        partner_relative = (partner_time - partner_start) / speed
        if master_relative >= seconds:
            break
        paired_offsets.append(master_relative - partner_relative)
    grid_phase_shift = float(np.median(paired_offsets)) if paired_offsets else 0.0
    # Keep all samples by adding a small preroll to the later stem instead of
    # clipping an early downbeat at the beginning of the mix.
    master_output_offset = max(0.0, -grid_phase_shift)
    partner_output_offset = max(0.0, grid_phase_shift)

    # Resample B to the master rate, then use transient-aligned time stretching.
    if partner.sample_rate == master.sample_rate:
        partner_samples = partner.samples
    else:
        from math import gcd
        factor = gcd(partner.sample_rate, master.sample_rate)
        partner_samples = signal.resample_poly(partner.samples, master.sample_rate // factor, partner.sample_rate // factor, axis=0).astype(np.float32)
    beat_period = 60.0 / max(partner_bpm, 1e-8)
    pre_roll = min(partner_start, 2.0 * beat_period)
    source_start = int(round((partner_start - pre_roll) * master.sample_rate))
    source_end = min(
        len(partner_samples),
        int(round((partner_start + seconds * speed + 2.0 * beat_period) * master.sample_rate)),
    )
    partner_excerpt = partner_samples[source_start:source_end]
    stretched, stretch_method = tempo_stretch(partner_excerpt, master.sample_rate, speed)
    master_length = int(round(seconds * master.sample_rate))
    partner_start_after_stretch = int(round(pre_roll / speed * master.sample_rate))
    a_start = int(round(master_start * master.sample_rate))
    left = np.zeros((master_length, 2), dtype=np.float32)
    right = np.zeros((master_length, 2), dtype=np.float32)

    def stereo_slice(data: np.ndarray, source_start: int, target: np.ndarray, target_offset: float = 0.0) -> None:
        target_start = int(round(target_offset * master.sample_rate))
        target_start = max(0, min(target_start, len(target)))
        available = len(target) - target_start
        source_end = min(len(data), source_start + len(target))
        if source_end <= source_start:
            return
        source_end = min(source_end, source_start + available)
        if source_end <= source_start:
            return
        chunk = data[source_start:source_end]
        if chunk.shape[1] == 1:
            chunk = np.repeat(chunk, 2, axis=1)
        elif chunk.shape[1] > 2:
            chunk = chunk[:, :2]
        target[target_start : target_start + len(chunk)] = chunk

    stereo_slice(master.samples, a_start, left, master_output_offset)
    stereo_slice(stretched, partner_start_after_stretch, right, partner_output_offset)
    mix = np.clip((left + right) * 0.5, -1.0, 1.0)
    result = wav_bytes(mix, master.sample_rate, "PCM_24")
    metadata = {
        "master_tempo_bpm": round(master_bpm, 4),
        "partner_tempo_bpm": round(partner_bpm, 4),
        "time_stretch_speed_ratio": round(speed, 6),
        "ratio_definition": "partner playback speed multiplier; >1 speeds B up",
        "master_start_bar": start_bar,
        "master_start_seconds": round(master_start, 6),
        "partner_source_downbeat_seconds": round(partner_start, 6),
        "alignment_offset_seconds": round(master_start - partner_start / speed + grid_phase_shift, 6),
        "grid_phase_shift_seconds": round(grid_phase_shift, 6),
        "render_master_offset_seconds": round(master_output_offset, 6),
        "render_partner_offset_seconds": round(partner_output_offset, 6),
        "grid_alignment_beats_used": len(paired_offsets),
        "stretched_partner_source_seconds": round(len(partner_excerpt) / master.sample_rate, 3),
        "duration_seconds": seconds,
        "pitch_preserved": True,
        "stretch_method": stretch_method,
        "master_tempo_type": master_grid.get("tempo_type"),
        "partner_tempo_type": partner_grid.get("tempo_type"),
        "variable_tempo_warning": "A single global ratio is used; substantial tempo changes may cause later drift." if master_grid.get("tempo_type") == "variable" or partner_grid.get("tempo_type") == "variable" else None,
    }
    return result, metadata

