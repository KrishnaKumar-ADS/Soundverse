from __future__ import annotations

import io
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_DECODED_BYTES = 512 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac"}


class AudioLoadError(ValueError):
    pass


@dataclass
class AudioBuffer:
    samples: np.ndarray  # frames x channels, float32 in [-1, 1]
    sample_rate: int
    subtype: str
    codec: str
    filename: str

    @property
    def duration(self) -> float:
        return self.samples.shape[0] / self.sample_rate

    @property
    def channels(self) -> int:
        return self.samples.shape[1]


def _ffprobe(data: bytes) -> dict:
    if not shutil.which("ffprobe"):
        raise AudioLoadError("FFprobe is required to read audio metadata. Install FFmpeg and add it to PATH.")
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_streams", "-of", "json", "-i", "pipe:0"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=45,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()[-500:]
        raise AudioLoadError(f"Could not inspect the audio file. {detail}")
    try:
        streams = json.loads(result.stdout).get("streams", [])
        return streams[0]
    except (ValueError, IndexError, TypeError) as exc:
        raise AudioLoadError("No readable audio stream was found in this file.") from exc


def _subtype_for(codec: str, bit_depth: int) -> str:
    if codec.endswith("_u8") or bit_depth == 8:
        return "PCM_U8"
    if codec.endswith("_s16le") or bit_depth == 16:
        return "PCM_16"
    if codec.endswith("_s24le") or bit_depth == 24:
        return "PCM_24"
    if codec.endswith("_s32le") or bit_depth == 32:
        return "PCM_32"
    if codec.endswith("_f32le"):
        return "FLOAT"
    if codec.endswith("_f64le"):
        return "DOUBLE"
    # Lossy formats have no PCM bit depth. Export them as high-resolution PCM.
    return "PCM_24"


def load_audio(data: bytes, filename: str) -> AudioBuffer:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise AudioLoadError("Upload a WAV, MP3, or FLAC file.")
    if not data:
        raise AudioLoadError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise AudioLoadError("The file exceeds the 512 MB upload limit.")
    stream = _ffprobe(data)
    try:
        sample_rate = int(stream["sample_rate"])
        channels = int(stream["channels"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AudioLoadError("The audio stream has invalid sample-rate or channel metadata.") from exc
    if sample_rate < 8000 or sample_rate > 192000 or channels < 1 or channels > 8:
        raise AudioLoadError("Audio must have a sample rate from 8–192 kHz and no more than 8 channels.")
    if float(stream.get("duration", 0) or 0) > 1800:
        raise AudioLoadError("Tracks longer than 30 minutes are not supported in this demo.")
    if not shutil.which("ffmpeg"):
        raise AudioLoadError("FFmpeg is required to decode WAV, MP3, and FLAC. Install FFmpeg and add it to PATH.")
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(sample_rate), "-ac", str(channels), "pipe:1"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=180,
    )
    if result.returncode != 0 or not result.stdout:
        detail = result.stderr.decode("utf-8", "replace").strip()[-500:]
        raise AudioLoadError(f"Could not decode the audio file. {detail}")
    if len(result.stdout) > MAX_DECODED_BYTES:
        raise AudioLoadError("Decoded audio exceeds the 512 MB working-memory limit. Use a shorter or lower-channel-count export.")
    mono_frames = len(result.stdout) // (4 * channels)
    if mono_frames < sample_rate // 2:
        raise AudioLoadError("The audio must be at least half a second long.")
    samples = np.frombuffer(result.stdout, dtype="<f4").copy()[: mono_frames * channels].reshape(-1, channels)
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    codec = str(stream.get("codec_name", "unknown"))
    bits = int(stream.get("bits_per_raw_sample") or stream.get("bits_per_sample") or 0)
    return AudioBuffer(samples=samples, sample_rate=sample_rate, subtype=_subtype_for(codec, bits), codec=codec, filename=Path(filename).name)


def wav_bytes(samples: np.ndarray, sample_rate: int, subtype: str = "PCM_24") -> bytes:
    output = io.BytesIO()
    safe = np.nan_to_num(np.asarray(samples, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    safe = np.clip(safe, -1.0, 1.0)
    sf.write(output, safe, sample_rate, format="WAV", subtype=subtype)
    return output.getvalue()


def mono_at_rate(samples: np.ndarray, source_rate: int, target_rate: int = 11025) -> np.ndarray:
    from math import gcd
    from scipy.signal import resample_poly

    mono = np.asarray(samples, dtype=np.float32).mean(axis=1)
    if source_rate == target_rate:
        return mono
    factor = gcd(source_rate, target_rate)
    return resample_poly(mono, target_rate // factor, source_rate // factor).astype(np.float32, copy=False)


def click_track(samples: np.ndarray, sample_rate: int, beats: list[dict], duration: float) -> np.ndarray:
    output = np.asarray(samples, dtype=np.float32).copy()
    length = len(output)
    click_len = max(1, int(sample_rate * 0.032))
    t = np.arange(click_len, dtype=np.float32) / sample_rate
    window = np.exp(-t * 105).astype(np.float32)
    for beat in beats:
        pos = int(round(float(beat["time"]) * sample_rate))
        if pos >= length:
            continue
        size = min(click_len, length - pos)
        accented = bool(beat.get("is_downbeat"))
        tone = 1760.0 if accented else 1320.0
        amplitude = 0.82 if accented else 0.48
        pulse = (np.sin(2 * np.pi * tone * t[:size]) * window[:size] * amplitude).astype(np.float32)
        output[pos : pos + size, :] += pulse[:, None]
    return np.clip(output, -1.0, 1.0)

