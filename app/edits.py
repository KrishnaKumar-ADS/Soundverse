from __future__ import annotations

import numpy as np

from .audio import AudioBuffer


class EditError(ValueError):
    pass


def beat_boundary(grid: dict, index: int) -> float:
    beats = grid["beats"]
    duration = float(grid["duration"])
    if index < 0 or index > len(beats):
        raise EditError(f"Beat boundary {index} is outside this track (0–{len(beats)}).")
    if index == len(beats):
        return duration
    return float(beats[index]["time"])


def _join(parts: list[np.ndarray], sample_rate: int) -> np.ndarray:
    parts = [np.asarray(p, dtype=np.float32).copy() for p in parts if len(p)]
    if not parts:
        return np.zeros((0, 1), dtype=np.float32)
    fade = max(1, int(round(sample_rate * 0.006)))
    for i, part in enumerate(parts):
        n = min(fade, len(part) // 2)
        if not n:
            continue
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n, endpoint=True))).astype(np.float32)
        part[:n] *= ramp[:, None]
        part[-n:] *= ramp[::-1, None]
    return np.concatenate(parts, axis=0)


def _sample_range(grid: dict, operation: dict, track: AudioBuffer) -> tuple[int, int, float, float]:
    first = int(operation.get("start_beat", -1))
    last = int(operation.get("end_beat", -1))
    if first < 0 or last <= first or last > len(grid["beats"]):
        raise EditError(f"Select a non-empty range inside beats 0–{len(grid['beats'])}.")
    start_s = beat_boundary(grid, first)
    end_s = beat_boundary(grid, last)
    start = int(np.clip(round(start_s * track.sample_rate), 0, len(track.samples)))
    end = int(np.clip(round(end_s * track.sample_rate), 0, len(track.samples)))
    if end <= start:
        raise EditError("That range contains no audio samples.")
    return start, end, start_s, end_s


def _apply_fade(samples: np.ndarray, start: int, end: int, direction: str) -> np.ndarray:
    output = samples.copy()
    length = end - start
    if length <= 1:
        raise EditError("The fade range is too short.")
    if direction == "out":
        ramp = np.linspace(1.0, 0.0, length, dtype=np.float32)
    else:
        ramp = np.linspace(0.0, 1.0, length, dtype=np.float32)
    output[start:end] *= ramp[:, None]
    return output


def apply_operation(track: AudioBuffer, grid: dict, operation: dict) -> tuple[AudioBuffer, dict]:
    kind = operation["kind"]
    samples = track.samples
    if kind == "gain":
        db = float(operation.get("decibels", 0.0))
        if not -48 <= db <= 24:
            raise EditError("Gain must be between -48 dB and +24 dB.")
        if operation.get("start_beat") is not None and operation.get("end_beat") is not None:
            start, end, start_s, end_s = _sample_range(grid, operation, track)
        else:
            start, end, start_s, end_s = 0, len(samples), 0.0, track.duration
        output = samples.copy()
        scaled = output[start:end] * (10 ** (db / 20))
        if np.max(np.abs(scaled), initial=0.0) > 1.0:
            raise EditError("That gain would clip the audio. Use a smaller dB change or lower the source level first.")
        output[start:end] = scaled.astype(np.float32)
    else:
        start, end, start_s, end_s = _sample_range(grid, operation, track)
        kind = operation["kind"]
        if kind == "remove":
            output = _join([samples[:start], samples[end:]], track.sample_rate)
        elif kind == "keep":
            output = _join([samples[start:end]], track.sample_rate)
        elif kind == "repeat":
            additional = int(operation.get("count", 1))
            if additional < 1 or additional > 32:
                raise EditError("Repeat count must be between 1 and 32 additional copies.")
            pieces = [samples[:start]] + [samples[start:end]] * (additional + 1) + [samples[end:]]
            output = _join(pieces, track.sample_rate)
        elif kind == "fade":
            output = _apply_fade(samples, start, end, operation.get("direction", "out"))
        elif kind in {"move", "insert"}:
            destination_beat = operation.get("destination_beat")
            if destination_beat is None:
                raise EditError("Choose a destination beat for this operation.")
            destination_s = beat_boundary(grid, int(destination_beat))
            destination = int(np.clip(round(destination_s * track.sample_rate), 0, len(samples)))
            if start <= destination <= end:
                raise EditError("The destination must be outside the selected source range.")
            if kind == "insert":
                output = _join([samples[:destination], samples[start:end], samples[destination:]], track.sample_rate)
            else:
                remaining = _join([samples[:start], samples[end:]], track.sample_rate)
                adjusted = destination if destination < start else max(0, destination - (end - start))
                adjusted = min(adjusted, len(remaining))
                output = _join([remaining[:adjusted], samples[start:end], remaining[adjusted:]], track.sample_rate)
        else:
            raise EditError(f"Unsupported edit operation: {kind}.")
    if output.shape[1] != track.channels:
        raise EditError("The edit changed the channel count unexpectedly.")
    if output.nbytes > 1_000_000_000:
        raise EditError("The edited audio would exceed the 1 GB in-memory render limit.")
    edited = AudioBuffer(output, track.sample_rate, track.subtype, track.codec, track.filename)
    return edited, {"start_seconds": round(start_s, 6), "end_seconds": round(end_s, 6), "duration_before": round(track.duration, 6), "duration_after": round(edited.duration, 6)}

