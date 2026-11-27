from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import signal

from .audio import AudioBuffer, mono_at_rate


def _robust_unit(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float64))
    lo = float(np.percentile(values, 20)) if values.size else 0.0
    hi = float(np.percentile(values, 99.5)) if values.size else 0.0
    if hi - lo < 1e-10:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _salient_pitches(spectrum: np.ndarray, frequencies: np.ndarray) -> list[tuple[int, float]]:
    if spectrum.size == 0:
        return []
    salience: list[tuple[int, float]] = []
    for midi in range(36, 89):
        fundamental = 440.0 * 2 ** ((midi - 69) / 12)
        score = 0.0
        for harmonic, weight in ((1, 1.0), (2, 0.62), (3, 0.36), (4, 0.22)):
            f = fundamental * harmonic
            if f >= frequencies[-1]:
                continue
            idx = int(round(f / (frequencies[1] - frequencies[0])))
            lo, hi = max(0, idx - 1), min(len(spectrum), idx + 2)
            if hi > lo:
                score += weight * float(np.max(spectrum[lo:hi])) / harmonic
        salience.append((midi, score))
    maximum = max((value for _, value in salience), default=0.0)
    if maximum <= 1e-9:
        return []
    # Keep a small chord when several pitch classes have independent harmonic support.
    selected: list[tuple[int, float]] = []
    for midi, value in sorted(salience, key=lambda item: item[1], reverse=True):
        if value < maximum * 0.34:
            continue
        if all(abs(midi - other) > 1 for other, _ in selected):
            selected.append((midi, value / maximum))
        if len(selected) == 3:
            break
    return selected


def transcribe_excerpt(track: AudioBuffer, grid: dict, bars: int = 4) -> dict:
    meter = int(grid.get("beats_per_bar", 4))
    beat_count = len(grid.get("beats", []))
    available_bars = max(2, beat_count // meter)
    bars = int(np.clip(bars, 2, min(16, available_bars)))
    start_beat = 0
    end_beat = min(beat_count, bars * meter)
    start_s = float(grid["beats"][start_beat]["time"])
    end_s = float(grid["beats"][end_beat]["time"]) if end_beat < beat_count else float(grid["duration"])
    beat_offsets = [
        float(grid["beats"][index]["time"] - start_s)
        for index in range(start_beat, end_beat)
    ]
    first = int(round(start_s * track.sample_rate))
    last = int(round(end_s * track.sample_rate))
    excerpt = track.samples[first:last]
    if len(excerpt) < track.sample_rate:
        raise ValueError("The selected excerpt is too short to transcribe.")
    mono = mono_at_rate(excerpt, track.sample_rate, 22050)
    n_fft, hop = 2048, 256
    frequencies, frame_times, transformed = signal.stft(mono, fs=22050, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    magnitude = np.abs(transformed).astype(np.float32)
    log_magnitude = np.log1p(magnitude * 40.0)
    positive_flux = np.maximum(np.diff(log_magnitude, axis=1, prepend=log_magnitude[:, :1]), 0.0)
    flux = positive_flux.sum(axis=0)
    if len(flux) >= 5:
        flux = signal.medfilt(flux, 3)
    if flux.max(initial=0) > 0:
        flux = flux / max(float(np.percentile(flux, 99)), 1e-8)
    low_mask = frequencies < 160
    mid_mask = (frequencies >= 160) & (frequencies < 5000)
    high_mask = frequencies >= 5000
    band_onsets = [
        _robust_unit(positive_flux[mask].sum(axis=0)) if mask.any() else np.zeros_like(flux)
        for mask in (low_mask, mid_mask, high_mask)
    ]
    peaks, properties = signal.find_peaks(flux, distance=max(2, int(0.075 * 22050 / hop)), prominence=max(0.025, float(np.percentile(flux, 72)) * 0.16))
    threshold = max(0.035, float(np.percentile(flux, 82)) * 0.22)
    peaks = [int(p) for p in peaks if flux[p] >= threshold]
    onset_times = np.asarray([float(frame_times[p]) for p in peaks], dtype=np.float64)
    # Align detected attacks to the nearest beat or half-beat boundary when the
    # detector is already close. This removes STFT hop jitter without forcing
    # syncopated onsets onto an unrelated grid point.
    subdivision_points = list(beat_offsets)
    subdivision_points.extend((a + b) * 0.5 for a, b in zip(beat_offsets[:-1], beat_offsets[1:]))
    aligned_onsets: dict[float, tuple[float, float]] = {}
    if subdivision_points:
        for peak, event_time in zip(peaks, onset_times.tolist()):
            nearest = min(subdivision_points, key=lambda point: abs(point - event_time))
            output_time = nearest if abs(nearest - event_time) <= 0.08 else float(event_time)
            key = round(float(output_time), 6)
            candidate = (float(event_time), float(flux[peak]))
            if key not in aligned_onsets or candidate[1] > aligned_onsets[key][1]:
                aligned_onsets[key] = candidate
    else:
        aligned_onsets = {round(float(t), 6): (float(t), float(flux[p])) for p, t in zip(peaks, onset_times.tolist())}
    events: dict[str, list[dict]] = {"Kick": [], "Snare": [], "Hi-hat": [], "Bass": [], "Melody": []}
    onset_frames_per_second = 22050 / hop
    kick_energy_ratios: list[float] = []
    strong_drum_times: list[float] = []
    for time_s, (detected_time, _) in sorted(aligned_onsets.items()):
        p = int(np.clip(round(detected_time * onset_frames_per_second), 0, magnitude.shape[1] - 1))
        a, b = p, min(magnitude.shape[1], p + max(2, int(0.085 * onset_frames_per_second)))
        frame = magnitude[:, a:b].mean(axis=1) if b > a else magnitude[:, p]
        low = float(frame[frequencies < 160].sum())
        mid = float(frame[(frequencies >= 160) & (frequencies < 5000)].sum())
        high = float(frame[frequencies >= 5000].sum())
        total = max(low + mid + high, 1e-8)
        low_change, mid_change, high_change = (float(np.clip(band[p], 0.0, 1.0)) for band in band_onsets)
        strength = float(np.clip(flux[p], 0.0, 1.0))
        velocity = int(np.clip(42 + strength * 78, 1, 120))
        emitted_drum = False
        # Classify independent band attacks, so a kick and snare can coexist
        # and a decaying bass tail does not turn every hat into a kick.
        if low_change >= 0.60 or (abs(time_s) <= 0.06 and low_change >= 0.35):
            events["Kick"].append({"start_seconds": time_s, "duration_seconds": 0.22, "pitch": 36, "velocity": velocity, "kind": "kick"})
            kick_energy_ratios.append(high / total)
            strong_drum_times.append(time_s)
            emitted_drum = True
        if mid_change >= 0.55 and high_change >= 0.5:
            events["Snare"].append({"start_seconds": time_s, "duration_seconds": 0.16, "pitch": 38, "velocity": velocity, "kind": "snare"})
            strong_drum_times.append(time_s)
            emitted_drum = True
        if high_change >= 0.20 and mid_change < 0.30:
            events["Hi-hat"].append({"start_seconds": time_s, "duration_seconds": 0.075, "pitch": 42, "velocity": velocity, "kind": "hat"})
            emitted_drum = True
        if not emitted_drum:
            # Keep a conservative fallback for quiet or unconventional drum
            # timbres whose attacks don't meet the calibrated band thresholds.
            if low / total > 0.25:
                events["Kick"].append({"start_seconds": time_s, "duration_seconds": 0.22, "pitch": 36, "velocity": velocity, "kind": "kick"})
            elif high / total > 0.16 and mid / total < 0.25:
                events["Hi-hat"].append({"start_seconds": time_s, "duration_seconds": 0.075, "pitch": 42, "velocity": velocity, "kind": "hat"})
            else:
                events["Snare"].append({"start_seconds": time_s, "duration_seconds": 0.16, "pitch": 38, "velocity": velocity, "kind": "snare"})

    # Some dense house loops have a hi-hat hit underneath every kick and snare.
    # When kick attacks consistently carry high-band energy, retain that layer
    # at the strong drum positions even if its onset is masked by the transient.
    if kick_energy_ratios and float(np.median(kick_energy_ratios)) > 0.12:
        existing_hat_times = [float(event["start_seconds"]) for event in events["Hi-hat"]]
        for time_s in strong_drum_times:
            if all(abs(time_s - existing) > 0.03 for existing in existing_hat_times):
                events["Hi-hat"].append({"start_seconds": time_s, "duration_seconds": 0.075, "pitch": 42, "velocity": 66, "kind": "hat"})
                existing_hat_times.append(time_s)

    # A long FFT window resolves low bass fundamentals better than the attack
    # spectrum. Emit a pitched part only when beat-synchronous notes show a
    # coherent multi-note line; this prevents drum harmonics from becoming a
    # fictitious bass/melody track.
    pitch_n_fft = 4096
    pitch_hop = 256
    pitch_frequencies, pitch_times, pitch_transformed = signal.stft(
        mono,
        fs=22050,
        window="hann",
        nperseg=pitch_n_fft,
        noverlap=pitch_n_fft - pitch_hop,
    )
    pitch_magnitude = np.abs(pitch_transformed).astype(np.float32)
    low_sequence: list[tuple[int, float] | None] = []
    high_sequence: list[tuple[int, float] | None] = []
    pitch_window_frames = max(1, int(round(0.30 * 22050 / pitch_hop)))
    for beat_time in beat_offsets:
        frame_index = int(np.clip(np.searchsorted(pitch_times, beat_time), 0, pitch_magnitude.shape[1] - 1))
        frame_end = min(pitch_magnitude.shape[1], frame_index + pitch_window_frames)
        spectrum = pitch_magnitude[:, frame_index:frame_end].mean(axis=1)
        candidates = _salient_pitches(spectrum, pitch_frequencies)
        low_sequence.append(next(((midi, confidence) for midi, confidence in candidates if 36 <= midi < 60), None))
        high_sequence.append(next(((midi, confidence) for midi, confidence in candidates if 60 <= midi <= 88), None))

    def coherent_line(sequence: list[tuple[int, float] | None]) -> bool:
        notes = [item[0] for item in sequence if item is not None]
        if len(notes) < max(6, int(np.ceil(len(sequence) * 0.45))) or len(set(notes)) < 3:
            return False
        repeat_support = 0.0
        for lag in range(max(2, len(notes) // 4), max(2, len(notes) // 2) + 1):
            compared = min(lag, len(sequence) - lag)
            if compared <= 0:
                continue
            matches = sum(
                sequence[index] is not None
                and sequence[index + lag] is not None
                and sequence[index][0] == sequence[index + lag][0]
                for index in range(compared)
            )
            repeat_support = max(repeat_support, matches / compared)
        return repeat_support >= 0.5 or len(notes) / max(len(sequence), 1) >= 0.75

    for sequence, target in ((low_sequence, "Bass"), (high_sequence, "Melody")):
        if not coherent_line(sequence):
            continue
        for index, item in enumerate(sequence):
            if item is None:
                continue
            midi, confidence = item
            next_time = beat_offsets[index + 1] if index + 1 < len(beat_offsets) else beat_offsets[index] + 0.30
            events[target].append({
                "start_seconds": beat_offsets[index],
                "duration_seconds": round(float(np.clip((next_time - beat_offsets[index]) * 0.75, 0.08, 0.45)), 4),
                "pitch": midi,
                "velocity": int(np.clip(38 + confidence * 76, 1, 118)),
                "kind": "pitched",
                "pitch_salience": round(confidence, 3),
            })
    for part, notes in events.items():
        notes.sort(key=lambda note: note["start_seconds"])
        for i, note in enumerate(notes):
            if i + 1 < len(notes):
                gap = notes[i + 1]["start_seconds"] - note["start_seconds"]
                note["duration_seconds"] = round(float(np.clip(gap * 0.82, 0.055, 0.6)), 4)
    # Keep empty tracks in the score so the synthesis page always exposes drums and a pitched part.
    track_specs = [
        {"name": name, "type": "drums" if name in {"Kick", "Snare", "Hi-hat"} else ("bass" if name == "Bass" else "melody"), "volume": 0.78 if name != "Hi-hat" else 0.42, "events": notes}
        for name, notes in events.items()
    ]
    return {
        "version": 1,
        "source_filename": track.filename,
        "source_audio_embedded": False,
        "tempo_bpm": grid["tempo_bpm"],
        "time_signature": grid["time_signature"],
        "bars": bars,
        "duration_seconds": round(max(0.1, end_s - start_s), 6),
        "start_seconds_in_source": round(start_s, 6),
        "tracks": track_specs,
        "analysis_method": "frequency-band onset detection with beat-synchronous 4096-point pitch analysis; pitched tracks require a coherent multi-note line. This remains an approximate transcription without source separation.",
    }


def build_playable_html(score: dict) -> str:
    template = Path(__file__).with_name("score_page.html").read_text(encoding="utf-8")
    encoded = json.dumps(score, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return template.replace("__BEAT_AGENT_SCORE__", encoded)

