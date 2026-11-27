from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _midi_notes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        import mido
    except ImportError as exc:
        raise SystemExit("Install eval dependencies first: uv sync --extra eval") from exc
    midi = mido.MidiFile(path)
    events = []
    for track_index, track in enumerate(midi.tracks):
        tick = 0
        for message in track:
            tick += message.time
            events.append((tick, track_index, message))
    events.sort(key=lambda item: (item[0], item[1]))
    tempo = 500000
    previous_tick = 0
    seconds = 0.0
    active: dict[tuple[int, int], float] = {}
    intervals: list[tuple[float, float]] = []
    pitches: list[float] = []
    for tick, track_index, message in events:
        seconds += mido.tick2second(tick - previous_tick, midi.ticks_per_beat, tempo)
        previous_tick = tick
        if message.type == "set_tempo":
            tempo = message.tempo
        elif message.type == "note_on" and message.velocity > 0:
            active[(message.channel, message.note)] = seconds
        elif message.type == "note_off" or (message.type == "note_on" and message.velocity == 0):
            key = (message.channel, message.note)
            start = active.pop(key, None)
            if start is not None and seconds > start:
                intervals.append((start, seconds))
                pitches.append(float(message.note))
    return np.asarray(intervals, dtype=np.float64).reshape((-1, 2)), np.asarray(pitches, dtype=np.float64)


def _audio_onsets(path: Path) -> np.ndarray:
    from app.audio import load_audio, mono_at_rate

    audio = load_audio(path.read_bytes(), path.name)
    mono = mono_at_rate(audio.samples, audio.sample_rate, 11025)
    frequencies, frame_times, transformed = signal.stft(mono, fs=11025, nperseg=2048, noverlap=1792)
    magnitude = np.abs(transformed)
    flux = np.maximum(np.diff(np.log1p(magnitude * 50), axis=1, prepend=magnitude[:, :1]), 0).sum(axis=0)
    if len(flux) >= 5:
        flux = signal.medfilt(flux, 3)
    scale = max(float(np.percentile(flux, 99.5)), 1e-9)
    peaks, _ = signal.find_peaks(flux, distance=4, prominence=scale * 0.045)
    threshold = max(scale * 0.08, float(np.percentile(flux, 80)))
    return np.asarray([frame_times[p] for p in peaks if flux[p] >= threshold], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a generated JSON score against reference MIDI using mir_eval.")
    parser.add_argument("score", type=Path)
    parser.add_argument("reference_midi", type=Path)
    parser.add_argument("--source-audio", type=Path, help="Optional original audio for rendered-onset comparison")
    parser.add_argument("--rendered-wav", type=Path, help="Optional offline Web Audio WAV export")
    args = parser.parse_args()
    try:
        import mir_eval
    except ImportError as exc:
        raise SystemExit("Install eval dependencies first: uv sync --extra eval") from exc
    score = json.loads(args.score.read_text(encoding="utf-8"))
    ref_intervals, ref_midi = _midi_notes(args.reference_midi)
    est_intervals = []
    est_midi = []
    for track in score.get("tracks", []):
        for event in track.get("events", []):
            start = float(event.get("start_seconds", 0.0))
            end = start + max(0.01, float(event.get("duration_seconds", 0.1)))
            est_intervals.append((start, end))
            est_midi.append(float(event["pitch"]))
    est_intervals = np.asarray(est_intervals, dtype=np.float64).reshape((-1, 2))
    midi_to_hz = lambda midi: 440.0 * 2 ** ((np.asarray(midi, dtype=np.float64) - 69.0) / 12.0)
    f1 = float(mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, midi_to_hz(ref_midi), est_intervals, midi_to_hz(est_midi),
        onset_tolerance=0.05, offset_ratio=None,
    )[2]) if len(ref_intervals) and len(est_intervals) else 0.0
    result = {"reference_notes": len(ref_intervals), "estimated_events": len(est_intervals), "pitch_and_onset_f1_50ms_offsets_ignored": round(f1, 4)}
    if args.source_audio and args.rendered_wav:
        source_onsets = _audio_onsets(args.source_audio)
        rendered_onsets = _audio_onsets(args.rendered_wav)
        onset_f1, onset_precision, onset_recall = mir_eval.onset.f_measure(source_onsets, rendered_onsets, window=0.05)
        result["rendered_vs_source_onset_precision_50ms"] = round(float(onset_precision), 4)
        result["rendered_vs_source_onset_recall_50ms"] = round(float(onset_recall), 4)
        result["rendered_vs_source_onset_f1_50ms"] = round(float(onset_f1), 4)
        result["source_onset_count"] = len(source_onsets)
        result["rendered_onset_count"] = len(rendered_onsets)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

