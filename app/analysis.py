from __future__ import annotations

import time
import os
import threading

import numpy as np
from scipy import signal

from .audio import AudioBuffer, mono_at_rate


ANALYSIS_RATE = 11025
HOP = 128
N_FFT = 2048
# Beat This!'s 50 fps postprocessor placed steady events about 33 ms early on
# the synthetic reference grid; public results were cross-checked separately.
NEURAL_PHASE_CORRECTION_SEC = 0.033
_NEURAL_LOCK = threading.Lock()
_NEURAL_MODEL = None
_NEURAL_POSTPROCESSOR = None
_NEURAL_UNAVAILABLE = False


def _neural_predictions(mono: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Return Beat This! beat/downbeat times and activation confidences when installed."""
    global _NEURAL_MODEL, _NEURAL_POSTPROCESSOR, _NEURAL_UNAVAILABLE
    if os.getenv("BEAT_AGENT_DISABLE_NEURAL", "").lower() in {"1", "true", "yes"} or _NEURAL_UNAVAILABLE:
        return None
    try:
        with _NEURAL_LOCK:
            if _NEURAL_MODEL is None:
                from beat_this.inference import Audio2Frames
                from beat_this.model.postprocessor import Postprocessor

                checkpoint = os.getenv("BEAT_THIS_CHECKPOINT", "final0")
                _NEURAL_MODEL = Audio2Frames(checkpoint_path=checkpoint, device="cpu")
                _NEURAL_POSTPROCESSOR = Postprocessor(type="minimal", fps=50)
            import torch

            with torch.inference_mode():
                beat_logits, downbeat_logits = _NEURAL_MODEL(mono, sample_rate)
            beat_times, downbeat_times = _NEURAL_POSTPROCESSOR(beat_logits, downbeat_logits)
            beat_times = np.asarray(beat_times, dtype=np.float64)
            downbeat_times = np.asarray(downbeat_times, dtype=np.float64)
            beat_frame = np.clip(np.rint(beat_times * 50).astype(int), 0, len(beat_logits) - 1)
            downbeat_frame = np.clip(np.rint(downbeat_times * 50).astype(int), 0, len(downbeat_logits) - 1)
            beat_prob = torch.sigmoid(beat_logits).detach().cpu().numpy()
            downbeat_prob = torch.sigmoid(downbeat_logits).detach().cpu().numpy()
            beat_conf = float(np.mean(beat_prob[beat_frame])) if len(beat_frame) else 0.0
            downbeat_conf = float(np.mean(downbeat_prob[downbeat_frame])) if len(downbeat_frame) else 0.0
            return beat_times, downbeat_times, beat_conf, downbeat_conf
    except (ImportError, ModuleNotFoundError):
        _NEURAL_UNAVAILABLE = True
        return None
    except Exception:
        # A missing checkpoint/network or incompatible optional runtime should not block local DSP analysis.
        _NEURAL_UNAVAILABLE = True
        return None


def _robust_unit(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float64))
    lo = float(np.percentile(values, 20)) if values.size else 0.0
    hi = float(np.percentile(values, 99.5)) if values.size else 0.0
    if hi - lo < 1e-10:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _autocorrelation_candidates(onset: np.ndarray, fps: float) -> tuple[float, float]:
    env = np.asarray(onset, dtype=np.float64)
    env = env - np.mean(env)
    if len(env) < int(fps * 3):
        raise ValueError("The clip is too short to estimate a beat grid reliably.")
    raw = signal.correlate(env, env, mode="full", method="fft")[len(env) - 1 :]
    raw = np.maximum(raw, 0)
    max_lag = min(len(raw) - 1, int(round(fps * 60 / 45)))
    min_lag = max(2, int(round(fps * 60 / 220)))
    if max_lag <= min_lag:
        raise ValueError("Could not find a usable tempo range in this clip.")
    lags = np.arange(min_lag, max_lag + 1)
    norm = raw[lags] / np.maximum(raw[0] * (len(env) - lags) / len(env), 1e-12)
    if norm.max(initial=0) <= 1e-10:
        raise ValueError("No clear rhythmic pulse was detected. Try a clip with a stronger beat.")
    peaks, _ = signal.find_peaks(norm)
    peak_indexes = peaks[np.argsort(norm[peaks])[-12:]] if len(peaks) else np.argsort(norm)[-12:]
    periods: set[int] = set()
    for local in peak_indexes:
        lag = int(lags[local])
        for multiplier in (0.5, 1.0, 2.0):
            p = int(round(lag * multiplier))
            if min_lag <= p <= max_lag:
                periods.add(p)
    for lag in lags[np.argsort(norm)[-10:]]:
        periods.add(int(lag))

    def score(period: int) -> float:
        harmonic = 0.0
        weight = 0.0
        for multiple, w in ((1, 1.0), (2, 0.65), (3, 0.25), (4, 0.12)):
            index = period * multiple
            if index < len(raw):
                harmonic += float(raw[index] / max(raw[0], 1e-12)) * w
                weight += w
        bpm = 60.0 * fps / period
        # Mildly prefer common DJ pulse rates while retaining half/double-time alternatives.
        prior = np.exp(-0.000018 * (bpm - 118.0) ** 2)
        return (harmonic / max(weight, 1e-9)) * (0.94 + 0.06 * prior)

    best = max(periods, key=score)
    confidence = float(np.clip(score(best) * 2.8, 0.0, 1.0))
    return float(best), confidence


def _track_beats(onset: np.ndarray, period: float) -> np.ndarray:
    n = len(onset)
    lower = max(3, int(round(period * 0.72)))
    upper = max(lower + 1, int(round(period * 1.28)))
    lags = np.arange(lower, upper + 1, dtype=np.int32)
    penalty = 0.055 * np.square(np.log(lags / period))
    scores = np.zeros(n, dtype=np.float32)
    previous = np.full(n, -1, dtype=np.int32)
    for frame in range(n):
        active = lags[lags <= frame]
        if active.size:
            values = scores[frame - active] - penalty[: len(active)]
            choice = int(np.argmax(values))
            if values[choice] > 0.04:
                previous[frame] = frame - int(active[choice])
                scores[frame] = onset[frame] + values[choice]
            else:
                scores[frame] = onset[frame]
        else:
            scores[frame] = onset[frame]
    cursor = int(np.argmax(scores))
    path: list[int] = []
    while cursor >= 0:
        path.append(cursor)
        cursor = int(previous[cursor])
    path.reverse()
    if len(path) < 4:
        peaks, _ = signal.find_peaks(onset, distance=max(1, int(period * 0.65)), prominence=0.08)
        if len(peaks) >= 4:
            path = peaks.tolist()
    if len(path) < 2:
        return np.array([], dtype=np.float64)
    return np.asarray(path, dtype=np.float64)


def _refine_events(events: np.ndarray, frame_times: np.ndarray, onset: np.ndarray, radius_s: float = 0.035) -> np.ndarray:
    """Refine model frame times to local spectral-flux peaks with sub-frame interpolation."""
    refined: list[float] = []
    for event in events:
        lo = int(np.searchsorted(frame_times, event - radius_s, side="left"))
        hi = int(np.searchsorted(frame_times, event + radius_s, side="right"))
        lo, hi = max(0, lo), min(len(onset), hi)
        if hi <= lo:
            refined.append(float(event))
            continue
        peak = lo + int(np.argmax(onset[lo:hi]))
        offset = 0.0
        if 0 < peak < len(onset) - 1:
            y0, y1, y2 = map(float, onset[peak - 1 : peak + 2])
            denominator = y0 - 2.0 * y1 + y2
            if denominator < -1e-9:
                offset = float(np.clip(0.5 * (y0 - y2) / denominator, -0.5, 0.5))
        position = float(np.clip(peak + offset, 0, len(frame_times) - 1))
        refined.append(float(np.interp(position, np.arange(len(frame_times)), frame_times)))
    return np.asarray(refined, dtype=np.float64)


def _meter_and_phase(accent: np.ndarray) -> tuple[int, int, float, dict[str, float]]:
    # The generic accent profile distinguishes common 3/4, 4/4 and 6/4-like
    # groupings. 6/8's two dotted-quarter DJ pulses are selected only by the
    # compound-meter retracker, which has stronger evidence than this profile.
    choices = (3, 4, 6)
    scores: dict[int, float] = {}
    for meter in choices:
        if len(accent) < meter * 3:
            scores[meter] = 0.0
            continue
        a = accent[:-meter]
        b = accent[meter:]
        corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-8 and b.std() > 1e-8 else 0.0
        profiles = np.array([accent[p::meter].mean() for p in range(meter)])
        contrast = float((profiles.max() - profiles.min()) / (profiles.mean() + 1e-8))
        scores[meter] = 0.68 * max(0.0, corr) + 0.32 * min(1.0, contrast)
    # Four beats is the neutral prior. Choose 3 or 6 only when their periodic evidence is clear.
    meter = 4
    for candidate in (3, 6):
        if scores.get(candidate, 0.0) > scores.get(meter, 0.0) * 1.12 + 0.025:
            meter = candidate
    profile = np.array([accent[p::meter].mean() for p in range(meter)])
    spread = float(profile.max() - profile.min()) if len(profile) else 0.0
    phase = int(np.argmax(profile)) if spread > max(0.035, float(profile.mean()) * 0.08) else 0
    phase_conf = float(np.clip(spread / (float(profile.mean()) + 0.1), 0.0, 1.0))
    return meter, phase, phase_conf, {str(k): round(v, 4) for k, v in scores.items()}


def analyze_audio(track: AudioBuffer) -> dict:
    started = time.perf_counter()
    mono = mono_at_rate(track.samples, track.sample_rate, ANALYSIS_RATE)
    _, times, spectrum = signal.stft(
        mono,
        fs=ANALYSIS_RATE,
        window="hann",
        nperseg=N_FFT,
        noverlap=N_FFT - HOP,
        boundary="zeros",
        padded=True,
    )
    magnitude = np.abs(spectrum).astype(np.float32)
    log_mag = np.log1p(magnitude * 50.0)
    flux = np.maximum(np.diff(log_mag, axis=1, prepend=log_mag[:, :1]), 0.0).sum(axis=0)
    onset = _robust_unit(signal.medfilt(flux, kernel_size=3))
    fps = ANALYSIS_RATE / HOP
    neural = _neural_predictions(mono, ANALYSIS_RATE)
    model_downbeats = np.array([], dtype=np.float64)
    adaptive_compound_meter = False
    neural_start_anchor = 0.0
    if neural is not None and len(neural[0]) >= 4:
        beat_times, model_downbeats, tempo_conf, model_downbeat_conf = neural
        beat_times = _refine_events(beat_times, times, onset)
        neural_start_anchor = float(beat_times[0])
        model_downbeats = _refine_events(model_downbeats, times, onset)
        tracker_name = "Beat This! neural tracker"
        # The neural peak picker can stop after a tempo change or emit several
        # subdivision peaks per beat. Re-track only when its coverage is far
        # from the pulse implied by its own median interval. The onset DP keeps
        # the local tempo flexible while filling missing beats.
        neural_intervals = np.diff(beat_times)
        if len(neural_intervals):
            neural_period = float(np.median(neural_intervals))
            expected_count = track.duration / max(neural_period, 1e-8)
            coverage = len(beat_times) / max(expected_count, 1.0)
            downbeat_density = len(model_downbeats) / max(len(beat_times), 1)
            missing_tail = track.duration - float(beat_times[-1]) > max(2.0, 4.0 * neural_period)
            long_internal_gap = float(np.max(neural_intervals)) > max(5.0, 5.0 * neural_period)
            compound_overbeat = coverage > 1.15 and downbeat_density > 0.58
            if missing_tail or long_internal_gap or compound_overbeat:
                # A very high downbeat-to-beat ratio is a useful warning that
                # the model is labeling triplet subdivisions as beats (notably
                # in compound meter). A slower DP constraint suppresses them;
                # the returned BPM is still measured from the resulting grid.
                seed_period = neural_period * (2.0 if compound_overbeat else 1.0)
                adaptive_compound_meter = seed_period > neural_period * 1.5
                adaptive_path = _track_beats(onset, seed_period * fps)
                if len(adaptive_path) >= 4:
                    adaptive_times: list[float] = []
                    radius = max(1, int(round(0.09 * fps)))
                    for frame in adaptive_path:
                        center = int(round(frame))
                        lo = max(0, center - radius)
                        hi = min(len(onset), center + radius + 1)
                        best = lo + int(np.argmax(onset[lo:hi]))
                        adaptive_times.append(float(times[min(best, len(times) - 1)]))
                    beat_times = np.asarray(adaptive_times, dtype=np.float64)
                    if adaptive_compound_meter and len(beat_times) >= 8:
                        # Remove subdivision peaks by fitting one dotted-quarter
                        # pulse to the retracked events. The model's first beat
                        # is the phase anchor; robust integer indices reject an
                        # isolated early/late peak and fill missed opening beats.
                        local_period = float(np.median(np.diff(beat_times[1:])))
                        if local_period > 0:
                            pulse_count = int(np.floor((track.duration - neural_start_anchor - 0.5 * local_period) / local_period)) + 1
                            pulse_count = max(1, pulse_count)
                            pulse_indexes = np.rint((beat_times - neural_start_anchor) / local_period).astype(int)
                            residuals = np.abs(beat_times - (neural_start_anchor + pulse_indexes * local_period))
                            keep = (pulse_indexes >= 0) & (pulse_indexes < pulse_count) & (residuals <= local_period * 0.18)
                            if keep.sum() >= 6:
                                slope, _ = np.polyfit(pulse_indexes[keep], beat_times[keep], 1)
                                if 0.45 <= slope <= 1.2:
                                    beat_times = neural_start_anchor + np.arange(pulse_count, dtype=np.float64) * slope
                    # Keep the downbeat anchor for phase, but don't trust its
                    # spacing to set meter after the neural grid was retracked.
                    model_downbeat_conf = 0.0
                    tracker_name = "adaptive onset/neural-seeded tracker"
    else:
        period_frames, tempo_conf = _autocorrelation_candidates(onset, fps)
        frame_path = _track_beats(onset, period_frames)
        if len(frame_path) < 4:
            raise ValueError("The beat tracker found too few beat events to create a dependable grid.")
        refined: list[float] = []
        radius = max(1, int(round(0.09 * fps)))
        for frame in frame_path:
            center = int(round(frame))
            lo = max(0, center - radius)
            hi = min(len(onset), center + radius + 1)
            best = lo + int(np.argmax(onset[lo:hi]))
            refined.append(float(times[min(best, len(times) - 1)]))
        beat_times = np.asarray(refined, dtype=np.float64)
        tracker_name = "spectral-flux dynamic-programming fallback"
        model_downbeat_conf = 0.0
    beat_times = beat_times[np.concatenate(([True], np.diff(beat_times) > 0.18))]
    beat_times = beat_times[(beat_times >= 0.0) & (beat_times < track.duration)]
    if len(beat_times) > 1 and track.duration - beat_times[-1] < 0.05:
        # Suppress a final-frame activation caused by model padding at a hard
        # file boundary (e.g. a predicted beat 33 ms before a 6-minute cutoff).
        beat_times = beat_times[:-1]
    intervals = np.diff(beat_times)
    if len(intervals) < 2:
        raise ValueError("The detected beat grid is too short to estimate tempo.")
    median_interval = float(np.median(intervals))
    interval_cv = float(np.std(intervals) / max(median_interval, 1e-8))
    # On steady material, regress all beat observations to suppress local onset jitter and long-term drift.
    if interval_cv < 0.055 and len(beat_times) >= 8:
        indexes = np.arange(len(beat_times), dtype=np.float64)
        slope, intercept = np.polyfit(indexes, beat_times, 1)
        residual = beat_times - (intercept + indexes * slope)
        keep = np.abs(residual) <= max(0.035, 2.5 * float(np.median(np.abs(residual)) + 1e-6))
        if keep.sum() >= max(6, len(beat_times) // 2):
            slope, intercept = np.polyfit(indexes[keep], beat_times[keep], 1)
            beat_times = intercept + indexes * slope
            median_interval = float(slope)
            interval_cv = float(np.std(np.diff(beat_times)) / max(median_interval, 1e-8))
    timing_phase_correction = 0.0
    if neural is not None and not adaptive_compound_meter:
        # Correct the fixed early phase from the 50 fps neural postprocessor.
        # Keep a beat exactly at the file start anchored at zero; all following
        # events move by the same amount, preserving the annotated pulse phase.
        if beat_times[0] <= 0.005:
            beat_times[0] = max(0.0, beat_times[0])
            beat_times[1:] += NEURAL_PHASE_CORRECTION_SEC
        else:
            beat_times += NEURAL_PHASE_CORRECTION_SEC
        timing_phase_correction = NEURAL_PHASE_CORRECTION_SEC
        beat_times = beat_times[(beat_times >= 0.0) & (beat_times < track.duration)]
    # Combine low-frequency impact and spectral flux for meter/downbeat evidence.
    frequencies = np.fft.rfftfreq(N_FFT, 1.0 / ANALYSIS_RATE)
    low_mask = frequencies <= 180
    low_energy = magnitude[low_mask].mean(axis=0) if low_mask.any() else onset
    low = _robust_unit(low_energy)
    accent = 0.55 * onset + 0.45 * low
    beat_frames = np.clip(np.round(beat_times * fps).astype(int), 0, len(accent) - 1)
    beat_accent = accent[beat_frames]
    meter, downbeat_phase, downbeat_conf, meter_scores = _meter_and_phase(beat_accent)
    downbeat_phase_support = 0.0
    downbeat_phase_method = "accent profile"
    if adaptive_compound_meter:
        # The slower pulse constraint above is selected only when the model
        # emits far too many beats and downbeat peaks. In this compound-meter
        # case, DJ beats are dotted quarters: two per 6/8 bar.
        meter = 2
    if len(model_downbeats):
        downbeat_indexes = np.asarray([int(np.argmin(np.abs(beat_times - t))) for t in model_downbeats], dtype=int)
        downbeat_gaps = np.diff(downbeat_indexes)
        if len(downbeat_gaps):
            values, counts = np.unique(downbeat_gaps, return_counts=True)
            mode_index = int(np.argmax(counts))
            candidate_meter = int(values[mode_index])
            support = float(counts[mode_index] / len(downbeat_gaps))
            if candidate_meter in (3, 4, 6) and support >= 0.75:
                meter = candidate_meter
        if len(downbeat_indexes):
            if adaptive_compound_meter:
                # The compound retracker intentionally uses dotted-quarter
                # pulses; keep its first downbeat anchor instead of applying
                # the regular-meter phase vote.
                downbeat_phase = int(downbeat_indexes[0] % meter)
                downbeat_phase_support = 1.0
                downbeat_phase_method = "compound-meter first downbeat"
            else:
                # Use all model downbeat events as phase votes. A single early
                # false positive should not rotate every bar in the grid.
                phase_votes = downbeat_indexes % meter
                phase_counts = np.bincount(phase_votes, minlength=meter)
                phase_mode = int(np.argmax(phase_counts))
                downbeat_phase_support = float(phase_counts[phase_mode] / len(phase_votes))
                if downbeat_phase_support >= 0.5:
                    downbeat_phase = phase_mode
                    downbeat_phase_method = "neural downbeat majority"
                else:
                    downbeat_phase_method = "accent profile (weak neural agreement)"
            downbeat_conf = float(np.clip(model_downbeat_conf, 0.0, 1.0))
    beats = []
    for index, beat_time in enumerate(beat_times.tolist()):
        position = (index - downbeat_phase) % meter + 1
        bar = max(1, (index - downbeat_phase) // meter + 1)
        is_downbeat = position == 1
        beats.append({
            "time": round(max(0.0, float(beat_time)), 6),
            "beat_index": index,
            "bar": int(bar),
            "position_in_bar": int(position),
            "is_downbeat": bool(is_downbeat),
            "bpm_to_next": round(60.0 / float(beat_times[index + 1] - beat_time), 3) if index + 1 < len(beat_times) else None,
        })
    median_bpm = 60.0 / max(median_interval, 1e-8)
    local_bpm = 60.0 / np.maximum(intervals, 1e-8)
    tempo_trend = float(np.corrcoef(np.arange(len(local_bpm)), local_bpm)[0, 1]) if len(local_bpm) >= 8 and local_bpm.std() > 1e-8 else 0.0
    tempo_span = float((np.percentile(local_bpm, 90) - np.percentile(local_bpm, 10)) / max(np.median(local_bpm), 1e-8))
    tempo_change = interval_cv > 0.075 or (abs(tempo_trend) >= 0.70 and tempo_span >= 0.08)
    tempo_change_beat = None
    if len(intervals) >= 10:
        local_bpm = 60.0 / np.maximum(intervals, 1e-8)
        for pivot in range(3, len(local_bpm) - 3):
            before = float(np.median(local_bpm[max(0, pivot - 6) : pivot]))
            after = float(np.median(local_bpm[pivot : min(len(local_bpm), pivot + 6)]))
            if before > 0 and abs(after - before) / before >= 0.09:
                tempo_change_beat = pivot + 1
                break
    onset_quality = float(np.clip(np.mean(onset[beat_frames]), 0.0, 1.0))
    confidence = float(np.clip(0.48 * tempo_conf + 0.32 * onset_quality + 0.20 * downbeat_conf, 0.0, 1.0))
    duration = track.duration
    # Compact waveform for the browser; analysis remains at full decoded resolution.
    bins = min(2400, max(240, len(mono) // 384))
    edges = np.linspace(0, len(mono), bins + 1, dtype=np.int64)
    wave = [round(float(np.max(np.abs(mono[a:b]))) if b > a else 0.0, 4) for a, b in zip(edges[:-1], edges[1:])]
    return {
        "duration": round(duration, 6),
        "sample_rate": track.sample_rate,
        "channels": track.channels,
        "tempo_bpm": round(float(median_bpm), 3),
        "tempo_range_bpm": [round(float(60 / np.percentile(intervals, 90)), 2), round(float(60 / np.percentile(intervals, 10)), 2)],
        "time_signature": [6, 8] if meter in (2, 6) else [meter, 4],
        "beats_per_bar": meter,
        "downbeat_phase": downbeat_phase,
        "downbeat_phase_method": downbeat_phase_method,
        "downbeat_phase_support": round(downbeat_phase_support, 4),
        "tempo_type": "variable" if tempo_change else "constant",
        "tempo_change_beat": tempo_change_beat,
        "confidence": round(confidence, 4),
        "downbeat_confidence": round(downbeat_conf, 4),
        "tempo_confidence": round(tempo_conf, 4),
        "tracker": tracker_name,
        "timing_phase_correction_ms": round(timing_phase_correction * 1000.0, 1),
        "analysis_seconds": round(time.perf_counter() - started, 3),
        "indexing": {"beat_index": "zero-based", "bar": "one-based", "position_in_bar": "one-based", "ranges": "half-open"},
        "meter_evidence": meter_scores,
        "beats": beats,
        "downbeats": [b["time"] for b in beats if b["is_downbeat"]],
        "waveform": wave,
    }

