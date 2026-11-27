from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.analysis import analyze_audio  # noqa: E402
from app.audio import click_track, load_audio, wav_bytes  # noqa: E402


def _f_measure(reference: list[float], estimate: list[float], threshold: float = 0.07) -> float | None:
    if not reference or not estimate:
        return None
    try:
        import mir_eval
    except ImportError as exc:
        raise SystemExit("Install eval dependencies first: uv sync --extra eval") from exc
    return float(mir_eval.beat.f_measure(np.asarray(reference), np.asarray(estimate), f_measure_threshold=threshold))


def _drift(reference: list[float], estimate: list[float]) -> tuple[float | None, float | None]:
    if not reference or not estimate:
        return None, None
    errors = [min(abs(value - target) for target in reference) * 1000 for value in estimate]
    return float(np.median(errors)), float(np.max(errors))


def _matched_errors(reference: list[float], estimate: list[float]) -> np.ndarray:
    """One-to-one event errors; unlike nearest-neighbor drift, no event is reused."""
    if not reference or not estimate:
        return np.asarray([], dtype=np.float64)
    costs = np.abs(np.asarray(reference)[:, None] - np.asarray(estimate)[None, :])
    ref_indexes, estimate_indexes = linear_sum_assignment(costs)
    return costs[ref_indexes, estimate_indexes] * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze supplied clips and score beat grids against JSON annotations.")
    parser.add_argument("--audio-dir", type=Path, required=True, help="Directory of WAV, MP3, or FLAC clips")
    parser.add_argument("--reference-dir", type=Path, required=True, help="Directory containing same-stem JSON annotations")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "evals")
    args = parser.parse_args()
    if not args.audio_dir.is_dir() or not args.reference_dir.is_dir():
        raise SystemExit("Audio and reference directories must both exist.")
    args.audio_dir = args.audio_dir.resolve()
    args.reference_dir = args.reference_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clips = sorted(path for path in args.audio_dir.iterdir() if path.suffix.lower() in {".wav", ".mp3", ".flac"})
    if not clips:
        raise SystemExit(f"No WAV, MP3, or FLAC clips found in {args.audio_dir}.")
    rows: list[dict] = []
    for path in clips:
        ref_path = args.reference_dir / f"{path.stem}.json"
        if not ref_path.exists():
            print(f"SKIP {path.name}: missing {ref_path.name}")
            continue
        reference = json.loads(ref_path.read_text(encoding="utf-8"))
        audio = load_audio(path.read_bytes(), path.name)
        started = time.perf_counter()
        grid = analyze_audio(audio)
        elapsed = time.perf_counter() - started
        estimate = [beat["time"] for beat in grid["beats"]]
        reference_beats = [float(t) for t in reference.get("beats", [])]
        reference_downbeats = [float(t) for t in reference.get("downbeats", [])]
        estimate_downbeats = list(grid["downbeats"])
        beat_f = _f_measure(reference_beats, estimate)
        downbeat_f = _f_measure(reference_downbeats, estimate_downbeats)
        median_drift, max_drift = _drift(reference_beats, estimate)
        matched_errors_ms = _matched_errors(reference_beats, estimate)
        output_grid = args.output_dir / f"{path.stem}-beat-grid.json"
        output_click = args.output_dir / f"{path.stem}-click-audition.wav"
        output_grid.write_text(json.dumps(grid, indent=2), encoding="utf-8")
        clicks = click_track(audio.samples, audio.sample_rate, grid["beats"], audio.duration)
        output_click.write_bytes(wav_bytes(clicks, audio.sample_rate, audio.subtype))
        rows.append({
            "clip": path.name,
            "genre": reference.get("genre", path.stem.split(".")[0]),
            "reference_beats": len(reference_beats),
            "estimated_beats": len(estimate),
            "tempo_bpm": grid["tempo_bpm"],
            "tempo_type": grid["tempo_type"],
            "beat_f_70ms": beat_f,
            "downbeat_f_70ms": downbeat_f,
            "median_nearest_beat_error_ms": median_drift,
            "max_nearest_beat_error_ms": max_drift,
            "one_to_one_matched_beats": int(len(matched_errors_ms)),
            "max_one_to_one_beat_error_ms": float(np.max(matched_errors_ms)) if len(matched_errors_ms) else None,
            "beats_within_10ms": int(np.sum(matched_errors_ms <= 10.0)),
            "reference_fraction_within_10ms": float(np.sum(matched_errors_ms <= 10.0) / len(reference_beats)) if reference_beats else None,
            "analysis_seconds": round(elapsed, 3),
            "grid_json": str(output_grid.relative_to(ROOT)).replace("\\", "/"),
            "click_wav": str(output_click.relative_to(ROOT)).replace("\\", "/"),
        })
        print(f"{path.name}: beat F={beat_f} downbeat F={downbeat_f} analyzed in {elapsed:.2f}s")
    if not rows:
        raise SystemExit("No clips had matching reference JSON files.")
    report = args.output_dir / "results.csv"
    with report.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    beat_scores = [row["beat_f_70ms"] for row in rows if row["beat_f_70ms"] is not None]
    downbeat_scores = [row["downbeat_f_70ms"] for row in rows if row["downbeat_f_70ms"] is not None]
    genre_groups: dict[str, list[dict]] = {}
    for row in rows:
        genre_groups.setdefault(str(row.get("genre", "unknown")), []).append(row)
    summary = {
        "clips": len(rows),
        "reference_fraction_within_10ms": float(sum(row["beats_within_10ms"] for row in rows) / max(sum(row["reference_beats"] for row in rows), 1)),
        "beat_f_70ms_macro_mean": float(np.mean(beat_scores)) if beat_scores else None,
        "downbeat_f_70ms_macro_mean": float(np.mean(downbeat_scores)) if downbeat_scores else None,
        "beat_f_70ms_median": float(np.median(beat_scores)) if beat_scores else None,
        "downbeat_f_70ms_median": float(np.median(downbeat_scores)) if downbeat_scores else None,
        "median_analysis_seconds": float(np.median([row["analysis_seconds"] for row in rows])),
        "mean_analysis_seconds": float(np.mean([row["analysis_seconds"] for row in rows])),
        "evaluation_threshold_ms": 70,
        "strict_timing_threshold_ms": 10,
        "metric": "mir_eval.beat.f_measure; per-clip macro average",
        "by_genre": {
            genre: {
                "clips": len(group),
                "beat_f_70ms_macro_mean": float(np.mean([row["beat_f_70ms"] for row in group if row["beat_f_70ms"] is not None])),
                "downbeat_f_70ms_macro_mean": float(np.mean([row["downbeat_f_70ms"] for row in group if row["downbeat_f_70ms"] is not None])),
            }
            for genre, group in sorted(genre_groups.items())
        },
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Macro beat F={summary['beat_f_70ms_macro_mean']:.3f}, downbeat F={summary['downbeat_f_70ms_macro_mean']:.3f}")
    print(f"Report written to {report}")
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()

