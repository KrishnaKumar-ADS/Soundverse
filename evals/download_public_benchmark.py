from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import time
import urllib.error
import urllib.request
import wave
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
DATASET = "m-a-p/GTZAN"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/main"


def _fetch(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    error: Exception | None = None
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Soundverse-Beat-Agent/0.1"})
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            temporary.replace(destination)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            error = exc
            temporary.unlink(missing_ok=True)
            if attempt < 4:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}: {error}")


def _validate_wav(path: Path) -> tuple[int, int, int]:
    try:
        with wave.open(str(path), "rb") as handle:
            if handle.getcomptype() != "NONE":
                raise ValueError("expected uncompressed PCM WAV")
            return handle.getnchannels(), handle.getframerate(), handle.getnframes()
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"Invalid WAV file {path.name}: {exc}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download annotated clips from the public GTZAN beat tracking test split.")
    parser.add_argument("--split", choices=("test", "train", "val"), default="test")
    parser.add_argument("--per-genre", type=int, default=0, help="0 downloads the complete selected split")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.per_genre < 0 or args.workers < 1:
        raise SystemExit("--per-genre must be nonnegative and --workers must be at least 1.")

    input_root = ROOT / "evals" / "input"
    audio_dir = input_root / "audio"
    reference_dir = input_root / "references"
    source_dir = input_root / "source" / "gtzan"
    source_dir.mkdir(parents=True, exist_ok=True)
    split_name = f"GTZANBeatTracking.{args.split}.jsonl"
    annotation_path = source_dir / split_name
    if not annotation_path.exists():
        _fetch(f"{BASE_URL}/{split_name}", annotation_path)

    rows = [json.loads(line) for line in annotation_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_genre: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        audio_path = row["audio_path"]
        parts = audio_path.replace("\\", "/").split("/")
        if len(parts) < 2 or "beat" not in row.get("label", {}):
            continue
        by_genre[parts[-2]].append(row)
    selected = []
    for genre in sorted(by_genre):
        genre_rows = sorted(by_genre[genre], key=lambda item: item["audio_path"])
        selected.extend(genre_rows[: args.per_genre] if args.per_genre else genre_rows)
    if not selected:
        raise SystemExit(f"No beat-annotated tracks found in {split_name}.")

    audio_dir.mkdir(parents=True, exist_ok=True)
    reference_dir.mkdir(parents=True, exist_ok=True)
    clips: list[dict] = []
    for row in selected:
        dataset_audio_path = row["audio_path"].replace("\\", "/")
        if dataset_audio_path.startswith("data/GTZAN/"):
            dataset_audio_path = dataset_audio_path.removeprefix("data/GTZAN/")
        audio_name = Path(dataset_audio_path).name
        stem = Path(audio_name).stem
        label = row["label"]
        reference = {
            "beats": label["beat"],
            "downbeats": label.get("downbeat", []),
            "time_signature": [4, 4],
            "tempo_bpm": label.get("tempo"),
            "genre": Path(dataset_audio_path).parent.name,
            "dataset": "GTZAN Beat Tracking",
        }
        (reference_dir / f"{stem}.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
        clips.append({
            "audio_path": dataset_audio_path,
            "audio_name": audio_name,
            "audio_url": f"{BASE_URL}/{quote(dataset_audio_path, safe='/.-_')}",
            "reference_name": f"{stem}.json",
            "genre": reference["genre"],
            "beats": len(reference["beats"]),
            "downbeats": len(reference["downbeats"]),
            "duration_seconds": row.get("duration"),
        })

    def download(clip: dict) -> dict:
        path = audio_dir / clip["audio_name"]
        if not path.is_file() or path.stat().st_size == 0:
            _fetch(clip["audio_url"], path)
        channels, sample_rate, frames = _validate_wav(path)
        return {
            **clip,
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "channels": channels,
            "sample_rate": sample_rate,
            "frames": frames,
        }

    downloaded: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, clip): clip for clip in clips}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            downloaded.append(future.result())
            if index == len(clips) or index % 10 == 0:
                print(f"Downloaded and verified audio: {index}/{len(clips)}", flush=True)

    downloaded.sort(key=lambda item: item["audio_name"])
    manifest = {
        "dataset": "GTZAN Beat Tracking",
        "dataset_id": DATASET,
        "license": "CC-BY-4.0 (as declared on the dataset card)",
        "dataset_url": f"https://huggingface.co/datasets/{DATASET}",
        "annotations_url": f"{BASE_URL}/{split_name}",
        "split": args.split,
        "split_tracks": len(rows),
        "downloaded_tracks": len(downloaded),
        "genre_counts": dict(sorted(Counter(item["genre"] for item in downloaded).items())),
        "audio": downloaded,
    }
    (source_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (source_dir / "ATTRIBUTION.txt").write_text(
        "GTZAN Beat Tracking dataset, mirrored by m-a-p/GTZAN on Hugging Face.\n"
        "Dataset card license: Creative Commons Attribution 4.0 International (CC BY 4.0).\n"
        "Dataset: https://huggingface.co/datasets/m-a-p/GTZAN\n"
        "Beat tracker annotations follow the GTZANBeatTracking split JSONL in this folder.\n",
        encoding="utf-8",
    )
    print(f"Ready: {len(downloaded)} clips, {len(manifest['genre_counts'])} genres; manifest: {source_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
