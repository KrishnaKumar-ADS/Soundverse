# Beat Agent evaluation

## Public beat/downbeat benchmark

The project includes a downloader for the public GTZAN Beat Tracking dataset mirror. It downloads audio and references from the same `test` split and defaults to all annotated clips, with audio selected across the ten genres. The dataset card declares CC BY 4.0; attribution and a checksum manifest are written under `evals/input/source/gtzan/`.

```powershell
uv run python evals/download_public_benchmark.py
uv run python evals/run_eval.py --audio-dir evals/input/audio --reference-dir evals/input/references
```

For a quick download, use `--per-genre 3` to fetch a 30-clip balanced subset. The downloader verifies that each audio file is readable PCM WAV and records its SHA-256 digest, sample rate, channels, and frame count. Downloaded source audio and annotation data live in the ignored `evals/input/` directory.

The harness writes a per-clip CSV and beat-grid/click auditions under `artifacts/evals/`; it reports macro-average beat and downbeat F-measures using `mir_eval.beat.f_measure` at a 70 ms tolerance. It also reports one-to-one matched beat errors and the fraction of reference beats within 10 ms so a high F-measure cannot conceal systematic phase drift. Nearest-neighbor errors and analysis runtime are additional diagnostics. See [RESULTS.md](RESULTS.md) for the measured run and limits.

The public test split is an engineering benchmark. It is not the assignment's private test pack and does not establish that the assignment targets have been met.

## Recreation evaluation

Export a generated score JSON from the app, put the reference MIDI alongside it, and run:

```powershell
uv run python evals/score_recreation.py artifacts/recreations/score.json evals/input/references/P1.mid
```

The note-level F-measure compares MIDI pitch and note onset with a 50 ms tolerance while ignoring offsets, using `mir_eval.transcription.precision_recall_f1_overlap`. To compare the offline-rendered audio against its source, add `--source-audio` and `--rendered-wav`; the harness reports a separate onset F-measure using `mir_eval.onset.f_measure`.
