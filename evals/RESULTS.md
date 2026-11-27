# Beat Agent evaluation results

## Public GTZAN benchmark

| Measure | Current result |
| --- | ---: |
| Annotated clips | 290 |
| Beat F-measure, macro mean | 0.876 |
| Beat F-measure, median | 0.989 |
| Downbeat F-measure, macro mean | 0.716 |
| Downbeat F-measure, median | 0.962 |
| Mean analysis time per 30-second clip | 1.399 s |

F-measures use `mir_eval.beat.f_measure` at a 70 ms tolerance; macro means weight every clip equally. A one-to-one event match across the set places 41.0% of reference beats within 10 ms. The six-minute synthetic A1 analogue is substantially more regular and is reported separately below.

The neural tracker now applies a fixed 33 ms phase correction. For regular-meter grids, downbeat phase uses a majority vote over model downbeat events when at least half agree; compound meter keeps its separate phase anchor. These changes were informed by the synthetic reference checks and evaluated on this public set. The previous implementation measured 0.847 beat / 0.616 downbeat macro F and 2.169 s mean analysis time. The public split has been used during development, so treat these results as an engineering benchmark rather than an untouched blind evaluation.

### By genre

| Genre | Clips | Beat F | Downbeat F |
| --- | ---: | ---: | ---: |
| Blues | 31 | 0.847 | 0.558 |
| Classical | 31 | 0.576 | 0.382 |
| Country | 30 | 0.970 | 0.878 |
| Disco | 29 | 0.976 | 0.973 |
| Hip-hop | 27 | 0.953 | 0.779 |
| Jazz | 27 | 0.860 | 0.655 |
| Metal | 27 | 0.915 | 0.693 |
| Pop | 30 | 0.933 | 0.884 |
| Reggae | 26 | 0.869 | 0.613 |
| Rock | 32 | 0.883 | 0.757 |

The public benchmark shows the remaining broad-set gap: classical, blues, jazz, and reggae still have weak downbeat placement, despite a strong downbeat median. Per-clip grids and click auditions are in `artifacts/evals/gtzan-final/`.

## User-provided synthetic scenario checks

The folder `beat-agent-synthetic-audio/` contains synthetic analogues, not the employer's original audio pack. Beat and downbeat F-measures below use the supplied timestamp references with a 70 ms tolerance. The strict timing column uses a one-to-one assignment between estimated and reference beats.

| Scenario analogue | Tempo | Beat / downbeat F | Max matched beat error | Analysis |
| --- | ---: | ---: | ---: | ---: |
| A1, six-minute house (`syn_house_124.wav`) | 124 BPM | 1.000 / 1.000 | 0.148 ms; 744/744 within 10 ms | 10.21 s |
| A7, house partner (`syn_house_128.wav`) | 127.999 BPM | 1.000 / 1.000 | 3.509 ms; 384/384 within 10 ms | 5.40 s |
| A4, ambient intro (`syn_ambient_then_beat.wav`) | 110 BPM | 1.000 / 1.000 | 7.548 ms | 3.12 s |
| A5, tempo step (`syn_tempo_change.wav`) | 132.512 BPM median | 1.000 / 1.000 | 44.610 ms | 1.49 s |
| A5 stress case, tempo ramp (`syn_tempo_change_ramp.wav`) | 132.512 BPM median | 1.000 / 1.000 | 44.610 ms | 1.53 s |
| A6, 6/8 (`syn_6_8.wav`) | 89.997 dotted-quarter BPM | 1.000 / 1.000 | 18.535 ms | 4.02 s |

The A4 estimate begins at 44.993 s, 7.5 ms before its 45.000 s reference entrance, and contains no earlier intro beats. Step and ramp cases meet the 70 ms F-measure threshold, but their maximum matched errors show that local timing still needs improvement. The ramp is now classified as variable tempo from its consistent BPM trend. The A6 grid reports two DJ beats per 6/8 bar.

## Sync and chat-edit checks

The A1/A7 analogue render uses FFmpeg `atempo` (WSOLA), grid-phase calibration, and a 10-second overlap. Across the first 21 paired beats, the rendered beat-grid residual is 0.011 ms median absolute, 0.022 ms at the 95th percentile, and 2.827 ms maximum. The WAV and render metadata are in `artifacts/evals/synthetic-audio-final/syn_sync_124_128.wav` and `.json`. This measures beat-grid alignment; an acoustic kick-onset offset measurement is still needed before claiming the assignment's stricter rendered-kick target.

The local edit parser recognizes “cut beat 16–32 and repeat it twice” as beats `[16, 32)` with two additional copies. Applying it to a 40-second two-channel fixture produced the expected 72-second output.

## Recreation checks

| Synthetic analogue | Reference notes | Estimated events | Pitch-and-onset F at 50 ms |
| --- | ---: | ---: | ---: |
| P1, `syn_drums_2bar` | 24 | 24 | 1.000 |
| P2, `syn_drums_bass_4bar` | 48 | 48 | 1.000 |

These audio/MIDI pairs were generated together, so their perfect transcription scores are synthetic pipeline checks, not evidence of general real-world transcription quality. The final score JSON and standalone HTML pages are in `artifacts/evals/synthetic-audio-final/`. An earlier generated P2 page successfully exported a WAV through `OfflineAudioContext`; the HTML was regenerated after the phase calibration, so its new audio export still needs a fresh render comparison.

## Data, reproducibility, and limits

- Public dataset: [m-a-p/GTZAN on Hugging Face](https://huggingface.co/datasets/m-a-p/GTZAN), test split; its dataset card declares CC BY 4.0.
- Downloaded annotations: 290 30-second WAV clips across 10 genres, paired with beat/downbeat references. Source manifest, hashes, and attribution: `evals/input/source/gtzan/manifest.json` and `evals/input/source/gtzan/ATTRIBUTION.txt`.
- Public run: `uv run python evals/run_eval.py --audio-dir evals/input/audio --reference-dir evals/input/references --output-dir artifacts/evals/gtzan-final`.
- Synthetic run: `uv run python evals/run_eval.py --audio-dir beat-agent-synthetic-audio --reference-dir tmp/beat-agent-synthetic-audio-refs --output-dir artifacts/evals/synthetic-audio-final`.
- The synthetic folder covers A1, A4–A7, P1, and P2 only. A2, A3, P3, and P4 remain unassessed; the exact employer pack and required Loom walkthrough are also unavailable.
- Public GTZAN results remain below the project's stretch targets of 0.95 beat and 0.90 downbeat macro F. Synthetic results do not replace the missing assignment files.

## Evidence-based assignment score estimate

My final evidence-based estimate is **79/100**, with roughly ±4 points of uncertainty because the exact assignment pack and Loom review are unavailable. This is an engineering estimate against the assignment's weighted categories, not an employer grade:

- Judgment: 21/25
- Correctness and detail: 18/25
- Architecture: 18/20
- Agent quality: 12/15
- Evals: 7/10
- UX and demo: 3/5

The calculation is 21 + 18 + 18 + 12 + 7 + 3 = 79. The strongest evidence is the implemented typed edit/sync/recreation pipeline, the 290-clip public beat benchmark, and the six synthetic beat-grid scenarios, including a six-minute A1 analogue that places all 744 reference beats within 10 ms. Points are withheld for the missing A2/A3/P3/P4 cases and full required chat sessions, public-set macro scores of 0.876 beat / 0.716 downbeat, the lack of an acoustic kick-onset sync measurement, and the absence of a fresh rendered-onset comparison for the regenerated recreation page. The workspace also has no Git repository or Loom walkthrough, both requested submission evidence.
