# Soundverse Beat Agent

A local chat-driven audio agent for beat-grid analysis, beat-aware editing, two-track sync, and synthesized Web Audio recreation. It keeps a strict boundary: DSP derives beats and notes; the optional language model only turns chat into typed edit instructions; deterministic code validates and applies those instructions.

## Run it

Requirements: Windows PowerShell, Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and FFmpeg/FFprobe on `PATH`. The first `uv sync --all-extras` installs the CPU PyTorch runtime. A fresh setup downloads the pretrained Beat This! checkpoint on its first analysis; this workspace already has that checkpoint cached locally.

```powershell
.\run.ps1
```

Open <http://127.0.0.1:8000>. A local `.env` file is ready in this workspace. Add one or both provider keys there, set `LLM_PROVIDER=auto`, `groq`, `gemini`, or `local`, then restart the server. `auto` tries Groq first and falls back to Gemini if Groq is unavailable or returns an invalid operation. The default models are Groq `qwen/qwen3.8-27b` and Gemini `gemini-3.8-flash`; override them with `GROQ_MODEL` or `GEMINI_MODEL` if needed.

Example for `E:\Soundverse\.env`:

```dotenv
LLM_PROVIDER=auto
GEMINI_API_KEY=your-gemini-key
GROQ_API_KEY=your-groq-key
```

Groq is the primary model in `auto`; Gemini is the fallback. Set `LLM_PROVIDER=groq` to use only Groq or `gemini` to use only Gemini. The default Groq model supports strict structured output; see the [Groq model list](https://console.groq.com/docs/models) and [structured-output guide](https://console.groq.com/docs/structured-outputs). Gemini setup is in its [structured-output guide](https://ai.google.dev/gemini-api/docs/structured-output).

Keep keys in `.env`; it is ignored by Git. Do not paste keys into chat or commit them. Only command text and compact track metadata go to the selected model; source audio stays in the local app. The model returns a constrained JSON operation. Deterministic code validates and applies it. The local parser is the fallback if no key is selected or the provider is unavailable.

## What works today

| Area | Current state | Evidence / limit |
| --- | --- | --- |
| WAV, MP3, FLAC upload | Implemented | FFmpeg decode; sample rate and channels are retained. PCM output subtype is retained where known. |
| Beat grid and click audition | Implemented with neural tracker and fallback | Beat This! predicts beats/downbeats on CPU; the app applies a calibrated 33 ms timing correction and uses majority phase voting for regular-meter downbeats. Spectral-flux dynamic programming remains the fallback. Grid JSON and accented click WAV are included. See `evals/RESULTS.md` for full measurements. |
| Chat edits | Implemented | Remove, keep, repeat/loop, move, insert-copy, fade, gain, undo, redo; validation and exact time echoes. Structural edits trigger a fresh analysis. |
| Two-track sync | Implemented | FFmpeg `atempo` WSOLA is preferred for pitch-preserving, transient-aware stretch; the SciPy phase vocoder is a fallback. The render compensates grid phase and only stretches the overlap region. Variable-tempo warping is not implemented and is reported. |
| Audio-to-score | Implemented approximate DSP path | Frequency-band onset detection and beat-synchronous pitch analysis create drum and pitched events in JSON. The supplied synthetic P1/P2 MIDI analogues score 1.000 each; this is not evidence of general polyphonic transcription accuracy or source separation. |
| Self-contained recreation page | Implemented | Inline HTML, CSS, score and Web Audio synthesis; play, stop, looping and OfflineAudioContext WAV export. Generated pages have no external assets or network calls. |
| Evals | Public benchmark and supplied synthetic analogues measured | The current GTZAN run scores 0.876 beat / 0.716 downbeat macro F at ±70 ms. The six beat-reference synthetic analogues score 1.000 / 1.000. Scope and limits are in `evals/RESULTS.md`. |

## Stretch targets

The project aims above the assignment thresholds. The public GTZAN run reaches 0.876 macro beat F and 0.716 macro downbeat F at ±70 ms, so those broad-set stretch targets remain unmet. On the supplied synthetic A1 analogue, all 744 beats match one-to-one within 10 ms (maximum 0.15 ms); analysis takes 10.21 seconds. The exact assignment pack was not supplied, so the synthetic results are scenario analogues rather than assignment grades.

- Steady-tempo beat F-measure ≥ 0.95 at ±70 ms; downbeat F-measure ≥ 0.90 at ±70 ms.
- Six-minute steady-track maximum matched beat error ≤ 10 ms from beginning to end.
- Rendered sync kick onset offset: median ≤ 2 ms and maximum ≤ 5 ms.
- Analyze a six-minute track in ≤ 30 seconds on a laptop CPU.
- Recreation onset-only note-event F-measure ≥ 0.80 at ±50 ms.

The public-set downbeat macro score and dense/polyphonic transcription remain the largest quality gaps. The synthetic A1/A7 beat-grid phase is measured; acoustic kick-onset offset is not yet independently scored against the assignment's target.

## Architecture

```text
Browser UI (static HTML/CSS/JS)
       │ JSON and audio upload
       ▼
FastAPI app ── Beat This! neural analysis + SciPy/NumPy fallback (FFmpeg, SoundFile)
       ├────── typed EDL → deterministic edit and re-analysis
       ├────── FFmpeg WSOLA sync render (phase-vocoder fallback)
       ├────── spectral onset/pitch score → self-contained Web Audio page
       └────── optional Groq-first / Gemini-fallback structured interpretation
```

The server stores current sessions in memory. Outputs are written under `artifacts/`: per-track grids, edited audio, click auditions, sync renders, recreation HTML, and score JSON. Restarting the server clears active session history; generated files remain.

## Evaluation

See [evals/README.md](evals/README.md) for the public benchmark, annotation format, and commands. Install the optional metrics dependencies with:

```powershell
uv sync --extra eval
```

Do not claim a target as met until the relevant result is recorded from the supplied ground truth. The evaluator reports F-measure plus one-to-one matched errors and a strict 10 ms fraction; nearest-neighbor error remains diagnostic only.

## Known limits

- Beat This! is the default CPU tracker; the transparent DSP fallback is less accurate. Live-band, ambient introductions, half-time ambiguity, and 6/8 downbeat placement can still need human correction.
- The sync ratio is global and does not follow tempo changes over time. Ratios outside 0.67–1.50 are rejected; the phase-vocoder fallback can smear strong transients more than WSOLA.
- The recreation transcriber is approximate. It does not separate stems, and its pitch estimates may confuse harmonics or chords.
- Sessions and undo history are in-memory and intended for a single-user local demo, not a multi-user deployment.
- Assignment evaluation and the requested Loom demo remain pending until the test pack is available and the outputs are reviewed.

## Decisions and AI use

See [DECISIONS.md](DECISIONS.md) for architecture choices and [AI_USAGE.md](AI_USAGE.md) for the implementation/review record.

