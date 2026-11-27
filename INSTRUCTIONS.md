# Beat Agent — Build Instructions

## Purpose

Build one chat-driven audio agent that can:

1. Analyze an audio track into a tempo-aware beat and downbeat grid, and sync two tracks like a DJ.
2. Apply chat-requested edits on that grid with deterministic, reviewable audio operations.
3. Recreate a short audio excerpt as a self-contained HTML page that plays a synthesized arrangement with the Web Audio API.

The system boundary is deliberate: the language model interprets the user's words and returns typed operations. Signal processing and deterministic code measure audio, calculate timing, validate edits, and render outputs. The model must never invent tempo, beat times, note events, or executable JavaScript.

## Which instructions govern this file

- **Current user request:** build the planned Beat Agent. The original request asked for this file as the build plan; the follow-up authorizes implementation, with extra accuracy goals beyond the assignment targets.
- **Attached assignment PDF:** use its product requirements, evaluation targets, test scenarios, and deliverable checklist as the project brief. Its Loom recording and email submission instructions are for the eventual assignment submission; they do not authorize sending messages or submitting anything in this turn.
- The PDF gives a deadline of October 11 at 1 PM without a year. Since that date is past relative to this plan, confirm the active schedule separately rather than treating it as a current deadline.

## What to build

### 1. Beat analysis and two-track sync

- Accept WAV, MP3, and FLAC audio.
- Analyze tempo, beat locations, downbeats, meter, confidence, and whether tempo is steady or changes over time. Keep the measured grid as structured track state.
- Export a documented JSON grid for each track, plus a click-audition audio file with an accent on downbeats.
- For a master track A and partner B, calculate B's pitch-preserving stretch ratio and alignment offset, then render a 60-second overlap with downbeats aligned.
- Produce a `mir_eval` report against the supplied reference annotations. Report per-clip metrics and failures honestly.

### 2. Chat edits on the beat grid

- Convert each chat turn into a typed edit decision list (EDL): remove, keep, repeat/loop, move/insert, fade, or gain.
- Validate the operation against the current grid and track duration before rendering. Echo the interpretation in beats/bars and seconds; return a clear error or ask for clarification when the request is impossible or underspecified.
- Render edits without audible splice clicks, preserve sample rate and PCM bit depth where the input format supports it, and update the grid and timeline after every edit.
- Support per-turn undo and redo. Show a waveform and beat grid in the player if time permits.

### 3. Audio-to-Web-Audio recreation

- Analyze a 2–16 bar excerpt into a JSON score containing tempo, meter, tracks, and notes/events with start, duration, pitch, and velocity. Derive events from audio analysis or transcription models, not LLM guesses.
- Generate one self-contained HTML file with play, stop, and seamless looping. Use synthesized oscillators, filtered noise, envelopes, FM, or wavetables; include at least drums and one pitched part.
- Keep the original audio out of the generated page and make no network requests. Render the page to WAV in a headless browser for evaluation.
- Compare note onsets with the reference MIDI using `mir_eval` (onset-only, ±50 ms), and report rendered-onset timing against the source. Chat-based sound changes and a per-track mixer are secondary enhancements.

## How to proceed

### Phase 0 — Inspect inputs and make decisions

1. Inventory the repository, runtimes, and audio dependencies. The assignment test pack was not supplied; a public GTZAN beat-tracking test split has since been downloaded and measured. Keep its results separate from assignment-pack claims.
2. Write `DECISIONS.md` with the chosen stack, indexing rules, model/tool choices, scope cuts, assumptions, and trade-offs. Keep secrets in environment variables and provide `.env.example` if any service needs keys.
3. Define the API/data contracts before building the UI: track state, beat grid, EDL operations, score JSON, analysis report, and render metadata.

### Phase 1 — Beat grid and sync foundation

1. Build the audio loading and analysis pipeline. Use the CPU-capable Beat This! tracker, with the spectral-flux dynamic-programming path as a fallback. Measure the runtime and compare each provider on the held-out clips.
2. Serialize every beat with time, index, bar, and position in bar; include downbeats, time signature, confidence, and constant/variable-tempo status.
3. Add click-audition export and two-track time-stretch/alignment rendering. Preserve pitch when stretching.
4. Build the `mir_eval` harness and measure the available public benchmark plus steady house, half-time/fast-hi-hat, live, ambient-intro, tempo-change, and 6/8 examples when references are available. Track drift on the long constant-tempo clip and sync kick offsets. Do not claim an unmeasured target.

### Phase 2 — Deterministic chat editing

1. Implement typed EDL operations and deterministic beat/bar-to-time conversion.
2. Add request validation, exact interpretation echoes, splice-safe rendering, edited-grid regeneration, undo/redo, and graceful responses for ambiguous or out-of-range commands.
3. Run the assignment chat sessions headlessly in order, including the intentionally vague “chop out the boring part” request. The agent should ask for a location or offer a measurable suggestion rather than silently guessing.
4. Add waveform/grid preview if the core editing behavior is stable.

### Phase 3 — Audio-to-score and playable page

1. Start with the shortest drum reference and build a score JSON schema plus event extraction/transcription path.
2. Add a pitched part, then synthesize both parts in a self-contained Web Audio page with loop-safe scheduling.
3. Render the page offline in a headless browser and compare its output to the source/reference MIDI. Add chat controls or a mixer only after the basic score-to-audio path works.

### Phase 4 — Package, document, and demo

1. Provide one command to run the app and evaluations; document setup, architecture, and a truthful works/partial/missing table in `README.md`.
2. Keep per-clip grids, click auditions, edits, sync renders, playable pages, offline renders, and evaluation results under `evals/` as required by the brief.
3. Finish `DECISIONS.md` and `AI_USAGE.md`, including what was reviewed and specific mistakes caught during review.
4. Record the requested demo only after the outputs are reproducible. Show the click audition, sync, edits (including a pushback), and recreation beside its source; state the three largest known problems.

## Initial conventions and ambiguities to resolve

- Store beat indices as zero-based integers, bar numbers as one-based integers, and beat position within a bar as one-based. Use half-open ranges internally (`start` included, `end` excluded); for example, beat range `[16, 32)` contains 16 beats. Echo the exact range and its time bounds before applying an edit.
- Treat “remove bar 5” as the full fifth bar. For phrases that name an inclusive-looking bar range, state the resolved range explicitly in the echo so the user can correct it.
- A request such as “cut beat 0 to beat 8” maps directly to `[0, 8)`. Never shift beat-zero requests to beat one.
- For variable-tempo material, map each beat boundary from the measured grid rather than assuming a single BPM. If the available tracker cannot support a requested edit reliably, report the limitation.
- For an unclear phrase such as “the boring part,” do not infer a cut location from the LLM. Ask the user to identify it or provide evidence-based candidate regions for confirmation.
- For lossy source formats, distinguish preserving decoded sample rate from preserving a PCM bit depth that the source does not have; report the output encoding.

## Acceptance targets from the assignment

- Beat F-measure ≥ 0.90 (±70 ms) on steady-tempo clips.
- Downbeat F-measure ≥ 0.80 (±70 ms).
- On the six-minute constant-tempo clip, every grid beat stays within 10 ms of reference from start to end.
- In the rendered sync, median kick-onset offset ≤ 5 ms and maximum ≤ 15 ms.
- Analyze a six-minute clip in under 60 seconds on a laptop CPU.
- Recreation note-level onset F-measure against reference MIDI uses ±50 ms; report the rendered-onset timing comparison too.

Missing a target is acceptable if the measured result and reason are reported plainly. A feature or metric must not be marked complete without a reproducible artifact or measurement.

## Higher project targets

Aim above the assignment thresholds when evaluated on the supplied reference pack:

- Beat F-measure ≥ 0.95 and downbeat F-measure ≥ 0.90 (both at ±70 ms).
- Every beat on the six-minute steady clip within 5 ms of reference from start to end.
- Sync kick offsets: median ≤ 2 ms and maximum ≤ 5 ms.
- Six-minute analysis in ≤ 30 seconds on a laptop CPU.
- Recreation onset-only note-event F-measure ≥ 0.80 at ±50 ms.

These are stretch goals only. The public GTZAN test split measures 0.847 macro beat F-measure and 0.616 macro downbeat F-measure at ±70 ms across 290 clips; neither stretch target is met. See `evals/RESULTS.md`. The assignment audio and annotations remain unavailable, so assignment-specific scores are pending.

## Scope of this turn

This file began as the build plan and now records the authorized implementation. The application, public benchmark data, measured results, and evaluation harness are in the workspace. Assignment-pack scores and any external submission remain pending until the private test pack and final outputs are available for review.
