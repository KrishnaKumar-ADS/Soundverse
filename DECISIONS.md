# Beat Agent decisions

1. **Use a local Python DSP service and a dependency-free browser UI.** SciPy/NumPy, FastAPI, FFmpeg, and SoundFile keep the audio path inspectable and runnable on a laptop. A static UI avoids a second build chain. Revisit if a larger product surface or concurrency is needed.

2. **Use Beat This! on CPU with a deterministic local fallback.** The pretrained model emits beat and downbeat activations; the app derives tempo, meter, indexing, and confidence from measured outputs. A fixed 33 ms correction compensates the early event phase measured on the synthetic reference grid. Regular-meter downbeat phase uses a majority vote when model events agree; compound meter keeps its own phase anchor. The 78 MB `final0` checkpoint downloads once and remains cached. If PyTorch, network access, or the checkpoint is unavailable, spectral-flux autocorrelation plus dynamic programming still runs.

3. **Keep time and indexing explicit.** Beat index is zero-based, bar and position within bar are one-based, beat ranges are half-open, and human bar ranges include both named bars. The assignment mixes examples that could be read differently; exact echoes show the resolved times.

4. **Use pitch-preserving WSOLA for sync, with a phase-vocoder fallback.** FFmpeg `atempo` keeps transients clearer than the original SciPy phase vocoder. A short beat-grid phase calibration aligns the overlap, and only the selected 5–120 second region is stretched. The ratio is still global and does not follow variable-tempo changes; piecewise beat warping remains future work.

5. **Constrain the LLM to typed interpretation.** Groq is the primary structured-output provider, with Gemini as fallback; both are selected through `.env`. The local parser supports common commands without a key. Every provider result goes through the same bounds checks and deterministic renderer. Providers receive command text and compact grid metadata, never raw audio, and cannot return executable code.

6. **Use sample-boundary edits and short edge fades.** Beat times map to frame indices using the measured grid, and short cosine fades reduce discontinuities without crossfading away part of the grid. PCM output uses the detected source subtype when available; lossy inputs are decoded and exported as PCM_24.

7. **Make score recreation self-contained and honest.** Onsets and pitches come from local spectral analysis and harmonic salience. The resulting HTML embeds only JSON and synthesis code and renders offline with `OfflineAudioContext`. This keeps playback reproducible and safe, while accepting limited fidelity on dense/polyphonic sources.

8. **Keep sessions local and ephemeral for the assignment demo.** Uploaded audio is not sent to the model, and current edits live in server memory. This reduces setup, but a restart clears undo/redo and active sessions; a deployed or multi-user build needs persistent per-user state and access control.

9. **Treat evaluation as evidence, not aspiration.** The current public GTZAN run covers 290 clips and scores 0.876 macro beat / 0.716 macro downbeat F-measure at ±70 ms. The supplied synthetic analogues score 1.000 on beat and downbeat F; A1's maximum one-to-one error is 0.148 ms. The broad-set targets remain unmet, and synthetic analogues do not stand in for the missing assignment files. See `evals/RESULTS.md`.

## Assumptions and scope cuts

- The first detected beat anchors beat index zero. The detected meter phase determines downbeat positions from there.
- `repeat twice` means two additional copies; `loop four times` means four total passes before the rest of the track continues.
- “Chop out the boring part” is subjective and triggers a clarification instead of a guessed edit.
- Edited output from lossy formats is WAV PCM_24 because the source has no PCM bit depth to preserve.
- Public deployment, full variable-tempo warping, neural source separation/transcription, and a filmed Loom submission are not part of this local build pass.

