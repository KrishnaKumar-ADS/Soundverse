# AI usage

## Tools used

- Codex was used to inspect the assignment, design the architecture, author the application and documentation, and review the code as it was added.
- No subagents were used. Groq is the primary structured command interpreter, with Gemini as fallback; credentials stay in the local `.env` file. A live Beat Agent edit used the public `country.00030.wav` sample: the chat text and compact beat-grid metadata went to Groq, while audio analysis and editing stayed local. Gemini is configured but has not yet been live-tested as fallback.
- Public annotated audio and references were downloaded for evaluation. The benchmark scores were computed locally; see `evals/RESULTS.md`. The assignment-specific audio/reference pack was not supplied.
- The local app includes the published Beat This! pretrained music-analysis model for beat/downbeat inference; it is not a generative model, and inference runs on the uploaded audio locally.

## Review record

The code was reviewed against the assignment's separation between language interpretation and deterministic audio measurement/rendering. The generated page contains synthesis instructions and score JSON only. The LLM integration accepts text and compact grid metadata and returns a typed JSON operation; the backend still validates range bounds and performs the edit.

## Concrete issues caught during review

1. **OfflineAudioContext output buffer construction.** An initial generated-page draft used `new AudioBuffer(...)`, which is not the right portable construction path for a browser render context. It was changed to `offline.createBuffer(...)` before delivery.
2. **Non-reproducible synthesized noise.** The first drum-noise draft used `Math.random()`, so repeated offline renders could produce different WAV files. It now uses seeded noise tied to the score event.
3. **Unnecessary external font request.** The first main UI stylesheet imported Google Fonts. That request was removed so the local demo works without an external font fetch; the generated recreation page also has no external resources.
4. **Repeat-count ambiguity in the live model response.** Groq once interpreted “repeat beats 16–32 twice” as three extra copies and once asked for clarification. The prompt now includes explicit examples, temperature is fixed at zero, and deterministic count validation enforces two additional copies. The end-to-end UI run then returned the correct Groq operation and timing echo.

## Verification status

The full 290-clip public GTZAN beat-tracking test split was evaluated with Beat This! `final0` on CPU. Results and per-clip measurements are in `evals/RESULTS.md` and `evals/results.csv`. These scores do not validate the missing assignment test pack. No target is claimed as met when its measured result is below threshold.

