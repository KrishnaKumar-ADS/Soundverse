# Beat Agent submission guide

This guide covers the local demo, the Loom recording, the GitHub repository, and the submission email. It follows the assignment's requested demo flow and calls out what this workspace has and has not verified.

## What this project does

Beat Agent is a local, chat-driven audio tool with three jobs:

1. It analyzes audio and reports a beat grid with tempo, meter, beat/downbeat positions, confidence, and click audition.
2. It turns chat commands into typed beat/bar edits such as cut, repeat, fade, move, undo, and redo. Audio editing is deterministic; the language model interprets the command and does not edit samples or receive the raw audio.
3. It estimates a short drum and pitched-note score from audio, then generates a self-contained HTML page that synthesizes and loops that score with the Web Audio API.

The current app is a local demo at `http://127.0.0.1:8000`. The included `beat-agent-synthetic-audio` files are synthetic test analogues. Do not describe them as the employer's original A1–P4 pack. Current evaluation does not cover A2, A3, P3, or P4.

## Start the app

1. Open **PowerShell** and run:

   ```powershell
   Set-Location E:\Soundverse
   .\run.ps1
   ```

2. Keep that terminal open. The script checks for `uv`, FFmpeg, and FFprobe, synchronizes dependencies, then starts Uvicorn on `127.0.0.1:8000`. On first setup, dependency/model downloads can take a while.
3. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser.
4. Check the top status and make one small edit before recording. The chat response should identify the interpreter as Groq AI (or Gemini AI if you explicitly selected Gemini). If it says Local parser, the app is not demonstrating an API-backed edit. The API keys are already configured locally; never open, paste, or record `.env`.
5. When finished, return to the PowerShell window and press **Ctrl+C**.

**Current workspace status:** I started a background instance for you, and its local status reports Groq as the active provider, Gemini configured as fallback, and the neural tracker installed. Open the localhost link directly for now; don't start a second server on port 8000. For a visible terminal during your own recording, stop the current listener first, then run `run.ps1` in a normal PowerShell window:

```powershell
$listener = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($listener) { Stop-Process -Id $listener.OwningProcess }
```

If PowerShell blocks the script, run it for this process only:

```powershell
powershell -ExecutionPolicy Bypass -File E:\Soundverse\run.ps1
```

If the browser cannot connect, check that the terminal still shows Uvicorn running and that it did not report a missing dependency or a port conflict. Do not close the server terminal while recording.

## Prepare the Loom recording

Aim for **8–9 minutes**, staying under the assignment's 10-minute limit. In Loom, select the full screen or browser window, turn on your camera and microphone, and check both previews before recording. Use a quiet room and headphones if available. Close unrelated tabs and notifications. Keep `.env`, API keys, personal files, and account pages off screen.

Open these before starting:

- Browser: `http://127.0.0.1:8000`
- Explorer: `E:\Soundverse\beat-agent-synthetic-audio`
- Editor: `E:\Soundverse\evals\RESULTS.md`
- Keep the source files ready for the short code tour: `app\analysis.py`, `app\llm.py`, `app\edits.py`, `app\sync.py`, and `app\recreation.py`.

Use these audio examples:

- A1 analogue: `syn_house_124.wav`
- A7 analogue: `syn_house_128.wav`
- P2 analogue: `syn_drums_bass_4bar.wav` (drums plus bass)

Say explicitly that these are synthetic analogues, not the original assignment A1–P4 files. The demo folder does not include A2, A3, P3, or P4.

## Suggested screen order and narration

### 0:00–0:40 — Introduce the project

Show the app home page and your camera. You can say:

> “Hi, I’m [your name]. This is Beat Agent, a local audio assistant for beat analysis, beat-grid edits, DJ-style two-track sync, and short audio recreation. Signal processing measures the beats and notes. Groq is the primary chat interpreter, with Gemini available as fallback; deterministic code validates and applies edits. Raw audio stays in the local app.”

### 0:40–2:00 — Analyze and audition the beat grid

1. Upload `syn_house_124.wav` from the app's **Choose files** control.
2. Show the detected tempo, meter, confidence, waveform, beat markers, and downbeat accents.
3. Click **Play** briefly, then **Click audition**. Mention that the grid JSON can be downloaded for inspection.

Suggested narration:

> “This six-minute A1 analogue is analyzed locally. The grid exposes beat numbering, bars, positions, downbeats, confidence, and timing, so edits can be checked against the music instead of guessed from seconds.”

### 2:00–3:40 — Show edits and a clarification

Run these one at a time in the chat and let the result echo remain visible:

1. `Cut beat 16–32 and repeat it twice`
2. `Fade out the last 8 beats`
3. Click **Undo** (or type `undo`) to show history.
4. Ask `Chop out the boring part` to show that an unclear, subjective location prompts for clarification instead of making a silent guess.

You can say:

> “The agent echoes the interpreted beat range and resulting timing. The renderer checks bounds and applies the operation, then structural edits regenerate the beat grid. When I haven't specified a location, it asks instead of choosing one for me.”

### 3:40–4:50 — Sync two tracks

1. Upload `syn_house_128.wav` as the second track.
2. In **Two-track sync**, set A1 as **Master**, A7 as **Partner**, and **Start at bar** to `33`.
3. Click **Align tracks**. Show the tempo ratio, alignment offset, stretch method, and the 60-second render player. Play a few seconds.

Suggested narration:

> “The partner is tempo-stretched with pitch preservation and aligned at the selected master downbeat. This demo reports the stretch ratio and phase offset. The current evaluation measures beat-grid residuals; it has not independently measured acoustic kick-onset offsets, so I don't claim that target is verified.”

### 4:50–6:20 — Recreate a short passage

1. Upload `syn_drums_bass_4bar.wav` if it is not already in the session.
2. Choose it as **Source**, use 4 bars, and click **Create playable page**.
3. Show the score summary and the generated page beside the source preview. Click **Play loop**, then **Stop**. Point out the HTML and score JSON download links; if time permits, click **Render WAV** in the generated page.

Suggested narration:

> “This short P2 analogue produces a drum-and-bass score and a standalone HTML synthesizer. The page contains its score and synthesis code, not the source recording, and it uses the Web Audio API. This is approximate transcription, not source separation.”

### 6:20–8:30 — Code, evaluation, and limits

Show these files briefly, without scrolling through large blocks of code:

- `app\analysis.py`: local beat/downbeat inference and grid metadata.
- `app\llm.py` and `app\edits.py`: structured command interpretation, bounds checking, and deterministic audio edits.
- `app\sync.py`: pitch-preserving tempo stretch and alignment.
- `app\recreation.py`: score estimation and generated page.
- `evals\RESULTS.md`: the measured results and limitations.

Suggested close:

> “On 290 public 30-second clips, the current macro F-measures are 0.876 for beats and 0.716 for downbeats. The synthetic A1 analogue had all 744 reference beats within 10 milliseconds, but synthetic cases are not a substitute for the missing A2, A3, P3, and P4 tests. The main remaining work is improving difficult downbeat tracking, measuring sync against actual kick transients, and validating transcription on independent dense audio.”

Stop before the 10-minute cap. Make sure the recording includes your face, screen, and clear spoken explanation as requested.

## GitHub repository preparation

There is no Git repository in this workspace yet. Create an empty GitHub repository in your account first. A public repository is easiest for reviewers to open; publish only files you are comfortable sharing. Do not include credentials, personal recordings, or files you do not have redistribution rights for.

The workspace `.gitignore` excludes `.env`, `artifacts/`, and `evals/input/`. Keep those protections. Stage the code and submission docs explicitly rather than using `git add .`:

```powershell
Set-Location E:\Soundverse
git init
git add .gitignore .env.example README.md INSTRUCTIONS.md DECISIONS.md AI_USAGE.md guide.md run.ps1 pyproject.toml uv.lock app evals\README.md evals\RESULTS.md evals\results.csv evals\run_eval.py evals\score_recreation.py evals\download_public_benchmark.py beat-agent-synthetic-audio
git status --short
git diff --cached --stat
```

Before committing, confirm `.env` is **not** listed as staged. If it ever appears in `git status --short`, remove it from the staging area with `git restore --staged .env`; do not paste its contents into GitHub, Loom, or email. Check the staged file list and the size/license of the synthetic audio before making a public repo.

Then commit and connect the empty GitHub repo you created:

```powershell
git commit -m "Prepare Beat Agent assignment submission"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPO.git
git push -u origin main
```

Replace the repository URL with the one GitHub gives you. Open the pushed README and `evals/RESULTS.md` in a private browser window to confirm reviewers can access them. `artifacts/` and `evals/input/` are intentionally ignored; the tracked evaluation report records commands, metrics, and limitations. If the evaluator expects downloadable render artifacts, prepare a separate curated archive of the synthetic grids, click files, sync render, score JSON, and HTML pages, then link it from the repository only after checking its contents and size.

## Email submission

After uploading the Loom and verifying the GitHub link, send the message yourself to `sourabh@soundverse.ai` and `career@soundverse.ai`.

**Subject:** Applied AI Engineer Assignment — Beat Agent — [Your Name]

**Message:**

> Hello Sourabh and Soundverse team,
>
> I’m submitting my Applied AI Engineer assignment, Beat Agent.
>
> Loom demo (camera, screen, and narration): [paste Loom link]
>
> GitHub repository: [paste repository link]
>
> The demo covers beat-grid analysis and click audition, beat-aware chat edits and clarification, two-track sync, a self-contained Web Audio recreation, and the implementation/evaluation. The repository README and `evals/RESULTS.md` describe setup, measured results, and known limitations.
>
> Best,  
> [Your name]

Before sending, test both links in a private browser window and make sure the Loom share setting lets the recipients view it.

## Final submission checklist

- [ ] `.\run.ps1` starts the app and `http://127.0.0.1:8000` opens.
- [ ] One API-backed edit works; the chat identifies Groq AI (or Gemini AI if selected).
- [ ] Loom is under 10 minutes and shows camera, screen, and microphone narration.
- [ ] The recording includes click audition, two edits, a clarification/pushback, sync, recreation, and a short code tour.
- [ ] The narration identifies the available audio as synthetic analogues and states the untested cases and measured limits honestly.
- [ ] GitHub repository contains the source, `.env.example`, README, decisions, AI-use record, eval harness, and results; `.env` is absent.
- [ ] Both Loom and GitHub links open for someone who is not signed into your account.
- [ ] Email is addressed to both requested recipients and contains the verified links.
