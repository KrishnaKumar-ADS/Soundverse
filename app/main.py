from __future__ import annotations

import copy
import importlib.util
import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .analysis import analyze_audio
from .audio import AudioBuffer, AudioLoadError, click_track, load_audio, wav_bytes
from .edits import EditError, apply_operation
from .llm import interpret_edit, llm_status
from .recreation import build_playable_html, transcribe_excerpt
from .sync import render_sync


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
load_dotenv(ROOT / ".env")


@dataclass
class TrackSession:
    track_id: str
    name: str
    audio: AudioBuffer
    grid: dict
    undo_stack: list[tuple[AudioBuffer, dict]] = field(default_factory=list)
    redo_stack: list[tuple[AudioBuffer, dict]] = field(default_factory=list)
    score: dict | None = None
    html_path: str | None = None


TRACKS: dict[str, TrackSession] = {}
SYNC_FILES: dict[str, Path] = {}
RECREATION_FILES: dict[str, Path] = {}


class EditRequest(BaseModel):
    message: str = Field(min_length=1, max_length=600)


class SyncRequest(BaseModel):
    master_track_id: str
    partner_track_id: str
    start_bar: int = Field(default=1, ge=1)
    seconds: float = Field(default=60.0, ge=5.0, le=120.0)


class RecreateRequest(BaseModel):
    bars: int = Field(default=4, ge=2, le=16)


app = FastAPI(title="Soundverse Beat Agent", version="0.1.0")
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")


def _require_track(track_id: str) -> TrackSession:
    session = TRACKS.get(track_id)
    if not session:
        raise HTTPException(status_code=404, detail="Track session not found. Upload the audio again.")
    return session


def _persist_track(session: TrackSession) -> None:
    folder = ARTIFACTS / "tracks" / session.track_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "beat-grid.json").write_text(json.dumps(session.grid, indent=2), encoding="utf-8")
    (folder / "edited-audio.wav").write_bytes(wav_bytes(session.audio.samples, session.audio.sample_rate, session.audio.subtype))
    click = click_track(session.audio.samples, session.audio.sample_rate, session.grid["beats"], session.audio.duration)
    (folder / "click-audition.wav").write_bytes(wav_bytes(click, session.audio.sample_rate, session.audio.subtype))


def _public_track(session: TrackSession) -> dict:
    return {
        "track_id": session.track_id,
        "name": session.name,
        "duration": session.audio.duration,
        "sample_rate": session.audio.sample_rate,
        "channels": session.audio.channels,
        "codec": session.audio.codec,
        "export_subtype": session.audio.subtype,
        "grid": session.grid,
        "audio_url": f"/api/tracks/{session.track_id}/audio.wav",
        "click_url": f"/api/tracks/{session.track_id}/click.wav",
        "grid_url": f"/api/tracks/{session.track_id}/grid.json",
        "undo_available": bool(session.undo_stack),
        "redo_available": bool(session.redo_stack),
        "recreation_ready": session.score is not None,
    }


def _copy_state(session: TrackSession) -> tuple[AudioBuffer, dict]:
    audio = AudioBuffer(session.audio.samples.copy(), session.audio.sample_rate, session.audio.subtype, session.audio.codec, session.audio.filename)
    return audio, copy.deepcopy(session.grid)


def _format_time(seconds: float) -> str:
    whole = max(0, int(seconds))
    return f"{whole // 60:02d}:{whole % 60:02d}.{int((seconds % 1) * 1000):03d}"


def _operation_echo(operation: dict, info: dict, grid: dict) -> str:
    kind = operation["kind"]
    if kind == "gain":
        if operation.get("start_beat") is None or operation.get("end_beat") is None:
            return f"Change the whole track gain by {float(operation['decibels']):+g} dB."
    start_beat, end_beat = operation.get("start_beat"), operation.get("end_beat")
    if start_beat is None or end_beat is None:
        return kind.capitalize()
    start_s, end_s = info["start_seconds"], info["end_seconds"]
    range_text = f"beats [{start_beat}, {end_beat})"
    if operation.get("unit") == "bar":
        range_text += f" (bar range {operation.get('requested_start')}–{operation.get('requested_end')})"
    if kind == "gain":
        return f"Change gain by {float(operation['decibels']):+g} dB on {range_text}, {_format_time(start_s)}–{_format_time(end_s)} ({start_s:.3f}–{end_s:.3f} s)."
    phrase = {
        "remove": "Remove",
        "keep": "Keep only",
        "repeat": "Repeat",
        "fade": "Fade",
        "move": "Move",
        "insert": "Insert a copy of",
    }.get(kind, kind.capitalize())
    if kind == "repeat":
        phrase = f"Repeat {int(operation.get('count', 1))} additional time(s):"
    if kind == "fade":
        phrase = f"Fade {operation.get('direction', 'out')}"
    times = f"{_format_time(start_s)}–{_format_time(end_s)} ({start_s:.3f}–{end_s:.3f} s)"
    if kind in {"move", "insert"}:
        return f"{phrase} {range_text}, {times}; destination beat {operation.get('destination_beat')} (beat time mapped from the current grid)."
    return f"{phrase} {range_text}, {times}."


def _resolve_local_result(result: dict, grid: dict) -> dict:
    operation = dict(result)
    if operation.get("kind") == "clarify":
        return operation
    if operation.get("kind") in {"undo", "redo"}:
        return operation
    if operation.get("kind") == "gain":
        operation["decibels"] = float(operation.get("decibels", 0.0))
        if operation.get("start_beat") is not None and operation.get("end_beat") is not None:
            operation["start_beat"] = int(operation["start_beat"])
            operation["end_beat"] = int(operation["end_beat"])
        return operation
    # LLM and local parsing both return typed units; guard all interpreted output at this boundary.
    if operation.get("start_beat") is None or operation.get("end_beat") is None:
        raise EditError("The interpretation did not identify a complete beat range. Please clarify the range.")
    operation["start_beat"] = int(operation["start_beat"])
    operation["end_beat"] = int(operation["end_beat"])
    if operation.get("destination_beat") is not None:
        operation["destination_beat"] = int(operation["destination_beat"])
    return operation


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status() -> dict:
    return {"name": "Soundverse Beat Agent", "version": app.version, "tracks_loaded": len(TRACKS), **llm_status(), "neural_tracker_installed": importlib.util.find_spec("beat_this") is not None}


@app.post("/api/tracks")
def upload_track(file: UploadFile = File(...)) -> dict:
    try:
        payload = file.file.read(512 * 1024 * 1024 + 1)
        audio = load_audio(payload, file.filename or "audio.wav")
        grid = analyze_audio(audio)
    except (AudioLoadError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    track_id = uuid.uuid4().hex[:12]
    session = TrackSession(track_id, audio.filename, audio, grid)
    TRACKS[track_id] = session
    _persist_track(session)
    return _public_track(session)


@app.get("/api/tracks/{track_id}")
def get_track(track_id: str) -> dict:
    return _public_track(_require_track(track_id))


@app.get("/api/tracks/{track_id}/audio.wav")
def get_audio(track_id: str) -> Response:
    session = _require_track(track_id)
    return Response(wav_bytes(session.audio.samples, session.audio.sample_rate, session.audio.subtype), media_type="audio/wav", headers={"Content-Disposition": f'inline; filename="{session.track_id}-edited.wav"'})


@app.get("/api/tracks/{track_id}/click.wav")
def get_click(track_id: str) -> Response:
    session = _require_track(track_id)
    data = click_track(session.audio.samples, session.audio.sample_rate, session.grid["beats"], session.audio.duration)
    return Response(wav_bytes(data, session.audio.sample_rate, session.audio.subtype), media_type="audio/wav", headers={"Content-Disposition": f'attachment; filename="{session.track_id}-click.wav"'})


@app.get("/api/tracks/{track_id}/grid.json")
def get_grid(track_id: str) -> Response:
    session = _require_track(track_id)
    return JSONResponse(session.grid, headers={"Content-Disposition": f'attachment; filename="{session.track_id}-beat-grid.json"'})


@app.post("/api/tracks/{track_id}/edit")
def edit_track(track_id: str, body: EditRequest) -> dict:
    session = _require_track(track_id)
    operation, source = interpret_edit(body.message, session.grid)
    operation = _resolve_local_result(operation, session.grid)
    if operation.get("kind") == "clarify":
        return {"ok": False, "needs_clarification": True, "message": operation.get("clarification"), "track": _public_track(session), "operation": operation, "interpreter": source}
    if operation["kind"] == "undo":
        if not session.undo_stack:
            return {"ok": False, "message": "There is no edit to undo.", "track": _public_track(session), "interpreter": source}
        session.redo_stack.append(_copy_state(session))
        session.audio, session.grid = session.undo_stack.pop()
        session.score = None
        _persist_track(session)
        return {"ok": True, "message": "Undid the previous turn.", "track": _public_track(session), "operation": operation, "interpreter": source}
    if operation["kind"] == "redo":
        if not session.redo_stack:
            return {"ok": False, "message": "There is no edit to redo.", "track": _public_track(session), "interpreter": source}
        session.undo_stack.append(_copy_state(session))
        session.audio, session.grid = session.redo_stack.pop()
        session.score = None
        _persist_track(session)
        return {"ok": True, "message": "Redid the previous turn.", "track": _public_track(session), "operation": operation, "interpreter": source}
    try:
        edited_audio, info = apply_operation(session.audio, session.grid, operation)
        structural = operation["kind"] in {"remove", "keep", "repeat", "move", "insert"}
        edited_grid = analyze_audio(edited_audio) if structural else session.grid
        edited_grid["duration"] = round(edited_audio.duration, 6)
    except (EditError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    session.undo_stack.append(_copy_state(session))
    session.undo_stack = session.undo_stack[-8:]
    session.redo_stack.clear()
    session.audio, session.grid = edited_audio, edited_grid
    session.score = None
    _persist_track(session)
    echo = _operation_echo(operation, info, edited_grid)
    return {"ok": True, "message": echo, "track": _public_track(session), "operation": operation, "interpreter": source, "render": info}


@app.post("/api/sync")
def sync_tracks(body: SyncRequest) -> dict:
    master = _require_track(body.master_track_id)
    partner = _require_track(body.partner_track_id)
    if master.track_id == partner.track_id:
        raise HTTPException(status_code=422, detail="Choose two different tracks to sync.")
    try:
        wav, metadata = render_sync(master.audio, master.grid, partner.audio, partner.grid, body.start_bar, body.seconds)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    file_id = uuid.uuid4().hex[:12]
    path = ARTIFACTS / f"sync-{file_id}.wav"
    path.write_bytes(wav)
    SYNC_FILES[file_id] = path
    return {"metadata": metadata, "audio_url": f"/api/sync/{file_id}.wav", "download_url": f"/api/sync/{file_id}.wav"}


@app.get("/api/sync/{file_id}.wav")
def download_sync(file_id: str) -> FileResponse:
    path = SYNC_FILES.get(file_id)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="Sync render not found.")
    return FileResponse(path, media_type="audio/wav", filename="beat-agent-sync.wav")


@app.post("/api/tracks/{track_id}/recreate")
def recreate(track_id: str, body: RecreateRequest) -> dict:
    session = _require_track(track_id)
    try:
        score = transcribe_excerpt(session.audio, session.grid, body.bars)
        html = build_playable_html(score)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    session.score = score
    file_id = uuid.uuid4().hex[:12]
    folder = ARTIFACTS / "recreations"
    folder.mkdir(parents=True, exist_ok=True)
    html_path = folder / f"{session.track_id}-{file_id}.html"
    score_path = folder / f"{session.track_id}-{file_id}-score.json"
    html_path.write_text(html, encoding="utf-8")
    score_path.write_text(json.dumps(score, indent=2), encoding="utf-8")
    session.html_path = str(html_path)
    RECREATION_FILES[file_id] = html_path
    return {"score": score, "html_url": f"/api/recreations/{file_id}.html", "score_url": f"/api/recreations/{file_id}-score.json", "track": _public_track(session)}


@app.get("/api/recreations/{file_id}.html")
def download_recreation(file_id: str) -> FileResponse:
    path = RECREATION_FILES.get(file_id)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="Playable recreation not found.")
    return FileResponse(path, media_type="text/html", filename="beat-agent-recreation.html")


@app.get("/api/recreations/{file_id}-score.json")
def download_score(file_id: str) -> Response:
    path = RECREATION_FILES.get(file_id)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="Recreation score not found.")
    score_path = path.with_name(path.stem + "-score.json")
    if not score_path.exists():
        raise HTTPException(status_code=404, detail="Recreation score not found.")
    return FileResponse(score_path, media_type="application/json", filename="beat-agent-score.json")


@app.post("/api/tracks/{track_id}/recreation-chat")
def recreation_chat(track_id: str, body: EditRequest) -> dict:
    session = _require_track(track_id)
    if session.score is None:
        raise HTTPException(status_code=409, detail="Create a recreation first, then send a chat change.")
    text = body.message.lower()
    score = copy.deepcopy(session.score)
    if "drum" in text and ("mute" in text or "silence" in text):
        for part in score["tracks"]:
            if part["type"] == "drums":
                part["volume"] = 0.0
        message = "Muted the drum tracks in the synthesized score."
    elif "drum" in text and ("unmute" in text or "restore" in text):
        for part in score["tracks"]:
            if part["type"] == "drums":
                part["volume"] = 0.78 if part["name"] != "Hi-hat" else 0.42
        message = "Restored the drum track levels."
    elif "bass" in text and "bright" in text:
        for part in score["tracks"]:
            if part["type"] == "bass":
                part["brightness"] = 1.8
        message = "Raised the bass filter brightness."
    else:
        tempo = re.search(r"\b(?:play|set|make)\b.*?\b(\d{2,3})\s*bpm\b|\bplay it at\s+(\d{2,3})\b", text)
        if not tempo:
            return {"ok": False, "message": "Try “mute the drums”, “make the bass brighter”, or “play it at 140”."}
        bpm = float(tempo.group(1) or tempo.group(2))
        if not 40 <= bpm <= 220:
            raise HTTPException(status_code=422, detail="Recreation tempo must be between 40 and 220 BPM.")
        old_bpm = float(score["tempo_bpm"])
        time_scale = old_bpm / bpm
        score["tempo_bpm"] = bpm
        score["duration_seconds"] = round(float(score["duration_seconds"]) * time_scale, 6)
        for part in score["tracks"]:
            for event in part["events"]:
                event["start_seconds"] = round(float(event["start_seconds"]) * time_scale, 6)
                event["duration_seconds"] = round(float(event["duration_seconds"]) * time_scale, 6)
        message = f"Set the synthesized score to {bpm:g} BPM."
    session.score = score
    html = build_playable_html(score)
    file_id = uuid.uuid4().hex[:12]
    folder = ARTIFACTS / "recreations"
    folder.mkdir(parents=True, exist_ok=True)
    html_path = folder / f"{session.track_id}-{file_id}.html"
    html_path.write_text(html, encoding="utf-8")
    (folder / f"{session.track_id}-{file_id}-score.json").write_text(json.dumps(score, indent=2), encoding="utf-8")
    session.html_path = str(html_path)
    RECREATION_FILES[file_id] = html_path
    return {"ok": True, "message": message, "score": score, "html_url": f"/api/recreations/{file_id}.html", "score_url": f"/api/recreations/{file_id}-score.json"}


@app.get("/api/artifacts")
def list_artifacts() -> dict:
    return {"files": [str(path.relative_to(ROOT)).replace("\\", "/") for path in ARTIFACTS.rglob("*") if path.is_file()]}

