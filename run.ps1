$ErrorActionPreference = "Stop"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required. Install it from https://docs.astral.sh/uv/ and rerun .\run.ps1."
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -or -not (Get-Command ffprobe -ErrorAction SilentlyContinue)) {
    throw "FFmpeg and FFprobe must be on PATH to decode audio. Install FFmpeg and rerun .\run.ps1."
}

uv sync --all-extras
if ($LASTEXITCODE -ne 0) { throw "Dependency setup failed with exit code $LASTEXITCODE." }
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
