from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from urllib.parse import quote


EDIT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "kind": {"type": "string", "enum": ["remove", "keep", "repeat", "fade", "gain", "move", "insert", "undo", "redo", "clarify"]},
        "unit": {"type": "string", "enum": ["beat", "bar"]},
        "start": {"type": ["integer", "null"]},
        "end": {"type": ["integer", "null"]},
        "count": {"type": ["integer", "null"]},
        "destination": {"type": ["integer", "null"]},
        "direction": {"type": ["string", "null"], "enum": ["in", "out", None]},
        "decibels": {"type": ["number", "null"]},
        "clarification": {"type": ["string", "null"]},
    },
    "required": ["kind", "unit", "start", "end", "count", "destination", "direction", "decibels", "clarification"],
}


def _to_beats(unit: str, value: int, beats_per_bar: int) -> int:
    return value if unit == "beat" else (value - 1) * beats_per_bar


def _range_in(text: str, unit: str) -> tuple[int, int] | None:
    word = "beats?" if unit == "beat" else "bars?"
    end_word = r"(?:beats?\s*)?" if unit == "beat" else r"(?:bars?\s*)?"
    match = re.search(rf"\b{word}\s*(\d+)\s*(?:-|–|—|to|through|until)\s*{end_word}(\d+)\b", text, re.I)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _single_in(text: str, unit: str) -> int | None:
    word = "beat" if unit == "beat" else "bar"
    match = re.search(rf"\b{word}\s+(\d+)\b", text, re.I)
    return int(match.group(1)) if match else None


def parse_local(text: str, grid: dict) -> dict:
    raw = text.strip()
    value = raw.lower().replace("’", "'")
    total = len(grid.get("beats", []))
    meter = int(grid.get("beats_per_bar", 4))
    if re.search(r"\bundo\b", value):
        return {"kind": "undo"}
    if re.search(r"\bredo\b", value):
        return {"kind": "redo"}
    if re.search(r"\b(chop out the boring part|boring part|make it more exciting)\b", value):
        return {"kind": "clarify", "clarification": "Which beat or bar range should I change? I can show waveform regions, but I won't guess a cut location."}

    if re.search(r"\b(gain|louder|quieter|volume)\b", value) and not re.search(r"\b(?:beats?|bars?)\b", value):
        gain = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(?:db|decibels?)\b", value)
        if gain:
            return {"kind": "gain", "decibels": float(gain.group(1))}
        if "quieter" in value:
            return {"kind": "gain", "decibels": -3.0}
        if "louder" in value:
            return {"kind": "gain", "decibels": 3.0}
        return {"kind": "clarify", "clarification": "Specify the gain change in decibels, such as “increase gain by 3 dB”."}

    parsed_beats = _range_in(value, "beat")
    parsed_bars = _range_in(value, "bar")
    unit, parsed = ("beat", parsed_beats) if parsed_beats else ("bar", parsed_bars)
    start = end = None
    if parsed:
        start, end = parsed
    else:
        first_last = re.search(r"\b(first|last)\s+(\d+)\s+(bars?|beats?)\b", value)
        if first_last:
            unit = "bar" if first_last.group(3).startswith("bar") else "beat"
            count = int(first_last.group(2))
            if first_last.group(1) == "first":
                start, end = (1, count) if unit == "bar" else (0, count)
            else:
                if unit == "bar":
                    unit = "beat"
                    start, end = max(0, total - count * meter), total
                else:
                    start, end = max(0, total - count), total
        elif unit == "bar" and (single := _single_in(value, "bar")) is not None:
            start, end = single, single
        elif unit == "beat" and (single := _single_in(value, "beat")) is not None:
            start, end = single, single + 1

    if start is None:
        # A change-of-tempo request can be interpreted only when analysis has a clear boundary.
        if "before the tempo change" in value and grid.get("tempo_change_beat") is not None:
            change = int(grid["tempo_change_beat"])
            phase = int(grid.get("downbeat_phase", 0))
            end = change - ((change - phase) % meter)
            start, unit = max(0, end - meter), "beat"
            action_text = "repeat"
        else:
            return {"kind": "clarify", "clarification": "Tell me the beat or bar range to edit. I can remove, keep, repeat, move, fade, or change gain."}
    else:
        action_text = value

    start_beat = _to_beats(unit, int(start), meter)
    end_beat = _to_beats(unit, int(end), meter)
    if unit == "bar":
        # Human bar ranges are inclusive; convert their last bar to a half-open beat boundary.
        end_beat = int(end) * meter
    if "last" in value and unit == "bar" and parsed is None and not ("before the tempo change" in value):
        end_beat = total
    start_beat = max(0, start_beat)
    end_beat = min(total, end_beat)
    if end_beat <= start_beat:
        return {"kind": "clarify", "clarification": "That range is empty or outside the analyzed track. Check the beat/bar numbers and try again."}

    count_match = re.search(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|once|twice|thrice)\s+times?\b|\b(once|twice|thrice)\b", value)
    count = 1
    if count_match:
        raw_count = count_match.group(1) or count_match.group(2)
        count = int(raw_count) if raw_count.isdigit() else {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "once": 1, "twice": 2, "thrice": 3}[raw_count]

    if re.search(r"\bfade\b", value):
        direction = "in" if "fade in" in value else "out"
        if parsed is None and not re.search(r"\b(first|last)\s+\d+\s+(?:bars?|beats?)\b", value):
            return {"kind": "clarify", "clarification": "Specify how many beats or bars the fade should cover."}
        kind = "fade"
    elif re.search(r"\b(repeat|loop)\b", value):
        # “Repeat twice” means two additional copies; “loop four times” means four total passes.
        kind = "repeat"
        if "loop" in value:
            count = max(0, count - 1)
        direction = None
    elif re.search(r"\b(keep only|only keep|keep)\b", value):
        kind, direction = "keep", None
    elif re.search(r"\b(move|insert)\b", value):
        kind, direction = ("move" if "move" in value else "insert"), None
    elif re.search(r"\b(gain|louder|quieter|volume)\b", value):
        gain = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(?:db|decibels?)\b", value)
        if gain:
            db = float(gain.group(1))
        elif "quieter" in value:
            db = -3.0
        elif "louder" in value:
            db = 3.0
        else:
            return {"kind": "clarify", "clarification": "Specify the gain change in decibels, such as “increase gain by 3 dB”."}
        return {"kind": "gain", "decibels": db, "start_beat": start_beat, "end_beat": end_beat}
    elif re.search(r"\b(remove|delete|cut|drop|trim)\b", value):
        kind, direction = "remove", None
    else:
        return {"kind": "clarify", "clarification": "I couldn't identify a supported edit. Try remove, keep, repeat, move, fade, or gain with a beat/bar range."}

    destination = None
    if kind in {"move", "insert"}:
        match = re.search(r"\b(?:to|at|into)\s+(?:beat|bar)\s+(\d+)\b", value)
        if not match:
            return {"kind": "clarify", "clarification": f"Where should I {kind} that range? Give a destination beat or bar."}
        dest_unit = "bar" if re.search(r"\b(?:to|at|into)\s+bar\s+\d+\b", value) else "beat"
        destination = _to_beats(dest_unit, int(match.group(1)), meter)
    return {
        "kind": kind,
        "start_beat": start_beat,
        "end_beat": end_beat,
        "count": count,
        "direction": direction,
        "destination_beat": destination,
        "unit": unit,
        "requested_start": start,
        "requested_end": end,
    }


SYSTEM_INSTRUCTIONS = (
    "Interpret one music-edit request as a typed operation only. Never estimate audio timing or invent beats; "
    "use the supplied analyzed beat count and leave unresolved fields null. Beat ranges are zero-based and "
    "half-open. Human bar range endpoints are inclusive. 'Repeat twice' means two extra copies; 'loop four "
    "times' means four total passes. For example, 'repeat beats 16-32 twice' means kind=repeat, unit=beat, "
    "start=16, end=32, count=2. 'Remove bar 2' means kind=remove, unit=bar, start=2, end=2. Ask for "
    "clarification for subjective or unclear locations. Do not output code."
)


def _provider_keys() -> dict[str, str]:
    return {
        "gemini": os.getenv("GEMINI_API_KEY", "").strip(),
        "groq": os.getenv("GROQ_API_KEY", "").strip(),
    }


def _active_provider() -> str:
    requested = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    keys = _provider_keys()
    if requested == "auto":
        return next((name for name in ("groq", "gemini") if keys[name]), "local")
    if requested in keys and keys[requested]:
        return requested
    return "local"


def _provider_model(provider: str) -> str:
    defaults = {
        "gemini": "gemini-3.8-flash",
        "groq": "qwen/qwen3.8-27b",
    }
    return os.getenv(f"{provider.upper()}_MODEL", defaults.get(provider, "local-parser"))


def llm_status() -> dict:
    keys = _provider_keys()
    provider = _active_provider()
    return {
        "llm_enabled": provider != "local",
        "llm_provider": provider,
        "llm_model": _provider_model(provider),
        "llm_configured_providers": {name: bool(key) for name, key in keys.items()},
    }


def _schema_with_nullable(schema: dict) -> dict:
    """Convert JSON Schema nullable type arrays to portable anyOf branches."""
    if isinstance(schema, dict):
        if isinstance(schema.get("type"), list) and "null" in schema["type"]:
            non_null_types = [value for value in schema["type"] if value != "null"]
            branches = []
            for value in non_null_types:
                branch = {"type": value}
                if "enum" in schema:
                    branch["enum"] = [item for item in schema["enum"] if item is not None]
                branches.append(branch)
            branches.append({"type": "null"})
            return {"anyOf": branches}
        return {key: _schema_with_nullable(value) for key, value in schema.items()}
    if isinstance(schema, list):
        return [_schema_with_nullable(value) for value in schema]
    return schema


def _context(text: str, grid: dict) -> dict:
    return {
        "request": text,
        "track": {
            "duration_seconds": grid.get("duration"),
            "beat_count": len(grid.get("beats", [])),
            "beats_per_bar": grid.get("beats_per_bar", 4),
            "tempo_type": grid.get("tempo_type"),
            "tempo_change_beat": grid.get("tempo_change_beat"),
        },
    }


def _normalize_result(result: dict, grid: dict) -> dict | None:
    if not isinstance(result, dict):
        return None
    kind = result.get("kind")
    if kind == "clarify":
        return {"kind": kind, "clarification": result.get("clarification") or "Which beat or bar range do you mean?"}
    if kind in {"undo", "redo"}:
        return {"kind": kind}
    if kind not in {"remove", "keep", "repeat", "fade", "gain", "move", "insert"}:
        return None
    unit = result.get("unit", "beat")
    if unit not in {"beat", "bar"}:
        return None
    meter = int(grid.get("beats_per_bar", 4))
    total_beats = len(grid.get("beats", []))
    start, end = result.get("start"), result.get("end")
    if kind != "gain" or start is not None or end is not None:
        if start is None or end is None:
            return {"kind": "clarify", "clarification": "Which beat or bar range should I change?"}
    if unit == "bar":
        if start is not None:
            start = (int(start) - 1) * meter
        if end is not None:
            end = int(end) * meter
    if start is not None and end is not None:
        start, end = int(start), int(end)
        if start < 0 or end <= start or end > total_beats:
            return {"kind": "clarify", "clarification": f"Choose a non-empty range inside beats 0–{total_beats}."}
    count = result.get("count")
    if kind == "repeat" and count is None:
        return {"kind": "clarify", "clarification": "How many additional repeats should I make?"}
    if kind == "fade" and result.get("direction") not in {"in", "out"}:
        return {"kind": "clarify", "clarification": "Should the fade be in or out?"}
    if kind == "gain" and result.get("decibels") is None:
        return {"kind": "clarify", "clarification": "Specify the gain change in decibels."}
    if kind in {"move", "insert"} and result.get("destination") is None:
        return {"kind": "clarify", "clarification": f"Where should I {kind} that beat range?"}
    operation = {
        "kind": kind,
        "start_beat": int(start) if start is not None else None,
        "end_beat": int(end) if end is not None else None,
        "count": result.get("count"),
        "destination_beat": result.get("destination"),
        "direction": result.get("direction"),
        "decibels": result.get("decibels"),
        "unit": unit,
    }
    if operation["destination_beat"] is not None and unit == "bar":
        operation["destination_beat"] = (int(operation["destination_beat"]) - 1) * meter
    elif operation["destination_beat"] is not None:
        operation["destination_beat"] = int(operation["destination_beat"])
    return operation


def _interpret_groq(text: str, grid: dict, key: str, model: str) -> dict | None:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": json.dumps(_context(text, grid), ensure_ascii=False)},
        ],
        "temperature": 0,
        "max_completion_tokens": 512,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "beat_edit_operation",
                "strict": True,
                "schema": _schema_with_nullable(EDIT_SCHEMA),
            },
        },
    }
    request = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "SoundverseBeatAgent/0.1"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read())
        content = payload["choices"][0]["message"].get("content")
        return json.loads(content) if content else None
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError):
        return None


def _interpret_gemini(text: str, grid: dict, key: str, model: str) -> dict | None:
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTIONS}]},
        "contents": [{"role": "user", "parts": [{"text": json.dumps(_context(text, grid), ensure_ascii=False)}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": _schema_with_nullable(EDIT_SCHEMA),
            "temperature": 0,
            "maxOutputTokens": 512,
        },
    }
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{quote(model, safe='-_.')}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"x-goog-api-key": key, "Content-Type": "application/json", "User-Agent": "SoundverseBeatAgent/0.1"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read())
        parts = payload["candidates"][0]["content"].get("parts", [])
        content = "".join(part.get("text", "") for part in parts if part.get("text"))
        return json.loads(content) if content else None
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError):
        return None


def interpret_edit(text: str, grid: dict) -> tuple[dict, str]:
    # Keep subjective location requests deterministic: the model may not guess an edit region.
    if re.search(r"\b(boring part|chop out the boring part|make it more exciting|before the tempo change)\b", text, re.I):
        return parse_local(text, grid), "local"
    requested = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    keys = _provider_keys()
    providers = [name for name in ("groq", "gemini") if keys[name]] if requested == "auto" else ([requested] if requested in keys else [])
    for provider in providers:
        key = keys.get(provider)
        if not key:
            continue
        model = _provider_model(provider)
        interpreter = {"gemini": _interpret_gemini, "groq": _interpret_groq}[provider]
        result = interpreter(text, grid, key, model)
        if result:
            normalized = _normalize_result(result, grid)
            if normalized:
                local_operation = parse_local(text, grid)
                if normalized["kind"] == "clarify" and local_operation.get("kind") != "clarify":
                    return local_operation, "local"
                if normalized["kind"] == "repeat":
                    # Keep explicit repeat counts literal: some models read "repeat twice"
                    # as two total passes, while the edit engine counts additional copies.
                    if local_operation.get("kind") == "repeat":
                        normalized["count"] = local_operation["count"]
                return normalized, provider
    return parse_local(text, grid), "local"

