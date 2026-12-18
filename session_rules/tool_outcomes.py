"""Stored tool-result shapes that say a call did not finish: an interrupt or timeout marker the executor
wrote into the output, a cancelled, interrupted or timed-out status, or an effect the executor recorded
as unknown.

Standard library only.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

# Every executor ends the killed run's ``output`` with a bracketed marker line: "[Command
# interrupted]" (terminal_backends/, exit 130), "[Command interrupted - Modal ...]"
# (managed_modal.py, exit 130), "[execution interrupted ...]" (execute_code: exit 130 from a remote
# sandbox, exit -1 from the local session kernel).
_INTERRUPT_MARKER_LINE = re.compile(r"^\[(?:command|execution) interrupted\b[^\n]*\]\s*$", re.IGNORECASE)
# agent/tool_executor.py writes a skipped or abandoned call as "[Tool execution cancelled — ...]" and a
# mid-tool KeyboardInterrupt as a JSON envelope with ``status`` "cancelled"; execute_code
# (code_execution_tool.py, code_kernel.py) writes "interrupted" and "timeout" in the same field.
_CANCELLED_LINE_PREFIX = "[Tool execution cancelled"
_UNFINISHED_STATUSES = frozenset({"cancelled", "interrupted", "timeout"})
# A terminal run killed by its own deadline ends on "[Command timed out after Ns]"
# (terminal_backends/, exit 124); the other terminal timeout paths and timeout(1) also exit 124.
_TIMEOUT_MARKER_LINE = re.compile(r"^\[command timed out after\b[^\n]*\]\s*$", re.IGNORECASE)
_TIMEOUT_EXIT_CODE = 124
_DECODER = json.JSONDecoder()
# tools/results.py writes a spilled result as "<persisted-output>", a header, then "Preview (first N
# chars):" and the preview, which opens with either the JSON kept verbatim or a "<tool-result-metadata>"
# block holding the envelope's scalar keys.
_PERSISTED_OUTPUT_TAG = "<persisted-output>"
_SPILL_PREVIEW_LINE = re.compile(r"^Preview \(first \d+ chars\):\n", re.MULTILINE)
_SPILL_METADATA_TAG = "<tool-result-metadata>\n"


def is_interrupted_tool_result(content: Any) -> bool:
    """True only when the result has the executor's interrupt SHAPE: the marker is the last
    line of the output (JSON envelope with a non-zero exit code, or a bare text result). A
    marker quoted inside successful output — a grep hit, a doc example — is ordinary data;
    this runs on every live request, so a false positive rewrites real tool output."""
    if not isinstance(content, str):
        return False
    output = content
    if content.lstrip().startswith("{"):
        try:
            envelope = json.loads(content)
        except ValueError:
            return False
        if not isinstance(envelope, dict) or envelope.get("exit_code") in (0, None):
            return False
        output = envelope.get("output")
        if not isinstance(output, str):
            return False
    last_line = output.rstrip().rsplit("\n", 1)[-1]
    return _INTERRUPT_MARKER_LINE.match(last_line) is not None


def _leading_envelope(text: str) -> dict | None:
    """The JSON object *text* opens with, also when the executor appended text after it (subdirectory
    hints, a guardrail notice) or its writer spread it over several lines."""
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return None
    try:
        envelope, _ = _DECODER.raw_decode(stripped)
    except ValueError:
        return None
    return envelope if isinstance(envelope, dict) else None


def _is_marker_line(line: str) -> bool:
    return (line.startswith(_CANCELLED_LINE_PREFIX) or _INTERRUPT_MARKER_LINE.match(line) is not None
            or _TIMEOUT_MARKER_LINE.match(line) is not None)


def _is_unfinished_envelope(envelope: Mapping[str, Any]) -> bool:
    status, exit_code, output = envelope.get("status"), envelope.get("exit_code"), envelope.get("output")
    if (isinstance(status, str) and status in _UNFINISHED_STATUSES) or exit_code == _TIMEOUT_EXIT_CODE:
        return True
    if exit_code in (0, None) or not isinstance(output, str):
        return False
    return _is_marker_line(output.rstrip().rsplit("\n", 1)[-1].strip())


def _is_unfinished_spill(text: str) -> bool:
    """True when a spilled-result preview opens with an envelope that is unfinished or cut short. The
    preview is cut to a fixed size, so a JSON result kept verbatim or a metadata block longer than the
    preview loses its closing brace, and the status or exit code it held cannot be read."""
    tag = text.find(_PERSISTED_OUTPUT_TAG)
    preview = _SPILL_PREVIEW_LINE.search(text, tag) if tag >= 0 else None
    if preview is None:
        return False
    body = text[preview.end():]
    if body.startswith(_SPILL_METADATA_TAG):
        body = body[len(_SPILL_METADATA_TAG):]
    elif not body.startswith("{"):
        return False
    envelope = _leading_envelope(body)
    return envelope is None or _is_unfinished_envelope(envelope)


def _is_unfinished_text(text: str) -> bool:
    envelope = _leading_envelope(text)
    if (envelope is not None and _is_unfinished_envelope(envelope)) or _is_unfinished_spill(text):
        return True
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        start, offset = offset, offset + len(raw_line)
        line = raw_line.strip()
        if _is_marker_line(line):
            return True
        # A spilled result keeps the envelope's status and exit code in an indented metadata block whose
        # "{" stands on its own line, so that object is decoded from the text onward, not from the line.
        envelope = _leading_envelope(text[start:] if line == "{" else line)
        if envelope is not None and _is_unfinished_envelope(envelope):
            return True
    return False


def is_unfinished_tool_result(message: Mapping[str, Any]) -> bool:
    """True when a stored ``tool`` row does not prove its call finished.

    The result may open with a JSON envelope the executor appended text to, so the leading object is
    read on its own. Lines are also scanned one by one, so a marker or envelope inside an untrusted-data
    wrapper or a spilled-result preview still counts, and so does a spilled preview whose leading
    envelope is cut short. A tool output that quotes such a line also
    counts: callers use this to refuse, so a false positive costs a pause, never a repeated action."""
    if message.get("effect_disposition") == "unknown":
        return True
    content = message.get("content")
    if isinstance(content, str):
        texts = [content]
    elif isinstance(content, list):
        texts = [part.get("text") for part in content if isinstance(part, Mapping) and part.get("type") == "text"]
    else:
        texts = []
    return any(_is_unfinished_text(text) for text in texts if isinstance(text, str))
