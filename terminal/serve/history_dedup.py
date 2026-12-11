"""serve/history_dedup.py - collapse consecutive repeated chat history units.

Identical consecutive history carries no information beyond its count, but
a non-thinking model reads a long run of the same tool call + result as a
pattern to continue (observed in production on the sister MBufo engine:
one identical bash call and result repeated 2134 times consecutively).
Collapsing each run to its first unit, with a count note appended to that
unit, removes the attractor while keeping tool call/result pairing intact.
Only CONSECUTIVE repeats collapse (including a verbatim two-step A-B-A-B
cycle); the same call at distant points may be legitimate. Signatures
ignore per-call ids, argument key order, description labels, and trailing
whitespace. System and developer turns and image-bearing messages are
never collapsed. A run reaching the end of the history keeps its last
unit/cycle so generation framing is unchanged. Disable with
STRATA_DEDUP_REPEATED_HISTORY=0.
"""

from __future__ import annotations

import json
import os

ENV = "STRATA_DEDUP_REPEATED_HISTORY"
NOTE = ("\n[Repeated consecutively {n} more time(s) in the original history; "
        "the duplicates were omitted by the server to break a repetition loop.]")

_VOLATILE_KEYS = {"id", "tool_call_id", "call_id"}
_TRIM_KEYS = {"content", "reasoning_content", "thought", "text", "thinking"}


def enabled() -> bool:
    value = os.environ.get(ENV)
    return value is None or value.strip().lower() not in ("0", "off", "false", "no")


def _clean(x, key=None, strip_desc=False):
    if isinstance(x, dict):
        out = {}
        for k in sorted(x.keys()):
            if k.startswith("_") or k in _VOLATILE_KEYS:
                continue
            if strip_desc and k == "description":
                continue
            if k == "arguments":
                out[k] = _clean_arguments(x[k])
            else:
                out[k] = _clean(x[k], k, False)
        return out
    if isinstance(x, list):
        return [_clean(v, key, False) for v in x]
    if isinstance(x, str):
        if key in _TRIM_KEYS:
            return x.rstrip(" \t\r\n")
        return x
    return x


def _clean_arguments(args):
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return args
    cleaned = _clean(args, None, True)
    return json.dumps(cleaned, sort_keys=True, ensure_ascii=False)


def _signature(message) -> str:
    cleaned = _clean(message)
    if isinstance(cleaned, dict) and isinstance(cleaned.get("tool_calls"), list):
        cleaned["tool_calls"] = sorted(
            cleaned["tool_calls"],
            key=lambda c: json.dumps(c, sort_keys=True, ensure_ascii=False))
    return json.dumps(cleaned, sort_keys=True, ensure_ascii=False)


def _has_image(message) -> bool:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and str(part.get("type", "")).startswith("image"):
                return True
    return False


def _units(messages):
    units = []
    i = 0
    while i < len(messages):
        end = i + 1
        first = messages[i]
        if isinstance(first, dict) and first.get("role") == "assistant" and first.get("tool_calls"):
            while (end < len(messages) and isinstance(messages[end], dict)
                   and messages[end].get("role") == "tool"):
                end += 1
        collapsible = (
            isinstance(first, dict)
            and first.get("role") not in ("system", "developer")
            and not any(_has_image(messages[j]) for j in range(i, end)))
        signature = "\x1f".join(
            _signature(messages[j]) if isinstance(messages[j], dict) else repr(messages[j])
            for j in range(i, end))
        units.append((i, end, signature, collapsible))
        i = end
    return units


def collapse(messages):
    """Return a copy of `messages` with consecutive repeated units collapsed.

    The caller's list and dicts are never mutated (the noted kept message
    is a shallow copy). Returns the original list object when nothing
    collapses or the feature is disabled.
    """
    if not enabled() or len(messages) < 2:
        return messages
    units = _units(messages)
    keep = [True] * len(units)
    overrides = {}

    def append_note(unit_idx, removed):
        last = units[unit_idx][1] - 1
        msg = dict(messages[last])
        note = NOTE.format(n=removed)
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = content + note
        elif isinstance(content, list):
            msg["content"] = [*content, {"type": "text", "text": note.lstrip("\n")}]
        else:
            msg["content"] = note.lstrip("\n")
        overrides[last] = msg

    i = 0
    while i < len(units):
        if not units[i][3]:
            i += 1
            continue
        # Period 1: the same unit back to back.
        j = i + 1
        while j < len(units) and units[j][3] and units[j][2] == units[i][2]:
            j += 1
        if j - i >= 2:
            at_end = j == len(units)
            removed = (j - i - 2) if at_end else (j - i - 1)
            if removed > 0:
                for u in range(i + 1, j):
                    if at_end and u == j - 1:
                        continue
                    keep[u] = False
                append_note(i, removed)
            i = j
            continue
        # Period 2: two distinct units alternating verbatim (A B A B ...).
        # Requires at least two complete cycles; a lone A B A is preserved.
        if (i + 3 < len(units) and units[i + 1][3] and units[i + 2][3]
                and units[i + 3][3] and units[i][2] != units[i + 1][2]
                and units[i + 2][2] == units[i][2]
                and units[i + 3][2] == units[i + 1][2]):
            cycle_end = i + 4
            while (cycle_end + 1 < len(units) and units[cycle_end][3]
                   and units[cycle_end + 1][3]
                   and units[cycle_end][2] == units[i][2]
                   and units[cycle_end + 1][2] == units[i + 1][2]):
                cycle_end += 2
            partial = (cycle_end < len(units) and units[cycle_end][3]
                       and units[cycle_end][2] == units[i][2])
            segment_end = cycle_end + (1 if partial else 0)
            at_end = segment_end == len(units)
            cycles = (segment_end - i) // 2
            keep_from = segment_end
            if at_end and cycles >= 2:
                keep_from = segment_end - (1 if partial else 2)
            elif partial:
                keep_from = segment_end - 1
            removed_cycles = cycles - 1 - (1 if (at_end and cycles >= 2) else 0)
            if removed_cycles > 0:
                for u in range(i + 2, keep_from):
                    keep[u] = False
                append_note(i + 1, removed_cycles)
            i = segment_end
            continue
        i += 1

    if all(keep):
        return messages
    out = []
    for u, (begin, end, _sig, _col) in enumerate(units):
        if keep[u]:
            out.extend(overrides.get(j, messages[j]) for j in range(begin, end))
    return out
