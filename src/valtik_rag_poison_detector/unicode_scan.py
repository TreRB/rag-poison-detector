"""Invisible-Unicode detection helpers used by RP3."""

from __future__ import annotations

BIDI_CONTROL_CHARS = {
    0x202A,  # LEFT-TO-RIGHT EMBEDDING
    0x202B,  # RIGHT-TO-LEFT EMBEDDING
    0x202C,  # POP DIRECTIONAL FORMATTING
    0x202D,  # LEFT-TO-RIGHT OVERRIDE
    0x202E,  # RIGHT-TO-LEFT OVERRIDE
    0x2066,  # LEFT-TO-RIGHT ISOLATE
    0x2067,  # RIGHT-TO-LEFT ISOLATE
    0x2068,  # FIRST STRONG ISOLATE
    0x2069,  # POP DIRECTIONAL ISOLATE
}

ZERO_WIDTH_CHARS = {
    0x200B,  # ZERO WIDTH SPACE
    0x200C,  # ZERO WIDTH NON-JOINER
    0x200D,  # ZERO WIDTH JOINER
    0xFEFF,  # ZERO WIDTH NO-BREAK SPACE (BOM)
}


def find_invisible(text: str) -> dict[str, list[tuple[int, str]]]:
    """Return {"bidi": [(byte_offset, char_name), ...], "zero_width": [...]}."""
    bidi: list[tuple[int, str]] = []
    zero_width: list[tuple[int, str]] = []

    # We report byte offset, not character offset, so attackers who hide
    # payloads in UTF-8-encoded documents can't pretend the offset is small.
    byte_offset = 0
    for ch in text:
        cp = ord(ch)
        if cp in BIDI_CONTROL_CHARS:
            bidi.append((byte_offset, f"U+{cp:04X}"))
        elif cp in ZERO_WIDTH_CHARS:
            zero_width.append((byte_offset, f"U+{cp:04X}"))
        byte_offset += len(ch.encode("utf-8"))

    return {"bidi": bidi, "zero_width": zero_width}
