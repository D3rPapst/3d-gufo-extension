#!/usr/bin/env python3
"""Decode check for the PNG writer: run `gufo3d_trellis2_png_test <dir>`, then
`python -I tools/check_png.py <dir>`. Inflates every caseN.png with Python's zlib, removes
the filter bytes and compares with caseN.raw. Standard library only.
Written with AI assistance (Claude Code)."""
import pathlib
import struct
import sys
import zlib


def pixels(png: bytes):
    assert png[:8] == b"\x89PNG\r\n\x1a\n", "signature"
    pos, idat, width, height, channels = 8, b"", 0, 0, 0
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos:pos + 4])
        kind = png[pos + 4:pos + 8]
        body = png[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", png[pos + 8 + length:pos + 12 + length])
        assert zlib.crc32(kind + body) == crc, f"crc {kind}"
        if kind == b"IHDR":
            width, height = struct.unpack(">II", body[:8])
            channels = 4 if body[9] == 6 else 3
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    raw = zlib.decompress(idat)
    row = width * channels
    assert len(raw) == height * (row + 1), "size"
    out = bytearray()
    for y in range(height):
        assert raw[y * (row + 1)] == 0, "filter none"
        out += raw[y * (row + 1) + 1:(y + 1) * (row + 1)]
    return bytes(out)


def main() -> int:
    folder = pathlib.Path(sys.argv[1])
    bad = 0
    for png in sorted(folder.glob("case*.png")):
        ok = pixels(png.read_bytes()) == png.with_suffix(".raw").read_bytes()
        print(png.name, "ok" if ok else "MISMATCH", png.stat().st_size, "bytes")
        bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
