"""PNG -> raw RGBA dump for tests/core/alpha_islands_test.cpp ("RGBA", u32 width, u32 height,
width * height * 4 bytes), and the alpha boxes before / after dropping detached islands the way
src/core/image/alpha_islands.cpp does (8-connected alpha > 0, keep islands >= 0.5 % of the largest).

    python -P -E tools/rgba_dump.py image.png [out.rgba]

Needs Pillow, numpy and scipy (for the reference labelling only).
AI-assisted (Claude Code), 2026-12-21.
"""
import struct
import sys

import numpy as np
from PIL import Image


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    im = Image.open(sys.argv[1]).convert("RGBA")
    px = np.array(im)
    a = px[:, :, 3] > 0

    def box(mask):
        ys, xs = np.nonzero(mask)
        return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else None

    print(f"{sys.argv[1]}: {im.width}x{im.height}, box of alpha > 0: {box(a)}")
    try:
        from scipy import ndimage
        lab, n = ndimage.label(a, structure=np.ones((3, 3), dtype=int))
        areas = np.bincount(lab.ravel())[1:]
        keep = areas >= 0.005 * areas.max()
        kept = keep[lab - 1] & a
        print(f"islands {n}, dropped {int((~keep).sum())} ({int(areas[~keep].sum())} px), box after: {box(kept)}")
    except ImportError:
        print("scipy missing: no reference box")
    if len(sys.argv) > 2:
        with open(sys.argv[2], "wb") as f:
            f.write(b"RGBA" + struct.pack("<II", im.width, im.height) + px.tobytes())
        print(f"wrote {sys.argv[2]}")


if __name__ == "__main__":
    main()
