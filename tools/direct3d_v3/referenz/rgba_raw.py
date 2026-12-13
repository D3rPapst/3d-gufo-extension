# PNG -> rohes RGBA (int32 Breite, int32 Hoehe, Pixel) fuer direct3d_v3_gpu_test. KI-unterstuetzt, 13.12.2026.
import struct, sys
from PIL import Image
im = Image.open(sys.argv[1]).convert("RGBA")
with open(sys.argv[2], "wb") as f:
    f.write(struct.pack("<ii", im.width, im.height)); f.write(im.tobytes())
print(im.size)
