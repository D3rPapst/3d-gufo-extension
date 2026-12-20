#!/usr/bin/env python
# Converts the Hunyuan3D-2.1 Paint weights into the gufo layout read by src/models/hy3dpaint:
#   hy3dpaint_unet.safetensors   UNet2p5D (unet.* incl. MDA / multiview / ref / DINO attention,
#                                learned text clips, DINO projector) + unet_dual.* (reference UNet)
#   hy3dpaint_vae.safetensors    AutoencoderKL (SD 2.x VAE)
#   hy3dpaint_dino.safetensors   facebook/dinov2-giant
#   hy3dpaint_esrgan.safetensors RealESRGAN_x4plus (RRDBNet, params_ema)
# Layout: every Linear weight [out, in] -> [in, out]; every Conv2d [out, in, kh, kw] ->
# [kh * kw * in, out] (im2col order: tap-major, channel-minor, NHWC activations); other tensors as
# they are. Linear/conv weights F16, everything else F32. Streams tensor by tensor (low host RAM).
#   python -I convert.py --src <Hunyuan3D-2.1-paint dir> [--out <src>/gufo]
# KI-unterstuetzt (Claude Code), 20.12.2026.
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch


class Writer:
    """safetensors writer that takes (name, shape, dtype, producer) and streams the data."""

    def __init__(self):
        self.items = []

    def add(self, name, arr_fn, shape, dtype):
        self.items.append((name, shape, dtype, arr_fn))

    def write(self, path: Path, meta: dict):
        header, off = {}, 0
        size = {"F16": 2, "F32": 4}
        for name, shape, dtype, _ in self.items:
            n = int(np.prod(shape)) * size[dtype]
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + n]}
            off += n
        header["__metadata__"] = {k: str(v) for k, v in meta.items()}
        hb = json.dumps(header, separators=(",", ":")).encode()
        hb += b" " * ((8 - len(hb) % 8) % 8)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for name, shape, dtype, fn in self.items:
                a = fn()
                a = a.astype(np.float16 if dtype == "F16" else np.float32)
                assert tuple(a.shape) == tuple(shape), (name, a.shape, shape)
                f.write(np.ascontiguousarray(a).tobytes())
        print(f"{path.name}: {len(self.items)} tensors, {off / 2**30:.2f} GB")


def gufo_layout(name, t):
    """(shape, dtype, fn) of one source tensor in the gufo layout."""
    def arr():
        return t().float().numpy() if callable(t) else t.float().numpy()
    shape = tuple(t().shape if callable(t) else t.shape)
    if name.endswith(".weight") and len(shape) == 4:
        o, i, kh, kw = shape
        return (kh * kw * i, o), "F16", lambda: arr().transpose(2, 3, 1, 0).reshape(kh * kw * i, o)
    if name.endswith(".weight") and len(shape) == 2 and not name.startswith("unet.learned_text_clip") \
            and "embeddings" not in name:
        return (shape[1], shape[0]), "F16", lambda: arr().T
    return shape, "F32", arr


def add_all(w: Writer, sd: dict, prefix=""):
    for k in sd:
        v = sd[k]
        shape, dtype, fn = gufo_layout(k, v)
        w.add(prefix + k, fn, shape, dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\llm-modelle\gufo\modelle\tencent\Hunyuan3D-2.1-paint")
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    src = Path(a.src)
    out = Path(a.out) if a.out else src / "gufo"
    out.mkdir(parents=True, exist_ok=True)
    mp = src / "hunyuan3d-paintpbr-v2-1"
    want = set(a.only.split(",")) if a.only else {"unet", "vae", "dino", "esrgan"}
    meta = {"format": "gufo.hy3dpaint", "source": "tencent/Hunyuan3D-2.1 hunyuan3d-paintpbr-v2-1"}
    if "unet" in want:
        sd = torch.load(mp / "unet" / "diffusion_pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)
        w = Writer()
        add_all(w, sd)
        cfg = json.load(open(mp / "unet" / "config.json", encoding="utf-8"))
        sch = json.load(open(mp / "scheduler" / "scheduler_config.json", encoding="utf-8"))
        w.write(out / "hy3dpaint_unet.safetensors", {**meta, "unet_config": json.dumps(cfg), "scheduler": json.dumps(sch)})
    if "vae" in want:
        sd = torch.load(mp / "vae" / "diffusion_pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)
        w = Writer()
        add_all(w, sd)
        w.write(out / "hy3dpaint_vae.safetensors", {**meta, "vae_config": (mp / "vae" / "config.json").read_text()})
    if "dino" in want:
        from safetensors import safe_open
        f = safe_open(str(src / "dinov2-giant" / "model.safetensors"), "pt")
        w = Writer()
        for k in f.keys():
            shape, dtype, fn = gufo_layout(k, (lambda k=k: f.get_tensor(k)))
            w.add(k, fn, shape, dtype)
        w.write(out / "hy3dpaint_dino.safetensors", {**meta, "source": "facebook/dinov2-giant",
                                                     "dino_config": (src / "dinov2-giant" / "config.json").read_text()})
    if "esrgan" in want:
        ld = torch.load(src / "realesrgan" / "RealESRGAN_x4plus.pth", map_location="cpu", weights_only=True)
        sd = ld["params_ema"] if "params_ema" in ld else ld["params"]
        w = Writer()
        add_all(w, sd)
        w.write(out / "hy3dpaint_esrgan.safetensors", {**meta, "source": "xinntao/Real-ESRGAN RealESRGAN_x4plus"})


if __name__ == "__main__":
    main()
