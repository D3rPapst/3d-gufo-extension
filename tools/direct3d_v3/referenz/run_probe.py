#!/usr/bin/env python
# Direct3D-V3-1.1-Probe (grobes Netz + Bild -> feines Netz) mit PyTorch-ROCm unter Windows.
# KI-unterstuetzt (Claude Code), 13.12.2026. Muster: gufo-arbeit/hi3d/probe/run_probe.py.
#
# Nutzt das offizielle direct3d-Paket UNVERAENDERT (Code-Stand 9429fd8, nur ueber sys.path) und
# ersetzt die CUDA-only-Teile (shims/): flash_attn -> SDPA, cudavoxelize -> torch, fillhole_cpp ->
# Python. Kein VecShape, kein Qwen-Image (Forschungslizenz): das grobe Netz kommt von aussen
# (Hunyuan3D-2.1), das Bild ist das RGBA-Bild selbst (wie --no-enhance).
#
# Gewichte gehen per safetensors direkt auf die GPU (Modell auf "meta" gebaut, assign=True).
#
# Aufruf (nur in einer GPU-Pause!):
#   venv\Scripts\python.exe -I -u run_probe.py --mesh grob.glb --image bild.png --res 1024 \
#       --seed 2026 --out ergebnis.glb [--dtype bf16|fp32] [--cpu-noise] [--dump DIR]
#   --dry : ohne Gewichte, kleines Zufallsmodell auf der CPU (nur Ablauf pruefen)
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims"))
# Clone of DreamTechAI/Direct3D-V3 (tested at 9429fd8); its code is imported, never modified.
CODE_DIR = os.environ.get("DIRECT3D_V3_CODE", r"D:\claude\gufo-arbeit\3d-port\direct3d-v3-src\code-9429fd8")
sys.path.insert(1, CODE_DIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402

MODEL_DIR = Path(os.environ.get("DIRECT3D_V3_MODEL", r"D:\llm-modelle\gufo\modelle\wushuang98\Direct3D-V3-1.1"))
DINO_DIR = Path(os.environ.get("DIRECT3D_V3_DINO", r"D:\llm-modelle\gufo\modelle\facebook\dinov3-vith16plus-pretrain-lvd1689m"))


def host_free_gb():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("len", ctypes.c_uint32), ("load", ctypes.c_uint32), ("tot", ctypes.c_uint64), ("avail", ctypes.c_uint64),
                    ("totp", ctypes.c_uint64), ("availp", ctypes.c_uint64), ("totv", ctypes.c_uint64), ("availv", ctypes.c_uint64),
                    ("ext", ctypes.c_uint64)]
    m = MS()
    m.len = ctypes.sizeof(MS)
    try:
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.avail / 2 ** 30, 1)
    except Exception:
        return -1


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, f"[RAM frei {host_free_gb()} GB]", flush=True)


def load_denoiser_gpu(path, config, dtype, device):
    from direct3d.models.sparse_dit import SparseDiT

    with torch.device("meta"):
        model = SparseDiT(**config)
    keys = list(model.state_dict().keys())
    tensors = {}
    # One tensor at a time with plain reads (no memory map), straight to the GPU in the target dtype:
    # safetensors maps the whole 6 GB file into the process, and the pause guard counts mapped pages
    # as used RAM (two runs were stopped at < 1 GB available, 13.12.).
    import struct
    with open(path, "rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(hlen))
        base = 8 + hlen
        missing = [k for k in keys if k not in header]
        if missing:
            raise SystemExit(f"Gewichte passen nicht: {missing[:5]}")
        for k in keys:
            e = header[k]
            if e["dtype"] != "F32":
                raise SystemExit(f"{k}: dtype {e['dtype']} statt F32")
            a, b = e["data_offsets"]
            fh.seek(base + a)
            buf = bytearray(fh.read(b - a))
            t = torch.frombuffer(buf, dtype=torch.float32).reshape(e["shape"])
            tensors[k] = t.to(device=device, dtype=dtype)
            del t, buf
    model.load_state_dict(tensors, assign=True, strict=True)
    return model.eval()


def tiny_denoiser(device):
    from direct3d.models.sparse_dit import SparseDiT

    cfg = dict(in_channels=1, hidden_size=96, context_dim=64, depth=4, num_heads=2, patch_size=8,
               decoder_hidden_size=4, num_decoder_blocks=2, window_size=8, shift_window=4,
               time_factor=1000.0, qk_norm=True, qkv_bias=False)
    torch.manual_seed(0)
    return SparseDiT(**cfg).to(device).eval(), cfg


def randn(shape, gen, device, cpu_noise):
    if cpu_noise:
        return torch.randn(shape, dtype=torch.float32, generator=gen).to(device)
    return torch.randn(shape, dtype=torch.float32, device=device, generator=gen)


def sample_x0(model, coords, cond, gen, *, patch_size, steps, guidance_scale, cfg_interval, clamp_range,
              cpu_noise, device, dtype, autocast, trace=None):
    """Wie direct3d/schedulers/x0_prediction_sampler.py; Rauschen optional vom CPU-Generator.
    Ausserhalb des CFG-Intervalls wird der Leerlauf nicht gerechnet (Gewicht 1 -> gleiches Ergebnis)."""
    lo, hi = clamp_range
    latents = randn((len(coords), patch_size ** 3 * model.out_channels), gen, device, cpu_noise)
    layout = [slice(0, len(coords))]
    uncond = torch.zeros_like(cond) if guidance_scale > 1 else None
    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    calls = 0
    for i in range(steps):
        t, t_next = ts[i], ts[i + 1]
        timestep = t.reshape(1).to(latents.dtype)
        with torch.autocast("cuda", dtype=dtype, enabled=autocast):
            x_cond = model(latents, coords, layout, timestep, cond)
            calls += 1
            low, high = cfg_interval
            inside = bool((t < high) & ((low == 0) | (t > low)))
            if uncond is not None and inside:
                x_unc = model(latents, coords, layout, timestep, uncond)
                calls += 1
                out = x_unc + guidance_scale * (x_cond - x_unc)
            else:
                out = x_cond
        out = out.clamp(lo, hi)
        noise = randn(out.shape, gen, device, cpu_noise)
        latents = out * t_next + (1 - t_next) * noise
        if trace is not None and i in trace.get("steps", ()):
            trace.setdefault("x0", {})[i] = out.float().cpu()
        log(f"  Schritt {i + 1}/{steps} (t={float(t):.3f}, CFG {'an' if (uncond is not None and inside) else 'aus'})")
    return latents, calls


def save(dirpath, name, t):
    a = t.detach().float().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    np.save(os.path.join(dirpath, name + ".npy"), a)


def forward_trace(model, x, coords, t, cond, dump_dir, tag):
    """Ein Vorwaertslauf mit Zwischenwerten (Haken an Bloecken / Decoder)."""
    taps = {}
    hooks = []
    hooks.append(model.x_embedder.register_forward_hook(lambda m, i, o: taps.__setitem__("embed", o)))
    hooks.append(model.t_embedder.register_forward_hook(lambda m, i, o: taps.__setitem__("temb", o)))
    for b in (0, len(model.blocks) // 2, len(model.blocks) - 1):
        hooks.append(model.blocks[b].register_forward_hook(lambda m, i, o, b=b: taps.__setitem__(f"block{b}", o)))
    hooks.append(model.decoder.register_forward_pre_hook(lambda m, a: taps.__setitem__("dec_c", a[1])))
    hooks.append(model.decoder.input_proj.register_forward_hook(lambda m, i, o: taps.__setitem__("dec_in", o.clone())))
    hooks.append(model.decoder.res_blocks[0].register_forward_hook(lambda m, i, o: taps.__setitem__("dec_rb0", o.clone())))
    try:
        out = model(x, coords, [slice(0, len(coords))], t, cond)
    finally:
        for h in hooks:
            h.remove()
    for k, v in taps.items():
        save(dump_dir, f"{tag}_{k}", v)
    save(dump_dir, f"{tag}_out", out)
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--res", type=int, default=1024, choices=(512, 1024, 1536))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--cfg", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=180_000)
    ap.add_argument("--target-faces", type=int, default=4_000_000)
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--cpu-noise", action="store_true", help="torch.randn ueber den CPU-Generator (fuer den nativen Vergleich)")
    ap.add_argument("--dump", default=None, help="Zwischenwerte in diesen Ordner (nur Stufe 512)")
    ap.add_argument("--subset", type=int, default=1500, help="Tokenzahl fuer den Einzel-Vorwaertslauf im Dump")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    from PIL import Image
    import trimesh
    from direct3d.utils.image import prepare_image
    from direct3d.utils.mesh import export_mesh
    from direct3d.utils.sparse_mc import sparse_mc_infer
    from direct3d.utils.voxelization import mesh_patches

    device = torch.device("cpu") if args.dry else torch.device("cuda", 0)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    autocast = (dtype != torch.float32) and device.type == "cuda"
    report = {"args": vars(args), "stages": [], "torch": torch.__version__}
    t_all = time.time()

    with Image.open(args.image) as im:
        rgba = im.convert("RGBA")
    pixels = prepare_image(rgba)  # [1, 3, 1536, 1536]
    mesh = trimesh.load(args.mesh, force="mesh", process=False)
    log(f"Netz: {len(mesh.vertices)} Ecken, {len(mesh.faces)} Flaechen, bbox {np.round(mesh.bounds, 4).tolist()}")
    vertices = torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32, device=device)
    faces = torch.tensor(np.asarray(mesh.faces), dtype=torch.int32, device=device)
    gen = torch.Generator(device="cpu" if (args.cpu_noise or args.dry) else device).manual_seed(args.seed)
    if args.dump:
        os.makedirs(args.dump, exist_ok=True)

    encoder = None
    if not args.dry:
        from direct3d.models.image_encoder import DINOv3FeatureExtractor
        t0 = time.time()
        # FP32 weights also in the BF16 run (autocast still computes in BF16): loading the FP32 checkpoint
        # as BF16 needed about 5 GB of host RAM at once, more than the 15.6 GB machine had free (13.12.).
        encoder = DINOv3FeatureExtractor(str(DINO_DIR), dtype=torch.float32, local_files_only=True)
        encoder.to(device)
        log(f"DINOv3 geladen ({time.time() - t0:.1f} s)")

    for stage in (512, 1024, 1536):
        if stage > args.res:
            break
        st = {"res": stage}
        if args.dry:
            config = {"image_size": 64, "mc_threshold": 0.1 if stage == 512 else 0.0,
                      "sampling": {"steps": 3, "guidance_scale": 4.0, "cfg_interval": [0.1, 0.9], "clamp_range": [-1, 1]}}
            denoiser, dcfg = tiny_denoiser(device)
            config["denoiser"] = dcfg
            stage_res = 64 if stage == 512 else 128
        else:
            config = json.loads((MODEL_DIR / f"shape_transformers_{stage}" / "config.json").read_text())
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            denoiser = load_denoiser_gpu(MODEL_DIR / f"shape_transformers_{stage}" / "model.safetensors",
                                         config["denoiser"], dtype, device)
            torch.cuda.synchronize()
            st["load_s"] = round(time.time() - t0, 2)
            stage_res = stage
        sampling = dict(config["sampling"])
        if args.steps:
            sampling["steps"] = args.steps
        if args.cfg is not None:
            sampling["guidance_scale"] = args.cfg
        ps = config["denoiser"]["patch_size"]

        t0 = time.time()
        coords = mesh_patches(vertices, faces, stage_res, ps, args.max_tokens).int()
        if device.type == "cuda":
            torch.cuda.synchronize()
        st["tokens"] = int(len(coords))
        st["voxelize_s"] = round(time.time() - t0, 2)
        log(f"Stufe {stage}: {len(coords)} Token (Voxel {st['voxelize_s']} s)")

        t0 = time.time()
        if args.dry:
            cond = torch.randn(1, 37, config["denoiser"]["context_dim"])
        else:
            with torch.autocast("cuda", dtype=dtype, enabled=autocast):
                cond = encoder(pixels, config["image_size"])
            # the encoder stays on the GPU: moving it back (3.4 GB) left too little host RAM (13.12.)
            torch.cuda.synchronize()
        st["encode_s"] = round(time.time() - t0, 2)
        log(f"  Bildmerkmale {tuple(cond.shape)} {cond.dtype} ({st['encode_s']} s)")

        if args.dump and stage == 512:
            img = pixels.to(device=cond.device, dtype=torch.float32)
            if img.shape[-1] != config["image_size"]:
                img = torch.nn.functional.interpolate(img, size=(config["image_size"],) * 2, mode="bicubic",
                                                      align_corners=False, antialias=True)
            save(args.dump, "pixels_stage", img[0])
            save(args.dump, "pixels_1536_crop", pixels[0, :, 700:764, 700:764])
            save(args.dump, "context_512", cond[0])
            save(args.dump, "coords_512", coords[:, 1:])
            # Einzel-Vorwaertslauf auf einer Teilmenge (zusammenhaengend sortiert), t = 0.2
            n = min(args.subset, len(coords))
            sub = coords[:n].contiguous()
            g2 = torch.Generator(device="cpu").manual_seed(7)
            x = torch.randn((n, ps ** 3), generator=g2).to(device)
            save(args.dump, "sub_coords", sub[:, 1:])
            save(args.dump, "sub_x", x)
            for tag, c in (("cond", cond), ("unc", torch.zeros_like(cond))):
                with torch.autocast("cuda", dtype=dtype, enabled=autocast):
                    forward_trace(denoiser, x, sub, torch.tensor([0.2], device=device), c, args.dump, f"sub_{tag}")
            log(f"  Dump Teilmenge {n} Token geschrieben")

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        trace = {"steps": (0, sampling["steps"] - 1)} if (args.dump and stage == 512) else None
        sdf, calls = sample_x0(denoiser, coords, cond, gen, patch_size=ps, steps=sampling["steps"],
                               guidance_scale=sampling["guidance_scale"], cfg_interval=sampling["cfg_interval"],
                               clamp_range=tuple(sampling["clamp_range"]), cpu_noise=args.cpu_noise or args.dry,
                               device=device, dtype=dtype, autocast=autocast, trace=trace)
        if device.type == "cuda":
            torch.cuda.synchronize()
        st["sample_s"] = round(time.time() - t0, 2)
        st["model_calls"] = calls
        if trace is not None:
            for i, v in trace.get("x0", {}).items():
                save(args.dump, f"stage512_x0_step{i}", v)
            save(args.dump, "stage512_sdf", sdf)
        log(f"  Abtastung {st['sample_s']} s, {calls} Modellaufrufe")

        t0 = time.time()
        thr = config["mc_threshold"]
        vertices, faces = sparse_mc_infer(sdf.float(), coords[:, 1:], stage_res, ps, mc_threshold=thr)
        faces = faces.to(device=vertices.device, dtype=torch.int32)
        if device.type == "cuda":
            torch.cuda.synchronize()
        st["mc_s"] = round(time.time() - t0, 2)
        st["faces"] = int(len(faces))
        st["vertices"] = int(len(vertices))
        if device.type == "cuda":
            st["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        log(f"  Netz {len(faces)} Flaechen ({st['mc_s']} s), GPU-Spitze {st.get('gpu_peak_gb')} GB")
        if args.dump and stage == 512:
            trimesh.Trimesh(vertices.cpu().numpy(), faces.cpu().numpy(), process=False).export(
                os.path.join(args.dump, "stage512_mesh.glb"))
        report["stages"].append(st)
        del denoiser, sdf, cond
        if device.type == "cuda":
            torch.cuda.empty_cache()

    t0 = time.time()
    result = export_mesh(vertices, faces, args.target_faces)
    report["simplify_s"] = round(time.time() - t0, 2)
    report["faces_final"] = int(len(result.faces))
    report["watertight"] = bool(result.is_watertight)
    result.export(args.out)
    report["total_s"] = round(time.time() - t_all, 1)
    Path(args.out).with_suffix(".json").write_text(json.dumps(report, indent=1))
    log(f"fertig: {args.out}, {report['faces_final']} Flaechen, dicht {report['watertight']}, {report['total_s']} s")


if __name__ == "__main__":
    main()
