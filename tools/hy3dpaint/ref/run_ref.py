#!/usr/bin/env python
# Hunyuan3D-2.1 Paint reference for the native gufo port. KI-unterstuetzt (Claude Code), 20.12.2026.
#
# Runs the ORIGINAL hy3dpaint code (Tencent-Hunyuan/Hunyuan3D-2.1, imported unchanged through
# sys.path) stage by stage and writes every intermediate result as .npy into DIR, so the native
# test program (tests/models/hy3dpaint/hy3dpaint_gpu_test.cpp) can start each stage from the same
# input and compare its output. Stand-ins (ref/shims): custom_rasterizer (the original CPU
# rasteriser functions in a DLL, see build_ref_ext.py), mesh_inpaint_processor (original source,
# compiled), bpy (unused), basicsr/realesrgan helpers (copied files, no compiled ops).
#
# Deliberate settings (the native port does the same, see PLAN.md):
#   * no remesh (the geometry must stay as given), FP32 instead of the original FP16,
#   * VAE posterior mean instead of posterior.sample() (std ~1e-3, documented),
#   * initial latents from torch.Generator("cpu").manual_seed(seed) (saved, the port reads them),
#   * attention in query chunks (same math, avoids 70 GB score tensors in FP32; also needed because
#     torch 2.13 ROCm's scaled_dot_product_attention returns wrong values for head dim 512, which the
#     VAE's single-head mid-block attention uses).
#
#   python -I run_ref.py prep --mesh X.glb --images a.png [b.png] --out DIR [--views 6] [--res 512]
#   python -I run_ref.py cond --out DIR            (VAE encode, DINOv2, voxel indices; GPU)
#   python -I run_ref.py mv   --out DIR [--steps 15] [--seed 0]   (dual UNet + denoise + VAE decode; GPU)
#   python -I run_ref.py sr   --out DIR            (RealESRGAN x4 on the 12 views; GPU)
#   python -I run_ref.py bake --out DIR            (back projection, bake, inpaint; CPU)
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("HY3D_SRC", r"D:\claude\gufo-arbeit\hy3d-paint-port\ref\Hunyuan3D-2.1\hy3dpaint"))
ESR = Path(os.environ.get("ESRGAN_SRC", r"D:\claude\gufo-arbeit\hy3d-paint-port\ref\esrgan-src"))
BUILD = Path(os.environ.setdefault("HY3D_REF_BUILD", r"D:\claude\gufo-arbeit\hy3d-paint-port\build-ref"))
MODEL = Path(os.environ.get("HY3D_MODEL", r"D:\llm-modelle\gufo\modelle\tencent\Hunyuan3D-2.1-paint"))
sys.path.insert(0, str(HERE / "shims"))
sys.path.insert(1, str(SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def save(d: Path, name: str, a):
    if isinstance(a, torch.Tensor):
        a = a.detach().float().cpu().numpy() if a.dtype not in (torch.int32, torch.int64, torch.uint8) else a.cpu().numpy()
    a = np.ascontiguousarray(a)
    if a.dtype == np.float64:
        a = a.astype(np.float32)
    if a.dtype == np.int64:
        a = a.astype(np.int32)
    np.save(d / f"{name}.npy", a)


def load(d: Path, name: str):
    return np.load(d / f"{name}.npy")


def log(d: Path, msg: str):
    print(msg, flush=True)
    with open(d / "ref.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ---- package stand-ins ---------------------------------------------------------------------------
def install_packages():
    # mesh_inpaint_processor (compiled original) as DifferentiableRenderer.mesh_inpaint_processor
    spec = importlib.util.spec_from_file_location(
        "DifferentiableRenderer.mesh_inpaint_processor", str(next(BUILD.glob("mesh_inpaint_processor*.pyd"))))
    mip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mip)
    sys.modules["DifferentiableRenderer.mesh_inpaint_processor"] = mip
    # hunyuanpaintpbr without its __init__ (which imports the training module)
    for name, sub in [("hunyuanpaintpbr", "hunyuanpaintpbr"), ("hunyuanpaintpbr.unet", "hunyuanpaintpbr/unet")]:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(SRC / sub)]
        sys.modules[name] = pkg


def chunked_sdpa():
    import torch.nn.functional as F
    orig = F.scaled_dot_product_attention

    def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        if attn_mask is not None or is_causal or q.dtype != torch.float32:
            return orig(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale)
        s = scale if scale is not None else q.shape[-1] ** -0.5
        B, H, L, D = q.shape
        out = torch.empty(B, H, L, v.shape[-1], dtype=q.dtype, device=q.device)
        budget = 1 << 28  # floats per score block
        qc = max(1, min(L, budget // max(1, k.shape[-2])))
        for b in range(B):
            for h in range(H):
                for i in range(0, L, qc):
                    w = torch.matmul(q[b, h, i:i + qc], k[b, h].transpose(-1, -2)) * s
                    out[b, h, i:i + qc] = torch.matmul(torch.softmax(w, dim=-1), v[b, h])
        return out

    F.scaled_dot_product_attention = sdpa


# ---- stages --------------------------------------------------------------------------------------
def config(views: int, res: int):
    from textureGenPipeline import Hunyuan3DPaintConfig
    c = Hunyuan3DPaintConfig(views, res)
    c.device = "cpu"
    return c


def make_render(conf):
    from DifferentiableRenderer.MeshRender import MeshRender
    # get_mesh() swaps / negates columns of self.vtx_pos.cpu().numpy() in place; on CUDA (original)
    # .cpu() copies, on the CPU it is the renderer's own buffer. Work on copies like on CUDA.
    if not getattr(MeshRender, "_cpu_safe", False):
        orig = MeshRender.get_mesh

        def get_mesh(self, normalize=True):
            vp, vu = self.vtx_pos, self.vtx_uv
            self.vtx_pos, self.vtx_uv = vp.clone(), vu.clone()
            try:
                return orig(self, normalize)
            finally:
                self.vtx_pos, self.vtx_uv = vp, vu

        MeshRender.get_mesh = get_mesh
        MeshRender._cpu_safe = True
    return MeshRender(default_resolution=conf.render_size, texture_size=conf.texture_size,
                      bake_mode=conf.bake_mode, raster_mode=conf.raster_mode, device="cpu")


def load_uv_mesh(d: Path):
    import trimesh
    m = trimesh.Trimesh(vertices=load(d, "mesh_vertices").astype(np.float64), faces=load(d, "mesh_faces"), process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=load(d, "mesh_uv").astype(np.float64))
    return m


def stage_prep(a):
    import trimesh
    from utils.uvwrap_utils import mesh_uv_wrap
    from utils.pipeline_utils import ViewProcessor
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.uv_from:
        src = Path(a.uv_from)
        for n in ("mesh_vertices", "mesh_faces", "mesh_uv"):
            save(d, n, load(src, n))
        mesh = load_uv_mesh(d)
    else:
        mesh = trimesh.load(a.mesh)
        mesh = mesh_uv_wrap(mesh)   # original: Scene.dump(concatenate=True) + xatlas.parametrize
        save(d, "mesh_vertices", np.asarray(mesh.vertices, np.float32))
        save(d, "mesh_faces", np.asarray(mesh.faces, np.int32))
        save(d, "mesh_uv", np.asarray(mesh.visual.uv, np.float32))
    log(d, f"prep: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces after UV unwrap ({time.time() - t0:.1f} s)")
    conf = config(a.views, a.res)
    render = make_render(conf)
    render.load_mesh(mesh=mesh)
    vp = ViewProcessor(conf, render)
    t0 = time.time()
    elevs, azims, weights = vp.bake_view_selection(conf.candidate_camera_elevs, conf.candidate_camera_azims,
                                                   conf.candidate_view_weights, conf.max_selected_view_num)
    log(d, f"views: elev {elevs} azim {azims} weight {weights} ({time.time() - t0:.1f} s)")
    t0 = time.time()
    normals = vp.render_normal_multiview(elevs, azims, use_abs_coor=True)
    positions = vp.render_position_multiview(elevs, azims)
    log(d, f"render {len(normals)} normal + position maps at {conf.render_size} ({time.time() - t0:.1f} s)")
    save(d, "normal_maps", np.stack([np.asarray(x) for x in normals]))
    save(d, "position_maps", np.stack([np.asarray(x) for x in positions]))
    # multiviewDiffusionNet.forward_one: control images resized to the view size (PIL default BICUBIC)
    save(d, "normal_maps_res", np.stack([np.asarray(x.resize((a.res, a.res))) for x in normals]))
    save(d, "position_maps_res", np.stack([np.asarray(x.resize((a.res, a.res))) for x in positions]))
    # reference images exactly as Hunyuan3DPaintPipeline.__call__ prepares image_style
    styles = []
    for p in a.images:
        image = Image.open(p)
        image = image.resize((512, 512))
        if image.mode == "RGBA":
            white_bg = Image.new("RGB", image.size, (255, 255, 255))
            white_bg.paste(image, mask=image.getchannel("A"))
            image = white_bg
        image = image.convert("RGB")
        if a.res != 512:
            image = image.resize((a.res, a.res))   # forward_one(resize_input=True)
        styles.append(np.asarray(image))
    save(d, "ref_images", np.stack(styles))
    json.dump({"elevs": elevs, "azims": azims, "weights": weights, "res": a.res, "views": a.views,
               "images": [str(p) for p in a.images], "mesh": a.mesh}, open(d / "prep.json", "w"), indent=1)
    # extract_textiles of the UV mesh (texel positions), for the bake comparison
    save(d, "tex_grid", render.tex_grid.int())
    save(d, "tex_position", render.tex_position[:, :3])
    save(d, "tex_normal", render.tex_normal)


def load_pipeline(dtype):
    from diffusers import AutoencoderKL, UniPCMultistepScheduler, DDIMScheduler
    from hunyuanpaintpbr.unet.modules import UNet2p5DConditionModel
    from hunyuanpaintpbr.pipeline import HunyuanPaintPipeline
    mp = MODEL / "hunyuan3d-paintpbr-v2-1"
    cfg = json.load(open(mp / "unet" / "config.json", encoding="utf-8"))
    from diffusers import UNet2DConditionModel
    with torch.device("cuda"):
        unet = UNet2DConditionModel(**cfg)
        u = UNet2p5DConditionModel(unet)
        u.unet.conv_in = torch.nn.Conv2d(12, unet.conv_in.out_channels, kernel_size=unet.conv_in.kernel_size,
                                         stride=unet.conv_in.stride, padding=unet.conv_in.padding)
    sd = torch.load(mp / "unet" / "diffusion_pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)
    missing, unexpected = u.load_state_dict(sd, strict=True), None
    del sd
    u = u.to(dtype).eval()
    vae = AutoencoderKL.from_pretrained(mp / "vae", torch_dtype=dtype).to("cuda").eval()
    sched = DDIMScheduler.from_pretrained(mp / "scheduler")
    pipe = HunyuanPaintPipeline(vae=vae, text_encoder=None, tokenizer=None, unet=u, scheduler=sched,
                                feature_extractor=None)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    pipe.set_progress_bar_config(disable=True)
    pipe.view_size = 512
    return pipe


def posterior_mean():
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    DiagonalGaussianDistribution.sample = lambda self, generator=None: self.mean


def stage_cond(a):
    d = Path(a.out)
    chunked_sdpa()   # ROCm SDPA returns garbage for head dim 512 (the VAE's mid-block attention)
    posterior_mean()
    from diffusers import AutoencoderKL
    from hunyuanpaintpbr.unet.modules import Dino_v2, calc_multires_voxel_idxs
    mp = MODEL / "hunyuan3d-paintpbr-v2-1"
    vae = AutoencoderKL.from_pretrained(mp / "vae", torch_dtype=torch.float32).to("cuda").eval()
    res = int(json.load(open(d / "prep.json"))["res"])

    def enc(x):   # pipeline.encode_images on [N, 3, H, W] in [0, 1]
        with torch.no_grad():
            return vae.encode((x - 0.5) * 2.0).latent_dist.sample() * vae.config.scaling_factor

    ref = torch.from_numpy(load(d, "ref_images").astype(np.float64) / 255.0).permute(0, 3, 1, 2).float().cuda()
    t0 = time.time()
    save(d, "ref_latents", enc(ref))
    # convert_pil_list_to_tensor: uint8 / 255 in float32, then .half()
    nrm = torch.from_numpy(load(d, "normal_maps_res").astype(np.float32) / 255.0).permute(0, 3, 1, 2).half().cuda()
    pos = torch.from_numpy(load(d, "position_maps_res").astype(np.float32) / 255.0).permute(0, 3, 1, 2).half().cuda()
    save(d, "normal_half", nrm)
    save(d, "position_half", pos)
    save(d, "embeds_normal", enc(nrm.float()))
    save(d, "embeds_position", enc(pos.float()))
    log(d, f"cond: VAE encode {ref.shape[0]} + {nrm.shape[0]} + {pos.shape[0]} images ({time.time() - t0:.1f} s)")
    # VAE encoder unit check: one image, posterior mean and logvar
    with torch.no_grad():
        dist = vae.encode((nrm[:1].float() - 0.5) * 2.0).latent_dist
    save(d, "vae_enc_check_mean", dist.mean)
    save(d, "vae_enc_check_logvar", dist.logvar)
    # position voxel indices (inside UNet2p5DConditionModel.forward, on the repeated half tensor,
    # which the first resolution level modifies in place)
    H = res // 8
    pm = pos.unsqueeze(0).repeat(3, 1, 1, 1, 1)
    vox = calc_multires_voxel_idxs(pm, grid_resolutions=[H, H // 2, H // 4, H // 8],
                                   voxel_resolutions=[H * 8, H * 4, H * 2, H])
    for k, v in vox.items():
        save(d, f"voxel_{k}", v["voxel_indices"][0])
    del vae
    torch.cuda.empty_cache()
    # DINOv2 giant (Dino_v2 wrapper; slow image processor like transformers 4.46)
    from transformers import AutoImageProcessor, AutoModel
    dino = Dino_v2.__new__(Dino_v2)
    torch.nn.Module.__init__(dino)
    dino.dino_processor = AutoImageProcessor.from_pretrained(MODEL / "dinov2-giant", use_fast=False)
    dino.dino_v2 = AutoModel.from_pretrained(MODEL / "dinov2-giant", torch_dtype=torch.float32, device_map="cuda").eval()
    img = Image.fromarray(load(d, "ref_images")[0])
    t0 = time.time()
    px = dino.dino_processor(images=img, return_tensors="pt").pixel_values
    save(d, "dino_pixels", px)
    with torch.no_grad():
        hs = dino(img)
    save(d, "dino_hidden", hs)
    log(d, f"cond: DINOv2 giant {tuple(hs.shape)} ({time.time() - t0:.1f} s)")


def stage_mv(a):
    d = Path(a.out)
    chunked_sdpa()
    posterior_mean()
    prep = json.load(open(d / "prep.json"))
    res = int(prep["res"])
    nv = len(prep["azims"])
    pipe = load_pipeline(torch.float32)
    unet = pipe.unet
    # record every UNet call (inputs and output) and the scheduler steps
    calls = []
    orig_forward = unet.forward

    def fwd(sample, timestep, encoder_hidden_states, *args, **kw):
        out = orig_forward(sample, timestep, encoder_hidden_states, *args, **kw)
        calls.append((float(timestep), sample.detach().float().cpu(), out[0].detach().float().cpu()))
        if len(calls) == 1:
            cache = kw.get("cache", {})
            ced = cache.get("condition_embed_dict", {})
            for name in ("down_0_0_0", "mid_0_0", "up_3_2_0"):
                if name in ced:
                    save(d, f"cond_embed_{name}", ced[name][0])
            save(d, "dino_proj", cache["dino_hidden_states_proj"])
        return out

    unet.forward = fwd
    steps_log = []
    orig_step = pipe.scheduler.step

    def step(model_output, timestep, sample, *args, **kw):
        r = orig_step(model_output, timestep, sample, *args, **kw)
        steps_log.append((float(timestep), model_output.detach().float().cpu(), r[0].detach().float().cpu()))
        return r

    pipe.scheduler.step = step
    gen = torch.Generator("cpu").manual_seed(a.seed)
    latents = torch.randn((2 * nv, 4, res // 8, res // 8), generator=gen, dtype=torch.float32)
    save(d, "init_latents", latents)
    # conditions exactly as multiviewDiffusionNet.forward_one hands them to the pipeline
    ref_images = [Image.fromarray(x) for x in load(d, "ref_images")]
    nrm = [Image.fromarray(x) for x in load(d, "normal_maps_res")]
    pos = [Image.fromarray(x) for x in load(d, "position_maps_res")]
    dino_hidden = torch.from_numpy(load(d, "dino_hidden")).cuda()
    n_ref = a.n_ref if a.n_ref > 0 else 1   # original: input_images[0:1]
    t0 = time.time()
    with torch.no_grad():
        out = pipe(ref_images[:n_ref], num_inference_steps=a.steps, prompt="high quality", sync_condition=None,
                   guidance_scale=3.0, width=res, height=res, num_in_batch=nv, images_normal=[nrm],
                   images_position=[pos], dino_hidden_states=dino_hidden, latents=latents.cuda(),
                   output_type="pil").images
    secs = time.time() - t0
    torch.cuda.synchronize()
    log(d, f"mv: {a.steps} steps, {len(calls)} UNet calls, {secs:.1f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    save(d, "mv_images", np.stack([np.asarray(x) for x in out]))
    for i, (t, x, y) in enumerate(calls):
        if i in (0, 1, len(calls) - 1):
            save(d, f"unet_in_{i}", x)
            save(d, f"unet_out_{i}", y)
    save(d, "timesteps", np.array([c[0] for c in calls], np.float32))
    save(d, "step_latents", np.stack([s[2].numpy() for s in steps_log]))
    save(d, "step_noise_pred", np.stack([s[1].numpy() for s in steps_log[:2]]))
    # VAE decode unit check: the final latents through vae.decode
    final = steps_log[-1][2].cuda()
    with torch.no_grad():
        img = pipe.vae.decode(final[:1] / pipe.vae.config.scaling_factor, return_dict=False)[0]
    save(d, "vae_dec_check", img)


def stage_sr(a):
    d = Path(a.out)
    spec = importlib.util.spec_from_file_location("basicsr.archs.rrdbnet_arch", str(ESR / "rrdbnet_arch.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["basicsr.archs.rrdbnet_arch"] = mod
    spec.loader.exec_module(mod)
    spec = importlib.util.spec_from_file_location("realesrgan_utils", str(ESR / "realesrgan_utils.py"))
    rmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rmod)
    model = mod.RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    up = rmod.RealESRGANer(scale=4, model_path=str(MODEL / "realesrgan" / "RealESRGAN_x4plus.pth"), dni_weight=None,
                           model=model, tile=0, tile_pad=10, pre_pad=0, half=a.half, gpu_id=None,
                           device=torch.device("cuda"))
    imgs = load(d, "mv_images")
    outs = []
    t0 = time.time()
    for i in range(imgs.shape[0]):
        o, _ = up.enhance(imgs[i])
        outs.append(o)
    log(d, f"sr: {len(outs)} images x4 ({'fp16' if a.half else 'fp32'}) {time.time() - t0:.1f} s")
    save(d, "sr_images" + ("_fp16" if a.half else ""), np.stack(outs))


def stage_bake(a):
    d = Path(a.out)
    from utils.pipeline_utils import ViewProcessor
    prep = json.load(open(d / "prep.json"))
    conf = config(prep["views"], prep["res"])
    render = make_render(conf)
    render.load_mesh(mesh=load_uv_mesh(d))
    vp = ViewProcessor(conf, render)
    # bake_view_selection (which the pipeline runs first) sets the unreliable-border kernel while the
    # render resolution is 1024 and does not restore it: 4 px instead of 8 at 2048.
    render.set_default_render_resolution(1024)
    render.set_boundary_unreliable_scale(2)
    render.set_default_render_resolution(conf.render_size)
    sr = load(d, a.sr_name)
    nv = len(prep["azims"])
    elevs, azims, weights = prep["elevs"], prep["azims"], prep["weights"]
    t0 = time.time()
    albedo = [Image.fromarray(sr[i]).resize((conf.render_size, conf.render_size)) for i in range(nv)]
    mr = [Image.fromarray(sr[nv + i]).resize((conf.render_size, conf.render_size)) for i in range(nv)]
    # one view's back projection in detail (inputs of the bake comparison)
    tex0, cos0, bnd0 = render.back_project(albedo[0], elevs[0], azims[0])
    save(d, "bp0_texture", tex0)
    save(d, "bp0_cos", cos0)
    save(d, "bp0_boundary", bnd0)
    texture, mask = vp.bake_from_multiview(albedo, elevs, azims, weights)
    mask_np = (mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
    texture_mr, mask_mr = vp.bake_from_multiview(mr, elevs, azims, weights)
    mask_mr_np = (mask_mr.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
    log(d, f"bake: 2 x {nv} views into {conf.texture_size} ({time.time() - t0:.1f} s)")
    save(d, "bake_albedo", texture)
    save(d, "bake_mask", mask_np)
    save(d, "bake_mr", texture_mr)
    save(d, "bake_mr_mask", mask_mr_np)
    t0 = time.time()
    # vertex inpaint step alone (meshVerticeInpaint), then the full texture_inpaint
    from DifferentiableRenderer.MeshRender import meshVerticeInpaint
    vtx_pos, pos_idx, vtx_uv, uv_idx = render.get_mesh()
    tv, mv = meshVerticeInpaint(texture.cpu().numpy(), mask_np, vtx_pos, vtx_uv, pos_idx, uv_idx)
    save(d, "vinpaint_albedo", tv)
    save(d, "vinpaint_mask", mv)
    tex_final = vp.texture_inpaint(texture, mask_np)
    mr_final = vp.texture_inpaint(texture_mr, mask_mr_np)
    log(d, f"inpaint: {time.time() - t0:.1f} s")
    save(d, "final_albedo_4k", (tex_final.numpy() * 255).round().astype(np.uint8))
    save(d, "final_mr_4k", (mr_final.numpy() * 255).round().astype(np.uint8))
    # save_mesh(downsample=True): cv2.resize to half, then uint8
    import cv2
    t = tex_final.numpy()
    half = cv2.resize(t, (t.shape[1] // 2, t.shape[0] // 2))
    save(d, "final_albedo", (half * 255).astype(np.uint8))
    m = mr_final.numpy()
    save(d, "final_mr", (cv2.resize(m, (m.shape[1] // 2, m.shape[0] // 2)) * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "cond", "mv", "sr", "bake"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--mesh")
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--uv-from", default="")
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-ref", type=int, default=1)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--sr-name", default="sr_images")
    a = ap.parse_args()
    install_packages()
    {"prep": stage_prep, "cond": stage_cond, "mv": stage_mv, "sr": stage_sr, "bake": stage_bake}[a.stage](a)


if __name__ == "__main__":
    main()
