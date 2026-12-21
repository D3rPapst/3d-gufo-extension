#!/usr/bin/env python3
"""Tiny PyTorch CPU reference for the Hunyuan3D-2mv port (tests/models/hunyuan3d_mv/data).

Builds small random instances of the official modules of Tencent/Hunyuan3D-2
(hy3dgen/shapegen: Hunyuan3DDiT, DinoImageEncoderMV, FlowMatchEulerDiscreteScheduler,
ConsistencyFlowMatchEulerDiscreteScheduler), writes their weights in the checkpoint naming
of tencent/Hunyuan3D-2mv ("model.", "conditioner.main_image_encoder.model."), converts them
with convert_to_gufo.py and dumps inputs and outputs as float32 .npy:

    dit_normal.safetensors / dit_turbo.safetensors   converted DiT (+ DINO) files
    dit_x.npy dit_cond.npy dit_t.npy dit_v_normal.npy dit_v_turbo.npy (guidance 5.0)
    dino_pixels.npy (normalised CHW pixels of 3 views) dino_views.npy (view ids 0, 2, 3)
    dino_tokens.npy (DinoImageEncoderMV output for those views)
    sched_flow_<n>.npy sched_cons_<n>.npy (sigmas incl. the appended 1, n = 1, 2, 5, 8, 50)

    <venv>\\python.exe -I make_reference.py --shapegen <Hunyuan3D-2>\\hy3dgen\\shapegen --out DIR

CPU only, FP32, seconds. einops (not installed in the venv) is shimmed for the two patterns
the DiT uses. AI-assisted (Claude Code), 2026-12-21.
"""

import argparse
import importlib.util
import os
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import convert_to_gufo as conv  # noqa: E402


def einops_shim():
    """einops.rearrange for "B L (K H D) -> K B H L D" and "B H L D -> B L (H D)"."""
    mod = types.ModuleType("einops")

    def rearrange(x, pattern, **kw):
        if pattern == "B L (K H D) -> K B H L D":
            B, L, _ = x.shape
            K, H = kw["K"], kw["H"]
            return x.reshape(B, L, K, H, -1).permute(2, 0, 3, 1, 4)
        if pattern == "B H L D -> B L (H D)":
            B, H, L, D = x.shape
            return x.permute(0, 2, 1, 3).reshape(B, L, H * D)
        raise NotImplementedError(pattern)

    def repeat(*a, **k):
        raise NotImplementedError("repeat")
    mod.rearrange, mod.repeat = rearrange, repeat
    sys.modules["einops"] = mod


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def randomise(module, gen, scale=0.2):
    with torch.no_grad():
        for n, p in module.named_parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * scale)
            if n.endswith("scale") or "norm" in n and n.endswith("weight"):
                p.copy_(1.0 + torch.randn(p.shape, generator=gen) * 0.1)


def checkpoint_names(sd):
    """transformers >= 5 names of Dinov2Model -> the transformers 4 names the Hunyuan3D-2mv checkpoint
    uses (the inverse of transformers' conversion_mapping for Dinov2Model: weights_in = cat(gate, up))."""
    out = {}
    for k, v in sd.items():
        k2 = (k.replace("attention.q_proj", "attention.attention.query")
               .replace("attention.k_proj", "attention.attention.key")
               .replace("attention.v_proj", "attention.attention.value")
               .replace("attention.o_proj", "attention.output.dense")
               .replace("mlp.down_proj", "mlp.weights_out"))
        if ".mlp.gate_proj." in k2:
            up = sd[k.replace("gate_proj", "up_proj")]
            out[k2.replace("gate_proj", "weights_in")] = torch.cat([v, up], 0)
        elif ".mlp.up_proj." not in k2:
            out[k2] = v
    return out


def save_npy(out, name, t):
    np.save(os.path.join(out, name), np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapegen", required=True, help="Hunyuan3D-2 checkout: hy3dgen/shapegen")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1234)
    einops_shim()
    dit_mod = load(os.path.join(args.shapegen, "models", "denoisers", "hunyuan3ddit.py"), "hy_dit")
    cond_mod = load(os.path.join(args.shapegen, "models", "conditioner.py"), "hy_cond")
    sched_mod = load(os.path.join(args.shapegen, "schedulers.py"), "hy_sched")

    # ---- DINOv2 (SwiGLU) with view embedding: 28 px (2 x 2 patches), width 32, 2 layers, 2 heads
    dino_cfg = dict(attention_probs_dropout_prob=0.0, drop_path_rate=0.0, hidden_act="gelu",
                    hidden_dropout_prob=0.0, hidden_size=32, image_size=28, initializer_range=0.02,
                    layer_norm_eps=1e-6, layerscale_value=1.0, mlp_ratio=4, model_type="dinov2",
                    num_attention_heads=2, num_channels=3, num_hidden_layers=2, patch_size=14,
                    qkv_bias=True, use_swiglu_ffn=True)
    enc = cond_mod.DinoImageEncoderMV(config=dino_cfg, image_size=28).eval()
    randomise(enc.model, gen)
    images = torch.rand((1, 3, 3, 28, 28), generator=gen) * 2 - 1      # 3 views in [-1, 1]
    view_idxs = [(0, 2, 3)]
    with torch.no_grad():
        tokens = enc(images, view_idxs=view_idxs)                      # [1, 3 * 5, 32]
        pixels = enc.transform((images[0] + 1) / 2)                    # [3, 3, 28, 28]
    save_npy(args.out, "dino_pixels.npy", pixels)
    save_npy(args.out, "dino_views.npy", torch.tensor([0, 2, 3], dtype=torch.float32))
    save_npy(args.out, "dino_tokens.npy", tokens[0])

    # ---- DiT: in 8, context 32 (= DINO width), hidden 32, 2 heads, depth 2 + 2 single blocks
    x = torch.randn((1, 10, 8), generator=gen)
    cond = torch.randn((1, 7, 32), generator=gen)
    t = torch.tensor([0.3])
    save_npy(args.out, "dit_x.npy", x[0])
    save_npy(args.out, "dit_cond.npy", cond[0])
    save_npy(args.out, "dit_t.npy", t)
    dino_sd = {"conditioner.main_image_encoder.model." + k: v for k, v in checkpoint_names(enc.model.state_dict()).items()}
    from safetensors.torch import save_file
    for variant, embed in (("normal", False), ("turbo", True)):
        dit = dit_mod.Hunyuan3DDiT(in_channels=8, context_in_dim=32, hidden_size=32, mlp_ratio=4.0, num_heads=2,
                                   depth=2, depth_single_blocks=2, axes_dim=[16], theta=10000, qkv_bias=True,
                                   guidance_embed=embed).eval()
        randomise(dit, gen)
        with torch.no_grad():
            v = dit(x, t, {"main": cond}, guidance=torch.tensor([5.0]) if embed else None)
        save_npy(args.out, f"dit_v_{variant}.npy", v[0])
        sd = {"model." + k: p.contiguous() for k, p in dit.state_dict().items()}
        sd.update({k: p.contiguous() for k, p in dino_sd.items()})
        src = os.path.join(args.out, f"source_{variant}.safetensors")
        save_file(sd, src)
        conv.convert(src, os.path.join(args.out, f"dit_{variant}.safetensors"), variant, quiet=True, dino_heads=2)
        os.remove(src)

    # ---- schedules
    for n in (1, 2, 5, 8, 50):
        s = sched_mod.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
        if n >= 2:
            s.set_timesteps(sigmas=np.linspace(0, 1, n))
            save_npy(args.out, f"sched_flow_{n}.npy", s.sigmas)
        c = sched_mod.ConsistencyFlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, pcm_timesteps=100)
        c.set_timesteps(num_inference_steps=n)
        save_npy(args.out, f"sched_cons_{n}.npy", c.sigmas_)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
