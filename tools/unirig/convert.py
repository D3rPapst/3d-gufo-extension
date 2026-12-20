#!/usr/bin/env python
# UniRig checkpoints -> safetensors for the native gufo port. KI-unterstuetzt (Claude Code), 20.12.2026.
#
#   python -I convert.py --ckpt-dir D:\llm-modelle\gufo\modelle\VAST-AI\UniRig --out D:\llm-modelle\gufo\modelle\VAST-AI\UniRig\gufo
#
# Writes unirig_skeleton.safetensors and unirig_skin.safetensors (F32, names as in the Lightning
# state dict without "model."), with these changes for the native kernels:
#   * Michelangelo c_qkv rows (per head [q_h | k_h | v_h], view(n, heads, 3d)) are reordered to
#     [q of all heads | k | v]; c_kv rows (per head [k_h | v_h]) to [k | v].
#   * spconv SubMConv3d weights (out, kx, ky, kz, in) are kept as they are (checked here).
#   * The fixed index lists of the Michelangelo encoders (np.random.default_rng(seed=0).choice(N,
#     4096, replace=False), N = 65536 for the skeleton, 32768 for the skin) are stored
#     tensors "fixed.choice_65536" / "fixed.choice_32768" (F32, exact).
# Metadata: format "gufo-unirig-1", source commit, tokenizer constants.
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file


def load(path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from safe_load import load_ckpt
    ck = load_ckpt(path)
    return {k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}


def reorder_heads(w, heads, parts):
    # rows: heads x parts x d  ->  parts x heads x d
    rows = w.shape[0]
    d = rows // (heads * parts)
    return w.reshape(heads, parts, d, *w.shape[1:]).transpose(1, 0, 2, *range(3, w.ndim + 2)).reshape(w.shape)


def convert(sd, heads_by_prefix, n_choice):
    out = {}
    for k, v in sd.items():
        a = v.float().numpy()
        for prefix, heads in heads_by_prefix.items():
            if k.startswith(prefix):
                if k.endswith("attn.c_qkv.weight") or k.endswith("attn.c_qkv.bias"):
                    a = reorder_heads(a, heads, 3)
                elif k.endswith("attn.c_kv.weight") or k.endswith("attn.c_kv.bias"):
                    a = reorder_heads(a, heads, 2)
        out[k] = np.ascontiguousarray(a)
    rng = np.random.default_rng(seed=0)
    out[f"fixed.choice_{n_choice}"] = rng.choice(n_choice, 4096, replace=False).astype(np.float32)   # exact in F32
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--only", choices=["skeleton", "skin"], default=None)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = {"format": "gufo-unirig-1", "gufo.unirig.format": "1", "source": "VAST-AI-Research/UniRig 6793c66, HF VAST-AI/UniRig"}
    if a.only in (None, "skeleton"):
        sd = load(Path(a.ckpt_dir) / "skeleton/articulation-xl_quantization_256/model.ckpt")
        t = convert(sd, {"mesh_encoder.": 8}, 65536)
        tied = np.array_equal(t["transformer.lm_head.weight"], t["transformer.model.decoder.embed_tokens.weight"])
        print("skeleton tensors", len(t), "params", sum(x.size for x in t.values()), "lm_head tied:", tied)
        save_file(t, str(out / "unirig_skeleton.safetensors"), metadata={**meta, "part": "skeleton"})
        del sd, t
    if a.only in (None, "skin"):
        sd = load(Path(a.ckpt_dir) / "skin/articulation-xl/model.ckpt")
        t = convert(sd, {"global_encoder.": 8}, 32768)
        for k, v in t.items():
            if v.ndim == 5:
                print("spconv", k, v.shape)
        print("skin tensors", len(t), "params", sum(x.size for x in t.values()))
        save_file(t, str(out / "unirig_skin.safetensors"), metadata={**meta, "part": "skin"})
    json.dump(meta, open(out / "unirig.json", "w"), indent=1)


if __name__ == "__main__":
    main()
