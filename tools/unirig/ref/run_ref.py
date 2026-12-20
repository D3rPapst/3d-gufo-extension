#!/usr/bin/env python
# UniRig CPU reference for the native gufo port. KI-unterstuetzt (Claude Code), 20.12.2026.
#
# Runs the ORIGINAL UniRig model code (unirig-src @ 6793c66, imported unchanged via sys.path) on the
# CPU with shims for the CUDA-only parts (tools/ref/shims): torch_cluster.fps, torch_scatter,
# flash_attn (MHA, varlen), spconv SubMConv3d, lightning/addict/box. The data preparation
# mirrors the original pipeline (no Blender): glTF Y-up -> Blender Z-up, vertex weld, angle
# weighted normals, [-1, 1] box, SamplerMix, voxel_skin (original function) on a voxelisation
# by an own rasteriser (instead of pyrender, same 2-of-3-axes rule as the native code).
#
#   python -I run_ref.py prep  --mesh X.glb --out DIR --seed 1
#   python -I run_ref.py ar    --out DIR [--mode greedy|beam] [--cls articulationxl]
#   python -I run_ref.py skin  --out DIR [--skeleton DIR/skeleton.npz]
# Everything is written as .npy into DIR (inputs for the native test program and its targets).
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims"))
SRC = os.environ.get("UNIRIG_SRC", r"D:\claude\gufo-arbeit\unirig-port\unirig-src")
sys.path.insert(1, SRC)

import numpy as np  # noqa: E402
import torch  # noqa: E402

CKPT_AR = r"D:\llm-modelle\gufo\modelle\VAST-AI\UniRig\skeleton\articulation-xl_quantization_256\model.ckpt"
CKPT_SKIN = r"D:\llm-modelle\gufo\modelle\VAST-AI\UniRig\skin\articulation-xl\model.ckpt"
torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))


def save(out: Path, name: str, a):
    np.save(out / f"{name}.npy", np.ascontiguousarray(a))


# ----------------------------------------------------------------------------------------------
# mesh loading / preparation
def load_mesh(path: str):
    import trimesh
    m = trimesh.load(path, force="mesh", process=False)
    v = np.asarray(m.vertices, dtype=np.float64)
    f = np.asarray(m.faces, dtype=np.int64)
    return v, f


def weld(v: np.ndarray, f: np.ndarray):
    # exact-position weld, first occurrence keeps its order (as the native port)
    _, first, inv = np.unique(v.astype(np.float32).view(np.uint32).reshape(-1, 3), axis=0, return_index=True,
                              return_inverse=True)
    inv = inv.reshape(-1)
    order = np.argsort(first)            # new ids in order of first appearance
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    nv = v[first[order]]
    nf = rank[inv[f]]
    return nv, nf, rank[inv]             # mapping original vertex -> welded vertex


def face_normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 0, n / np.maximum(ln, 1e-300), 0.0)


def vertex_normals(v, f, fn):
    # trimesh.geometry.weighted_vertex_normals: face normals weighted by the corner angle
    acc = np.zeros_like(v)
    for c in range(3):
        a = v[f[:, (c + 1) % 3]] - v[f[:, c]]
        b = v[f[:, (c + 2) % 3]] - v[f[:, c]]
        la = np.linalg.norm(a, axis=1)
        lb = np.linalg.norm(b, axis=1)
        cosang = np.einsum('ij,ij->i', a, b) / np.maximum(la * lb, 1e-300)
        ang = np.arccos(np.clip(cosang, -1, 1))
        np.add.at(acc, f[:, c], fn * ang[:, None])
    ln = np.linalg.norm(acc, axis=1, keepdims=True)
    return np.where(ln > 0, acc / np.maximum(ln, 1e-300), 0.0)


def sample_mix(rng_seed: int, v, vn, f, fn, num_samples: int, vertex_samples: int, groups=None):
    # src.data.sampler.SamplerMix.sample with the global numpy RNG
    from src.data.sampler import sample_surface
    np.random.seed(rng_seed)
    perm = np.random.permutation(v.shape[0])
    vs = min(vertex_samples, v.shape[0])
    rest = num_samples - vs
    perm = perm[:vs]
    nv, nn = v[perm], vn[perm]
    _ = np.random.permutation(rest)
    pts, fidx, rl = sample_surface(num_samples=rest, vertices=v, faces=f, return_weight=True)
    P = np.concatenate([nv, pts], 0)
    N = np.concatenate([nn, fn[fidx]], 0)
    G = None
    if groups is not None:
        o = groups[f[fidx, 0]]
        d = groups[f[fidx, 1:]] - o[:, None, :]
        G = np.concatenate([groups[perm], (d * rl).sum(1) + o], 0)
    return P, N, G, perm, fidx, rl


def cmd_prep(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    v, f = load_mesh(a.mesh)
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)          # glTF Y-up -> Blender Z-up
    v, f, _ = weld(v, f)
    v = v.astype(np.float32).astype(np.float64)
    lo, hi = v.min(0), v.max(0)
    center = (lo + hi) / 2
    scale = np.max(hi - lo) / 2                             # AugmentAffine normalize_into [-1, 1]
    vn_ = (v - center) / scale
    fn = face_normals(vn_, f)
    vn = vertex_normals(vn_, f, fn)
    save(out, "mesh_vertices", vn_.astype(np.float32))
    save(out, "mesh_faces", f.astype(np.int32))
    save(out, "mesh_vnormals", vn.astype(np.float32))
    save(out, "mesh_fnormals", fn.astype(np.float32))
    P, N, _, _, _, _ = sample_mix(a.seed, vn_, vn, f, fn, 65536, 8192)
    save(out, "ar_points", P.astype(np.float32))
    save(out, "ar_normals", N.astype(np.float32))
    json.dump({"mesh": a.mesh, "seed": a.seed, "center": center.tolist(), "scale": float(scale),
               "vertices": int(v.shape[0]), "faces": int(f.shape[0])}, open(out / "prep.json", "w"), indent=1)
    print(f"prep: {v.shape[0]} vertices, {f.shape[0]} faces")


# ----------------------------------------------------------------------------------------------
def load_state(path, prefix="model."):
    sys.path.insert(0, str(HERE.parent))
    from safe_load import load_ckpt
    ck = load_ckpt(path)
    sd = ck["state_dict"]
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


def yaml_load(p):
    import yaml
    from box import Box
    return Box(yaml.safe_load(open(p)))


def build_tokenizer():
    from src.tokenizer.spec import TokenizerConfig
    from src.tokenizer.parse import get_tokenizer
    cfg = yaml_load(os.path.join(SRC, "configs/tokenizer/tokenizer_parts_articulationxl_256.yaml"))
    cwd = os.getcwd(); os.chdir(SRC)
    try:
        tok = get_tokenizer(TokenizerConfig.parse(cfg))
    finally:
        os.chdir(cwd)
    return tok


def build_ar():
    from src.model.unirig_ar import UniRigAR
    cfg = yaml_load(os.path.join(SRC, "configs/model/unirig_ar_350m_1024_81920_float32.yaml"))
    llm = dict(cfg.llm)
    llm.pop("_attn_implementation", None)
    tok = build_tokenizer()
    model = UniRigAR(llm=type(cfg.llm)(llm), mesh_encoder=dict(cfg.mesh_encoder), tokenizer=tok)
    for m in model.modules():   # no flash path on the CPU (same math)
        if hasattr(m, "flash"):
            m.flash = False
    sd = load_state(CKPT_AR)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("ar missing", missing, "unexpected", unexpected)
    model.eval()
    return model, tok


def cmd_ar(a):
    out = Path(a.out)
    model, tok = build_ar()
    P = torch.from_numpy(np.load(out / "ar_points.npy"))
    N = torch.from_numpy(np.load(out / "ar_normals.npy"))
    t0 = time.time()
    with torch.no_grad():
        cond = model.encode_mesh_cond(vertices=P[None], normals=N[None])
    print(f"encoder {time.time() - t0:.1f} s, cond {tuple(cond.shape)}")
    save(out, "ar_cond", cond[0].numpy())
    cls = a.cls
    gen = dict(max_new_tokens=a.max_new_tokens, num_return_sequences=1)
    if a.mode == "greedy":
        gen.update(num_beams=1, do_sample=False, repetition_penalty=3.0)
    else:
        gen.update(num_beams=15, do_sample=True, top_k=5, top_p=0.95, repetition_penalty=3.0, temperature=1.5)
    t0 = time.time()
    with torch.no_grad():
        res = model.generate(vertices=P, normals=N, cls=cls, **gen)
    print(f"generate ({a.mode}) {time.time() - t0:.1f} s, {len(res.tokens)} tokens, {res.joints.shape[0]} bones")
    ids = np.concatenate([[tok.bos], res.tokens, [tok.eos]]).astype(np.int64)
    save(out, f"ar_tokens_{a.mode}", ids.astype(np.int32))
    parents = np.array([-1 if p is None else p for p in res.parents], np.int32)
    np.savez(out / f"skeleton_{a.mode}.npz", joints=res.joints.astype(np.float32), tails=res.tails.astype(np.float32),
             parents=parents, names=np.array(res.names))
    # teacher forcing on the produced sequence: logits of every generated position
    with torch.no_grad():
        start = torch.tensor([tok.bos, tok.cls_name_to_token(cls)])
        emb = model.transformer.get_input_embeddings()
        seq = torch.from_numpy(ids[2:-1])    # generated tokens without bos/cls, without final eos
        x = torch.cat([cond, emb(start[None]), emb(seq[None])], 1)
        logits = model.transformer(inputs_embeds=x).logits[0]
        lg = logits[cond.shape[1] + 1:].numpy()   # predicts ids[2:]
    save(out, f"ar_tf_logits_{a.mode}", lg.astype(np.float32))
    print("joints", res.joints.shape, "names", res.names[:5])


# ----------------------------------------------------------------------------------------------
def voxelize(v, f, grid):
    """Inside voxel centres of [-1,1]^3 at `grid`^3: per axis the first / last surface hit along
    every column through the cell centres; a cell is inside along an axis when it lies between
    them; inside = inside along at least two axes (vertex_group.voxelization's rule)."""
    c = (np.arange(grid) * 2.0 / grid - 1.0 + 1.0 / grid)
    inside = []
    for ax in range(3):
        u, w = [d for d in range(3) if d != ax]
        lo = np.full((grid, grid), np.inf)
        hi = np.full((grid, grid), -np.inf)
        A, B, C = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        umin = np.minimum(np.minimum(A[:, u], B[:, u]), C[:, u]); umax = np.maximum(np.maximum(A[:, u], B[:, u]), C[:, u])
        wmin = np.minimum(np.minimum(A[:, w], B[:, w]), C[:, w]); wmax = np.maximum(np.maximum(A[:, w], B[:, w]), C[:, w])
        i0 = np.clip(np.ceil((umin + 1 - 1.0 / grid) * grid / 2), 0, grid).astype(np.int64)
        i1 = np.clip(np.floor((umax + 1 - 1.0 / grid) * grid / 2), -1, grid - 1).astype(np.int64)
        j0 = np.clip(np.ceil((wmin + 1 - 1.0 / grid) * grid / 2), 0, grid).astype(np.int64)
        j1 = np.clip(np.floor((wmax + 1 - 1.0 / grid) * grid / 2), -1, grid - 1).astype(np.int64)
        ni = np.maximum(i1 - i0 + 1, 0); nj = np.maximum(j1 - j0 + 1, 0)
        cnt = ni * nj
        tri = np.repeat(np.arange(f.shape[0]), cnt)
        k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        ii = i0[tri] + k // np.maximum(nj[tri], 1)
        jj = j0[tri] + k % np.maximum(nj[tri], 1)
        pu, pw = c[ii], c[jj]
        a2 = A[tri]; b2 = B[tri]; c2 = C[tri]
        d = (b2[:, u] - a2[:, u]) * (c2[:, w] - a2[:, w]) - (c2[:, u] - a2[:, u]) * (b2[:, w] - a2[:, w])
        ok = np.abs(d) > 1e-20
        l1 = ((pu - a2[:, u]) * (c2[:, w] - a2[:, w]) - (c2[:, u] - a2[:, u]) * (pw - a2[:, w])) / np.where(ok, d, 1)
        l2 = ((b2[:, u] - a2[:, u]) * (pw - a2[:, w]) - (pu - a2[:, u]) * (b2[:, w] - a2[:, w])) / np.where(ok, d, 1)
        l0 = 1 - l1 - l2
        eps = -1e-9
        hit = ok & (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
        z = l0 * a2[:, ax] + l1 * b2[:, ax] + l2 * c2[:, ax]
        ii, jj, z = ii[hit], jj[hit], z[hit]
        np.minimum.at(lo, (ii, jj), z)
        np.maximum.at(hi, (ii, jj), z)
        # inside along ax for the cell (.., ii, jj, ..) at centre c[k]
        cc = c[:, None, None]
        ins = (cc >= lo[None]) & (cc <= hi[None])          # (k, i, j) with k along ax
        # move to (x, y, z) indexing
        perm = [0, 0, 0]
        perm[ax], perm[u], perm[w] = 0, 1, 2
        inside.append(np.transpose(ins, perm))
    cnt = inside[0].astype(np.int8) + inside[1] + inside[2]
    idx = np.argwhere(cnt >= 2)
    return c[idx]


def build_skin():
    from src.model.unirig_skin import UniRigSkin
    cfg = yaml_load(os.path.join(SRC, "configs/model/unirig_skin.yaml"))
    kw = dict(cfg); kw.pop("__target__", None)
    me = dict(kw.pop("mesh_encoder")); ge = dict(kw.pop("global_encoder"))
    me["enable_flash"] = True   # shim varlen path (FP32 math)
    model = UniRigSkin(mesh_encoder=me, global_encoder=ge, **kw)
    for m in model.modules():
        if hasattr(m, "flash"):
            m.flash = False
    sd = load_state(CKPT_SKIN)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("skin missing", missing, "unexpected", unexpected)
    model.mesh_encoder.shuffle_orders = False   # fixed order z, z-trans, hilbert, hilbert-trans
    model.eval()
    return model


def cmd_skin(a):
    from src.data.vertex_group import voxel_skin
    from src.system.skin import reskin
    out = Path(a.out)
    v = np.load(out / "mesh_vertices.npy").astype(np.float64)
    f = np.load(out / "mesh_faces.npy").astype(np.int64)
    vn = np.load(out / "mesh_vnormals.npy").astype(np.float64)
    fn = np.load(out / "mesh_fnormals.npy").astype(np.float64)
    sk = np.load(a.skeleton or (out / "skeleton_greedy.npz"))
    joints, parents = sk["joints"].astype(np.float64), sk["parents"]
    J = joints.shape[0]
    t0 = time.time()
    # vertex_group.VertexGroupVoxelSkin.get_vertex_group: re-normalise (no-op here) and voxelise
    lo, hi = v.min(0), v.max(0)
    center = (lo + hi) / 2; scale = np.max(hi - lo) / 2
    nv = (v - center) / scale; nj = (joints - center) / scale
    gc = voxelize(nv, f, 196)
    save(out, "skin_grid_coords", gc.astype(np.float32))
    t1 = time.time()
    vs = voxel_skin(grid=196, grid_coords=gc, joints=nj, vertices=nv, faces=f, alpha=0.5, link_dis=0.00001,
                    grid_query=7, vertex_query=1, grid_weight=3.0, mode="square")
    vs = np.nan_to_num(vs, nan=0., posinf=0., neginf=0.)
    print(f"voxelise {t1 - t0:.1f} s ({gc.shape[0]} cells), voxel_skin {time.time() - t1:.1f} s")
    save(out, "skin_voxel_skin_mesh", vs.astype(np.float32))
    P, N, G, perm, fidx, rl = sample_mix(a.seed + 1, v, vn, f, fn, 32768, 8192, groups=vs)
    save(out, "skin_points", P.astype(np.float32)); save(out, "skin_normals", N.astype(np.float32))
    save(out, "skin_voxel_skin", G.astype(np.float32))
    save(out, "skin_joints", joints.astype(np.float32)); save(out, "skin_parents", parents.astype(np.int32))
    model = build_skin()
    feats = {}
    model.mesh_encoder.register_forward_hook(lambda m, i, o: feats.__setitem__("ptv3", o.feat.detach().clone()))
    model.global_encoder.register_forward_hook(lambda m, i, o: None)
    model.bone_encoder.register_forward_hook(lambda m, i, o: feats.__setitem__("bone", o.detach().clone()))
    model.out_proj.register_forward_hook(lambda m, i, o: feats.__setitem__("global", o.detach().clone()))
    model.feat_map.register_forward_hook(lambda m, i, o: feats.__setitem__("feat_map", o.detach().clone()))
    model.mesh_bone_attn[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("mesh_attn", o.detach().clone()))
    batch = {
        "num_bones": torch.tensor([J]), "vertices": torch.from_numpy(P[None]).float(),
        "normals": torch.from_numpy(N[None]).float(), "joints": torch.from_numpy(joints[None]).float(),
        "tails": torch.from_numpy(joints[None]).float(), "voxel_skin": torch.from_numpy(G[None]).float(),
        "parents": torch.from_numpy(parents[None]).long(), "offset": [P.shape[0]],
    }
    if a.stable_sort:   # pointcept's torch.argsort is unstable on ties (duplicate cells); the port sorts stably
        _argsort = torch.argsort
        torch.argsort = lambda x, *ar, **kw: _argsort(x, *ar, **{**kw, "stable": True})
    t0 = time.time()
    with torch.no_grad():
        skin, _ = model._get_predict(batch)
    print(f"skin network {time.time() - t0:.1f} s")
    for k, t in feats.items():
        save(out, f"skin_{k}", t.reshape(-1, t.shape[-1]).numpy().astype(np.float32))
    skin = skin[0, :, :J].numpy()
    save(out, "skin_pred", skin.astype(np.float32))
    par = [None if p < 0 else int(p) for p in parents]
    rs = reskin(sampled_vertices=P, vertices=v, parents=par, faces=f, sampled_skin=skin, sample_method="median",
                alpha=2.0, threshold=0.03)
    save(out, "skin_reskin", rs.astype(np.float32))
    print("done", skin.shape, rs.shape)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prep", "ar", "skin"])
    p.add_argument("--mesh"); p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--mode", default="greedy", choices=["greedy", "beam"])
    p.add_argument("--cls", default="articulationxl")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--skeleton")
    p.add_argument("--stable-sort", action="store_true")
    a = p.parse_args()
    {"prep": cmd_prep, "ar": cmd_ar, "skin": cmd_skin}[a.cmd](a)


if __name__ == "__main__":
    main()
