#!/usr/bin/env python
# Render-free checks of a rigged GLB (UniRig port). KI-unterstuetzt (Claude Code), 20.12.2026.
#   python -I check_rig.py rigged.glb [original.glb]
# Reads the GLB with plain json/numpy, checks the skin data (4 influences, normalised, joint range,
# inverse bind matrices), compares POSITION/TEXCOORD/indices/images with the original, and the
# weights: legs (no vertex > 20 % on both legs), arms vs torso, head rigid.
import json
import struct
import sys

import numpy as np

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path):
    b = open(path, "rb").read()
    assert b[:4] == b"glTF"
    pos, js, bin_ = 12, None, b""
    while pos < len(b):
        ln, ty = struct.unpack_from("<II", b, pos)
        chunk = b[pos + 8:pos + 8 + ln]
        if ty == 0x4E4F534A: js = json.loads(chunk)
        elif ty == 0x004E4942: bin_ = chunk
        pos += 8 + ((ln + 3) & ~3)
    return js, bin_


def acc(js, bin_, i):
    a = js["accessors"][i]
    bv = js["bufferViews"][a["bufferView"]]
    dt = np.dtype(COMP[a["componentType"]]); w = WIDTH[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride", dt.itemsize * w)
    n = a["count"]
    raw = np.frombuffer(bin_, np.uint8, count=stride * (n - 1) + dt.itemsize * w if n else 0, offset=off)
    out = np.empty((n, w), dt)
    for k in range(n) if stride != dt.itemsize * w else []:
        pass
    if stride == dt.itemsize * w:
        out = np.frombuffer(bin_, dt, count=n * w, offset=off).reshape(n, w)
    else:
        out = np.stack([np.frombuffer(raw[k * stride:k * stride + dt.itemsize * w].tobytes(), dt) for k in range(n)])
    return out


def node_world(js):
    nodes = js["nodes"]; parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []): parent[c] = i
    def local(n):
        if "matrix" in n: return np.array(n["matrix"], float).reshape(4, 4).T
        t = np.array(n.get("translation", [0, 0, 0]), float); q = n.get("rotation", [0, 0, 0, 1]); s = np.array(n.get("scale", [1, 1, 1]), float)
        x, y, z, w = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        M = np.eye(4); M[:3, :3] = R * s; M[:3, 3] = t
        return M
    cache = {}
    def world(i):
        if i not in cache:
            cache[i] = (world(parent[i]) if i in parent else np.eye(4)) @ local(nodes[i])
        return cache[i]
    return [world(i) for i in range(len(nodes))]


def main():
    js, bin_ = read_glb(sys.argv[1])
    W = node_world(js)
    skins = js.get("skins", [])
    assert skins, "no skin"
    sk = skins[0]
    joints = sk["joints"]; J = len(joints)
    names = [js["nodes"][j].get("name", str(j)) for j in joints]
    jidx = {n: k for k, n in enumerate(joints)}
    par = []
    for j in joints:
        p = -1
        for k, q in enumerate(joints):
            if j in js["nodes"][q].get("children", []): p = k
        par.append(p)
    head = np.array([W[j][:3, 3] for j in joints])
    ibm = acc(js, bin_, sk["inverseBindMatrices"]).reshape(J, 4, 4).transpose(0, 2, 1)
    # mesh node(s) with this skin
    mesh_nodes = [i for i, n in enumerate(js["nodes"]) if n.get("skin") is not None and "mesh" in n]
    errs = []
    for mn in mesh_nodes:
        s = js["skins"][js["nodes"][mn]["skin"]]
        I = acc(js, bin_, s["inverseBindMatrices"]).reshape(J, 4, 4).transpose(0, 2, 1)
        d = max(np.abs(W[joints[k]] @ I[k] - W[mn]).max() for k in range(J))
        errs.append(d)
    print(f"bones {J}, skins {len(skins)}, mesh nodes {len(mesh_nodes)}, max |joint*IBM - meshWorld| {max(errs):.2e}")
    print("names:", ", ".join(names))
    # gather vertices / weights (world frame)
    P, JJ, WW = [], [], []
    for mn in mesh_nodes:
        for pr in js["meshes"][js["nodes"][mn]["mesh"]]["primitives"]:
            a = pr["attributes"]
            p = acc(js, bin_, a["POSITION"]).astype(float)
            p = (W[mn] @ np.c_[p, np.ones(len(p))].T).T[:, :3]
            P.append(p); JJ.append(acc(js, bin_, a["JOINTS_0"]).astype(int)); WW.append(acc(js, bin_, a["WEIGHTS_0"]).astype(float))
    P = np.concatenate(P); JJ = np.concatenate(JJ); WW = np.concatenate(WW)
    s = WW.sum(1)
    print(f"vertices {len(P)}: weight sums {s.min():.6f}..{s.max():.6f}, joint index max {JJ.max()} (< {J}), "
          f"influences >0: mean {(WW > 0).sum(1).mean():.2f}, max {(WW > 0).sum(1).max()}")
    dense = np.zeros((len(P), J))
    for k in range(4): np.add.at(dense, (np.arange(len(P)), JJ[:, k]), WW[:, k])
    # subtrees
    children = [[c for c in range(J) if par[c] == i] for i in range(J)]
    def subtree(i):
        out, st = [], [i]
        while st:
            x = st.pop(); out.append(x); st += children[x]
        return out
    root = par.index(-1)
    y_root = head[root, 1]
    # legs: subtrees starting below the root (glTF Y up), split by sign of x
    legs = [c for c in children[root] if head[c, 1] < y_root - 0.01 and abs(head[c, 0] - head[root, 0]) > 0.01]
    left = [c for c in legs if head[c, 0] > head[root, 0]]; right = [c for c in legs if head[c, 0] < head[root, 0]]
    L = sum((subtree(c) for c in left), []); R = sum((subtree(c) for c in right), [])
    if L and R:
        wl, wr = dense[:, L].sum(1), dense[:, R].sum(1)
        both = (np.minimum(wl, wr) > 0.2).sum()
        print(f"legs: left {[names[i] for i in L]}, right {[names[i] for i in R]}")
        print(f"  vertices > 20 % on both legs: {both} ({both / len(P) * 100:.3f} %)")
    # spine: from the root, the upward child whose subtree reaches highest (head chain)
    def top_y(i): return max(head[k, 1] for k in subtree(i))
    spine, x = [root], root
    while True:
        up = [c for c in children[x] if head[c, 1] > head[x, 1] and c not in L + R]
        if not up: break
        x = max(up, key=top_y); spine.append(x)
    arms = [c for i in spine for c in children[i] if c not in spine and c not in L + R]
    torso = spine[:-1]
    print(f"spine {[names[i] for i in spine]}; arm roots {[names[c] for c in arms]}")
    # nearest bone segment (joint -> child joint, leaves: joint itself) for every vertex
    segs = [(i, c) for i in range(J) for c in children[i]] + [(i, i) for i in range(J) if not children[i]]
    A = head[[a for a, _ in segs]]; B = head[[b for _, b in segs]]
    best = np.full(len(P), np.inf); owner = np.zeros(len(P), int)
    for k in range(len(segs)):
        ab = B[k] - A[k]; t = np.clip(((P - A[k]) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d = np.linalg.norm(P - (A[k] + t[:, None] * ab), axis=1)
        m = d < best; best[m] = d[m]; owner[m] = segs[k][0]
    wt = dense[:, torso].sum(1)
    for a in arms:
        st = subtree(a)
        lower = [i for i in st if par[i] in st and par[par[i]] in st] if len(st) > 2 else st   # beyond the upper arm
        sel = np.isin(owner, lower)
        wa = dense[:, st].sum(1)
        print(f"  arm {names[a]} ({len(st)} bones): vertices nearest to forearm/hand bones {[names[i] for i in lower]}: {sel.sum()}, "
              f"torso weight > 20 %: {(sel & (wt > 0.2)).sum()}, arm weight > 80 %: {((wa > 0.8) & sel).sum()}")
    # head: vertices nearest to the head bone (last spine joint) and above it
    top = spine[-1]
    armset = sum((subtree(a) for a in arms), [])
    sel = (P[:, 1] > head[top, 1]) & ~np.isin(owner, armset)
    if sel.any():
        hw = dense[sel][:, subtree(top)].sum(1)
        mx = dense[sel].max(1)
        print(f"head: {sel.sum()} vertices above {names[top]} (not nearest to an arm bone): head weight >= 0.95 for {(hw >= 0.95).mean() * 100:.1f} %, "
              f">= 0.8 for {(hw >= 0.8).mean() * 100:.1f} %, min {hw.min():.3f}; one bone >= 0.9 for {(mx >= 0.9).mean() * 100:.1f} %")
        low = sel & (dense[:, subtree(top)].sum(1) < 0.95)
        if low.any():
            other = dense[low].sum(0); other[subtree(top)] = 0
            o = np.argsort(-other)[:3]
            print("  weight below 0.95 goes to:", ", ".join(f"{names[i]} ({other[i] / low.sum():.2f})" for i in o),
                  f"; height of these vertices above the head joint: {np.percentile(P[low, 1] - head[top, 1], [50, 95])}")
    # original comparison
    if len(sys.argv) > 2:
        o, ob = read_glb(sys.argv[2])
        same = True
        for mi, m in enumerate(o["meshes"]):
            for pi, pr in enumerate(m["primitives"]):
                for k, ai in pr["attributes"].items():
                    a1 = acc(o, ob, ai); a2 = acc(js, bin_, js["meshes"][mi]["primitives"][pi]["attributes"][k])
                    same &= np.array_equal(a1, a2)
                if "indices" in pr:
                    same &= np.array_equal(acc(o, ob, pr["indices"]), acc(js, bin_, js["meshes"][mi]["primitives"][pi]["indices"]))
        imgs = len(o.get("images", [])), len(js.get("images", []))
        mats = o.get("materials") == js.get("materials")
        print(f"original attributes/indices identical: {same}; images {imgs[0]} -> {imgs[1]}; materials identical: {mats}")


if __name__ == "__main__":
    main()
