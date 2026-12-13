"""Ersatz fuer die CUDA-Erweiterung `fillhole_cpp` (fill_hole_cuda1) von Direct3D-V3, in Python.
Gleicher Ablauf wie fillhole.cpp/fillhole_kernel.cu: Randschleifen nach build_boundary_loops1,
Ohrenschnitt mit Winkelwertung (+10 fuer schon vorhandene Kanten), Kantenlaengen-Grenze;
nur vollstaendig geschlossene Schleifen werden behalten. KI-unterstuetzt (Claude Code), 13.12.2026.
"""
import math

import numpy as np
import torch


def _loops(edges):
    emap, stat = {}, {}
    for a, b in edges:
        emap.setdefault(a, []).append(b)
        stat[a] = 0
        stat[b] = 0
    visited, loops = set(), []
    for start in sorted(emap):
        if start in visited:
            continue
        loop, tv, cur, prev, nxt = [start], {start}, start, -1, -1
        visited.add(start)
        while True:
            nb = emap.get(cur, [])
            if not nb:
                break
            nxt = nb[0] if (len(nb) == 1 or prev == -1) else nb[stat[cur] % 2]
            if nxt in tv:
                break
            loop.append(nxt)
            tv.add(nxt)
            prev, cur = cur, nxt
        if nxt != loop[0]:
            stat[nxt] = stat.get(nxt, 0) + 1
            continue
        if len(loop) >= 3:
            for v in loop:
                stat[v] += 1
                visited.add(v)
            loops.append(loop)
    return loops


def _angle(p, c, n, normal):
    v1, v2 = c - p, n - c
    l1, l2 = np.linalg.norm(v1) + 1e-8, np.linalg.norm(v2) + 1e-8
    d = max(-1.0, min(1.0, -float(v1 @ v2) / (l1 * l2)))
    th = math.acos(d)
    if float(np.cross(v1, v2) @ normal) < 0:
        th = 2 * math.pi - th
    return th


def fill_hole_cuda1(vertices, faces, boundary_edges, unique_edges, max_edge_length=float("inf")):
    V = vertices.numpy().astype(np.float32)
    keys = set()
    for a, b in unique_edges.numpy().tolist():
        keys.add((min(a, b), max(a, b)))
    lim = max_edge_length * max_edge_length
    out = []
    for loop in _loops(boundary_edges.numpy().tolist()):
        if math.isfinite(lim) and any(float(((V[loop[i]] - V[loop[(i + 1) % len(loop)]]) ** 2).sum()) > lim for i in range(len(loop))):
            continue
        normal = np.zeros(3, np.float32)
        for i in range(len(loop)):
            normal += np.cross(V[loop[i]], V[loop[(i + 1) % len(loop)]])
        normal /= np.linalg.norm(normal) + 1e-12
        lp, tris, ok = list(loop), [], True
        while len(lp) > 2:
            best, bi = 1e9, -1
            r = len(lp)
            for i in range(r):
                a, c, b = lp[(i - 1) % r], lp[i], lp[(i + 1) % r]
                if math.isfinite(lim) and float(((V[a] - V[b]) ** 2).sum()) > lim:
                    continue
                s = _angle(V[a], V[c], V[b], normal)
                if (min(a, b), max(a, b)) in keys:
                    s += 10.0
                if s < best:
                    best, bi = s, i
            if bi < 0:
                ok = False
                break
            r = len(lp)
            tris.append([lp[(bi - 1) % r], lp[bi], lp[(bi + 1) % r]])
            del lp[bi]
        if ok:
            out.extend(tris)
    if not out:
        return torch.empty((0, 3), dtype=torch.int32)
    return torch.tensor(out, dtype=torch.int32)
