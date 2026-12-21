"""GLB -> GTRM mesh dump (src/models/trellis2/remesh.hpp) and topology statistics.

    python -P -E tools/trellis2/glb_to_dump.py model.glb [out.gtrm] [--stats-only]

Reads every triangle primitive of the GLB (POSITION + indices, node transforms ignored), welds
vertices with identical positions (texture seams duplicate them) and prints faces, open edges
(one face), non-manifold edges (more than two faces) and the vertex-connected components the
same way tests/models/trellis2/remesh_test.cpp counts them. Needs numpy only.
AI-assisted (Claude Code), 2026-12-21.
"""
import json
import struct
import sys

import numpy as np

COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path):
    data = open(path, "rb").read()
    magic, _version, _length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise SystemExit("not a GLB file")
    off, gltf, binary = 12, None, b""
    while off < len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk)
        elif ctype == 0x004E4942:
            binary = chunk
        off += 8 + clen

    def accessor(i):
        a = gltf["accessors"][i]
        v = gltf["bufferViews"][a["bufferView"]]
        dt = np.dtype(COMPONENT[a["componentType"]])
        n = COUNT[a["type"]]
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride", 0) or dt.itemsize * n
        raw = np.frombuffer(binary, dtype=np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * n, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, shape=(a["count"], dt.itemsize * n), strides=(stride, 1))
        return np.ascontiguousarray(rows).view(dt).reshape(a["count"], n)

    verts, faces = [], []
    base = 0
    for mesh in gltf["meshes"]:
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            p = accessor(prim["attributes"]["POSITION"]).astype(np.float32)
            idx = accessor(prim["indices"]).reshape(-1).astype(np.int64) if "indices" in prim else np.arange(len(p))
            verts.append(p)
            faces.append(idx.reshape(-1, 3) + base)
            base += len(p)
    return np.concatenate(verts), np.concatenate(faces)


def weld(v, f):
    uniq, inverse = np.unique(v, axis=0, return_inverse=True)
    return uniq.astype(np.float32), inverse.reshape(-1)[f]


def topology(v, f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = e[:, 0].astype(np.int64) * (len(v) + 1) + e[:, 1]
    _, counts = np.unique(key, return_counts=True)
    parent = np.arange(len(v))

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    for a, b in np.concatenate([f[:, [0, 1]], f[:, [0, 2]]]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    used = np.unique(f)
    comps = len({find(i) for i in used})
    return int((counts == 1).sum()), int((counts > 2).sum()), comps


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        raise SystemExit(__doc__)
    v, f = read_glb(args[0])
    v, f = weld(v, f)
    print(f"{args[0]}: {len(v)} vertices, {len(f)} faces")
    if "--stats-only" in sys.argv or len(f) <= 3_000_000:
        open_e, nonman, comps = topology(v, f)
        print(f"open edges {open_e}, non-manifold edges {nonman}, components {comps}")
    if len(args) > 1 and "--stats-only" not in sys.argv:
        with open(args[1], "wb") as out:
            out.write(b"GTRM")
            out.write(struct.pack("<II", len(v), len(f)))
            out.write(v.astype("<f4").tobytes())
            out.write(f.astype("<u4").tobytes())
        print(f"wrote {args[1]}")


if __name__ == "__main__":
    main()
