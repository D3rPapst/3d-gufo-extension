# Zaehlt die Token je Stufe fuer ein grobes Netz (CPU, Shim-Voxelisierung). KI-unterstuetzt, 13.12.2026.
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "shims")); import os; sys.path.insert(1, os.environ.get("DIRECT3D_V3_CODE", r"D:\claude\gufo-arbeit\3d-port\direct3d-v3-src\code-9429fd8"))
import numpy as np, torch, trimesh
from direct3d.utils.voxelization import mesh_patches
m = trimesh.load(sys.argv[1], force="mesh", process=False)
v = torch.tensor(np.asarray(m.vertices), dtype=torch.float32); f = torch.tensor(np.asarray(m.faces), dtype=torch.int32)
for res in (512, 1024, 1536):
    t = time.time(); c = mesh_patches(v, f, res, 8, 10**9)
    print(res, len(c), f"{time.time()-t:.1f}s", flush=True)
