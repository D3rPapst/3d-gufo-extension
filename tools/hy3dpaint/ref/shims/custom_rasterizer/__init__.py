# CPU stand-in for custom_rasterizer (Hunyuan3D-2.1 hy3dpaint): rasterize() calls the original CPU
# rasteriser functions (built by build_ref_ext.py into cr_cpu.dll), interpolate() is a copy of
# custom_rasterizer/render.py. KI-unterstuetzt (Claude Code), 20.12.2026.
import ctypes
import os

import numpy as np
import torch

_dll = ctypes.CDLL(os.path.join(os.environ["HY3D_REF_BUILD"], "cr_cpu.dll"))
_fp = ctypes.POINTER(ctypes.c_float)
_ip = ctypes.POINTER(ctypes.c_int)
_dll.cr_rasterize.argtypes = [_fp, _ip, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, _ip, _fp]


def rasterize(pos, tri, resolution, clamp_depth=torch.zeros(0), use_depth_prior=0):
    assert use_depth_prior == 0
    V = np.ascontiguousarray(pos[0].detach().float().cpu().numpy())
    F = np.ascontiguousarray(tri.detach().cpu().numpy().astype(np.int32))
    width, height = int(resolution[1]), int(resolution[0])
    find = np.zeros((height, width), np.int32)
    bary = np.zeros((height, width, 3), np.float32)
    _dll.cr_rasterize(V.ctypes.data_as(_fp), F.ctypes.data_as(_ip), V.shape[0], F.shape[0], width, height,
                      ctypes.c_float(1e-6), find.ctypes.data_as(_ip), bary.ctypes.data_as(_fp))
    return torch.from_numpy(find).to(pos.device), torch.from_numpy(bary).to(pos.device)


def interpolate(col, findices, barycentric, tri):
    f = findices - 1 + (findices == 0)
    vcol = col[0, tri.long()[f.long()]]
    result = barycentric.view(*barycentric.shape, 1) * vcol
    result = torch.sum(result, axis=-2)
    return result.view(1, *result.shape)
