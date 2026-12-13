"""Ersatz fuer die CUDA-Erweiterung `cudavoxelize` von Direct3D-V3 (reines torch).

voxelize(vertices [V,3] f32 in [-0.5,0.5], faces [F,3] i32, voxel [dim^3] bool, n, dim, threshold):
setzt voxel[i*dim*dim + j*dim + k] fuer jeden Wuerfel [i/(dim-1)-0.5, (i+1)/(dim-1)-0.5]^3, den ein
Dreieck schneidet (Trennachsentest mit 13 Achsen wie voxel_kernel.cu). Der Kern sucht im um
int(threshold+1) Voxel erweiterten Hüllquader; ein Wuerfel ausserhalb des Hüllquaders +-1 kann das
Dreieck nicht schneiden, darum wird hier nur +-1 abgesucht (gleiches Ergebnis, bis auf Rundung).
Grosse Dreiecke werden vorher an der laengsten Kante halbiert (wie ComfyUI), damit die
Kandidatenzahl der Flaeche folgt. Rechnung in Gittereinheiten g = (v + 0.5) * (dim - 1).
KI-unterstuetzt (Claude Code), 13.12.2026.
"""
import torch

CHUNK = 1 << 22
MAX_EDGE = 4.0


def _overlap(v0, v1, v2):
    hit = ((torch.minimum(torch.minimum(v0, v1), v2) <= 0.5) & (torch.maximum(torch.maximum(v0, v1), v2) >= -0.5)).all(1)
    e0, e1, e2 = v1 - v0, v2 - v1, v0 - v2
    for e in (e0, e1, e2):
        z = torch.zeros_like(e[:, 0])
        for axis in (torch.stack([z, -e[:, 2], e[:, 1]], 1), torch.stack([e[:, 2], z, -e[:, 0]], 1),
                     torch.stack([-e[:, 1], e[:, 0], z], 1)):
            p = torch.stack([(v0 * axis).sum(1), (v1 * axis).sum(1), (v2 * axis).sum(1)], 1)
            r = 0.5 * axis.abs().sum(1)
            hit &= (p.min(1).values <= r) & (p.max(1).values >= -r)
    n = torch.cross(e0, e1, dim=1)
    p = torch.stack([(v0 * n).sum(1), (v1 * n).sum(1), (v2 * n).sum(1)], 1)
    r = 0.5 * n.abs().sum(1)
    return hit & (p.min(1).values <= r) & (p.max(1).values >= -r)


def voxelize(vertices, faces, voxel, n, dim, threshold=8.0):
    tris = ((vertices.float() + 0.5) * (dim - 1))[faces[:n].long()]
    while True:
        lengths = (tris.roll(-1, 1) - tris).norm(dim=-1)
        longest = lengths.argmax(1)
        big = lengths.gather(1, longest[:, None])[:, 0] > MAX_EDGE
        if not big.any():
            break
        c = (longest[big][:, None] + torch.arange(3, device=tris.device)) % 3
        t = tris[big].gather(1, c[:, :, None].expand(-1, -1, 3))
        m = (t[:, 0] + t[:, 1]) / 2
        tris = torch.cat([tris[~big], torch.stack([t[:, 0], m, t[:, 2]], 1), torch.stack([m, t[:, 1], t[:, 2]], 1)])
    lo = (tris.amin(1).floor() - 1).clamp(0, dim - 1).long()
    hi = tris.amax(1).floor().clamp(0, dim - 1).long()
    ext = hi - lo + 1
    pairs = ext.prod(1)
    ends = pairs.cumsum(0)
    total = int(ends[-1])
    start_t = 0
    while start_t < len(tris):
        base = int(ends[start_t - 1]) if start_t else 0
        stop_t = int(torch.searchsorted(ends, torch.tensor(base + CHUNK, device=ends.device), right=True))
        stop_t = max(stop_t, start_t + 1)
        idx = torch.arange(start_t, stop_t, device=tris.device).repeat_interleave(pairs[start_t:stop_t])
        local = torch.arange(idx.shape[0], device=tris.device) - (ends[idx] - pairs[idx] - base)
        e = ext[idx]
        vox = lo[idx] + torch.stack([local // (e[:, 1] * e[:, 2]), local // e[:, 2] % e[:, 1], local % e[:, 2]], 1)
        rel = tris[idx] - (vox.float() + 0.5)[:, None]
        vox = vox[_overlap(rel[:, 0], rel[:, 1], rel[:, 2])]
        voxel[(vox[:, 0] * dim + vox[:, 1]) * dim + vox[:, 2]] = True
        start_t = stop_t
    del total
