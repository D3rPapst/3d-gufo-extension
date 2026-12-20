# CPU shim of spconv.pytorch: SubMConv3d (submanifold, out rows = in rows) and SparseConvTensor.
# Duplicate voxels: the lowest row index of a voxel wins the hash (every duplicate reads it,
# also for the centre tap), which is how spconv's hash lookup behaves up to the winner choice.
# Weight layout (out, kx, ky, kz, in) like spconv 2.x; tap (a,b,c) reads voxel x + (a-r, b-r, c-r).
import torch
from torch import nn
from . import modules
class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size):
        self.features, self.indices, self.spatial_shape, self.batch_size = features, indices, spatial_shape, batch_size
        self.indice_dict = {}
    def replace_feature(self, f):
        t = SparseConvTensor(f, self.indices, self.spatial_shape, self.batch_size)
        t.indice_dict = self.indice_dict
        return t
def neighbour_table(indices, k):
    r = k // 2
    idx = indices.long()
    key = ((idx[:, 0] * 4096 + idx[:, 1]) * 4096 + idx[:, 2]) * 4096 + idx[:, 3]
    order = torch.argsort(key, stable=True)
    skey = key[order]
    # winner of each voxel = lowest row index (stable sort keeps the first)
    offs = [(a - r, b - r, c - r) for a in range(k) for b in range(k) for c in range(k)]
    table = torch.full((idx.shape[0], len(offs)), -1, dtype=torch.long)
    for t, (dx, dy, dz) in enumerate(offs):
        q = ((idx[:, 0] * 4096 + idx[:, 1] + dx) * 4096 + idx[:, 2] + dy) * 4096 + idx[:, 3] + dz
        pos = torch.searchsorted(skey, q)
        pos = pos.clamp(max=skey.numel() - 1)
        hit = skey[pos] == q
        table[hit, t] = order[pos[hit]]
    return table
class SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, bias=True, indice_key=None, **kw):
        super().__init__()
        self.k = kernel_size
        self.weight = nn.Parameter(torch.zeros(out_channels, kernel_size, kernel_size, kernel_size, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.indice_key = indice_key
    def forward(self, x):
        key = ('nb', self.k)
        if key not in x.indice_dict:
            x.indice_dict[key] = neighbour_table(x.indices, self.k)
        table = x.indice_dict[key]
        f = x.features.float()
        n, ci = f.shape
        w = self.weight.reshape(self.weight.shape[0], -1, ci)   # (out, taps, in)
        out = torch.zeros(n, w.shape[0])
        for t in range(table.shape[1]):
            m = table[:, t] >= 0
            if m.any():
                out[m] += f[table[m, t]] @ w[:, t, :].T
        if self.bias is not None:
            out += self.bias
        return x.replace_feature(out)
