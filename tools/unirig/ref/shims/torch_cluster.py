# CPU shim: farthest point sampling like torch_cluster.fps (random_start=False starts at index 0),
# FP32 squared distances summed x+y+z, first maximum wins (as the native port).
import torch
def fps(pos, batch=None, ratio=0.5, random_start=False):
    assert not random_start
    n = pos.shape[0]
    m = int(torch.ceil(torch.tensor(n * ratio)).item())
    idx = torch.empty(m, dtype=torch.long)
    p = pos.float()
    dist = torch.full((n,), float('inf'), dtype=torch.float32)
    cur = 0
    for i in range(m):
        idx[i] = cur
        d = p - p[cur]
        d = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
        dist = torch.minimum(dist, d)
        cur = int(torch.argmax(dist).item())
    return idx
