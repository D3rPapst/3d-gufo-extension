# CPU shim of torch_scatter.segment_csr (min / max / mean / sum).
import torch
def segment_csr(src, indptr, reduce="sum"):
    out = []
    for i in range(indptr.numel() - 1):
        s = src[int(indptr[i]):int(indptr[i + 1])]
        if reduce == "min": out.append(s.min(0).values)
        elif reduce == "max": out.append(s.max(0).values)
        elif reduce == "mean": out.append(s.mean(0))
        else: out.append(s.sum(0))
    return torch.stack(out)
