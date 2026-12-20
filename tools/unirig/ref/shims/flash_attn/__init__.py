# CPU shim of flash_attn: varlen packed attention as plain FP32 softmax attention per segment.
import torch
def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen=None, dropout_p=0.0, softmax_scale=None, **kw):
    qkv = qkv.float()
    out = torch.empty(qkv.shape[0], qkv.shape[2], qkv.shape[3])
    cu = cu_seqlens.tolist()
    for a, b in zip(cu[:-1], cu[1:]):
        q, k, v = qkv[a:b, 0], qkv[a:b, 1], qkv[a:b, 2]   # (L, H, D)
        s = torch.einsum('lhd,mhd->hlm', q, k) * softmax_scale
        p = torch.softmax(s, dim=-1)
        out[a:b] = torch.einsum('hlm,mhd->lhd', p, v)
    return out
