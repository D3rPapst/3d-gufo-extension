# CPU shim of flash_attn.modules.mha.MHA (cross_attn=True): Wq, Wkv ((two h d) layout), out_proj.
import math, torch
from torch import nn
class MHA(nn.Module):
    def __init__(self, embed_dim, num_heads, cross_attn=False, qkv_proj_bias=True, out_proj_bias=True, **kw):
        super().__init__()
        assert cross_attn
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.head_dim = embed_dim // num_heads
        self.Wq = nn.Linear(embed_dim, embed_dim, bias=qkv_proj_bias)
        self.Wkv = nn.Linear(embed_dim, 2 * embed_dim, bias=qkv_proj_bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=out_proj_bias)
    def forward(self, x, x_kv=None, **kw):
        B, L, _ = x.shape
        S = x_kv.shape[1]
        h, d = self.num_heads, self.head_dim
        q = self.Wq(x).view(B, L, h, d)
        kv = self.Wkv(x_kv).view(B, S, 2, h, d)
        k, v = kv[:, :, 0], kv[:, :, 1]
        s = torch.einsum('blhd,bshd->bhls', q, k) / math.sqrt(d)
        o = torch.einsum('bhls,bshd->blhd', torch.softmax(s, -1), v).reshape(B, L, h * d)
        return self.out_proj(o)
