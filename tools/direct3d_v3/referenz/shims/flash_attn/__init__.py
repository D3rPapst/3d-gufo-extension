# flash-attn-Ersatz fuer die Direct3D-V3-Probe (Kopie aus hi3d/probe) (Windows/ROCm): nur die zwei varlen-Funktionen,
# die Direct3D-V3 aufruft, ueber torch.nn.functional.scaled_dot_product_attention.
# KI-unterstuetzt (Claude Code), 29.11.2026.
#
# Layout wie flash-attn 2.x:
#   flash_attn_varlen_qkvpacked_func(qkv [T, 3, H, D], cu_seqlens [S+1] int32, max_seqlen,
#                                    dropout_p=0, softmax_scale=None, causal=False) -> [T, H, D]
#   flash_attn_varlen_kvpacked_func(q [Tq, H, D], kv [Tk, 2, H, D], cu_q, cu_k, max_q, max_k,
#                                   dropout_p=0, softmax_scale=None, causal=False) -> [Tq, H, D]
# Segmente gleicher Laenge werden gebuendelt (Decoder-Fenster mit 48 Punkten);
# lange Segmente (Transformer, ~30 000 Token) werden ueber Abfrage-Bloecke gerechnet,
# damit auch der Mathe-Pfad von SDPA nie eine volle N x N-Matrix anlegt.
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

__version__ = "2.7.4+hi3d-sdpa-shim"

# Obergrenze fuer die Score-Matrix je SDPA-Aufruf (MB, fp32 gerechnet).
_SCORE_MB = int(os.environ.get("HI3D_ATTN_SCORE_MB", "1024"))

STATS = {"calls": 0, "segments": 0}


# Je (Geraet, dtype, Kopfgroesse): gibt es einen speichersparenden SDPA-Kern (Flash/
# Efficient, z. B. AOTriton auf ROCm)? Dann ohne Abfrage-Blockung rechnen.
_FAST = {}
_FORCE_CHUNK = os.environ.get("HI3D_ATTN_FORCE_CHUNK", "0") == "1"


def _fast_ok(q):
    if q.device.type != "cuda" or _FORCE_CHUNK:
        return False
    key = (str(q.device), q.dtype, q.shape[-1])
    if key not in _FAST:
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            t = torch.randn(1, 2, 64, q.shape[-1], device=q.device, dtype=q.dtype)
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                r = F.scaled_dot_product_attention(t, t, t)
            ref = F.scaled_dot_product_attention(t.float(), t.float(), t.float())
            _FAST[key] = bool(torch.isfinite(r).all()) and float((r.float() - ref).abs().max()) < 1e-2
        except Exception as e:  # kein passender Kern
            _FAST[key] = False
            print(f"[flash_attn-Ersatz] kein Flash/Efficient-SDPA fuer {key}: {type(e).__name__}", flush=True)
        print(f"[flash_attn-Ersatz] SDPA {key}: {'Flash/Efficient' if _FAST[key] else 'Mathe-Pfad, in Bloecken'}", flush=True)
    return _FAST[key]


def _sdpa(q, k, v, scale):
    """q [B, H, Lq, D], k/v [B, H, Lk, D]; blockt ueber B und Lq nach _SCORE_MB."""
    b, h, lq, _ = q.shape
    lk = k.shape[2]
    if _fast_ok(q):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                return F.scaled_dot_product_attention(q, k, v, scale=scale)
        except RuntimeError as e:
            _FAST[(str(q.device), q.dtype, q.shape[-1])] = False
            print(f"[flash_attn-Ersatz] Flash/Efficient fehlgeschlagen ({str(e)[:120]}), nehme Mathe-Pfad", flush=True)
    per_row = h * lk * 4  # Bytes je Abfragezeile und Batch-Element
    budget = _SCORE_MB * 1024 * 1024
    if b * lq * per_row <= budget:
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    out = torch.empty_like(q)
    if lq * per_row <= budget:
        step_b = max(1, budget // (lq * per_row))
        for s in range(0, b, step_b):
            e = min(b, s + step_b)
            out[s:e] = F.scaled_dot_product_attention(q[s:e], k[s:e], v[s:e], scale=scale)
        return out
    step_q = max(16, budget // per_row)
    for bi in range(b):
        for s in range(0, lq, step_q):
            e = min(lq, s + step_q)
            out[bi:bi + 1, :, s:e] = F.scaled_dot_product_attention(
                q[bi:bi + 1, :, s:e], k[bi:bi + 1], v[bi:bi + 1], scale=scale
            )
    return out


def _segments(cu):
    cu = cu.to("cpu", torch.int64)
    return cu[:-1].tolist(), (cu[1:] - cu[:-1]).tolist()


def _varlen(q, k, v, cu_q, cu_k, scale):
    """q [Tq, H, D], k/v [Tk, H, D] -> [Tq, H, D]; Segmente nach Laenge gebuendelt."""
    STATS["calls"] += 1
    starts_q, lens_q = _segments(cu_q)
    starts_k, lens_k = _segments(cu_k)
    STATS["segments"] += len(lens_q)
    out = torch.empty_like(q)
    if len(lens_q) == 1:
        sq, lq_ = starts_q[0], lens_q[0]
        sk, lk_ = starts_k[0], lens_k[0]
        qq = q[sq:sq + lq_].transpose(0, 1).unsqueeze(0)
        kk = k[sk:sk + lk_].transpose(0, 1).unsqueeze(0)
        vv = v[sk:sk + lk_].transpose(0, 1).unsqueeze(0)
        out[sq:sq + lq_] = _sdpa(qq, kk, vv, scale)[0].transpose(0, 1)
        return out
    # Gruppen gleicher (Lq, Lk) zusammen rechnen; in der Probe sind Q- und K-Segmente
    # entweder identisch (Selbst-Attention) oder K hat feste Laenge (Kreuz-Attention).
    groups = {}
    for i, (lq_, lk_) in enumerate(zip(lens_q, lens_k)):
        groups.setdefault((lq_, lk_), []).append(i)
    dev = q.device
    for (lq_, lk_), ids in groups.items():
        if lq_ == 0:
            continue
        sq = torch.tensor([starts_q[i] for i in ids], device=dev)
        sk = torch.tensor([starts_k[i] for i in ids], device=dev)
        iq = (sq[:, None] + torch.arange(lq_, device=dev)[None]).reshape(-1)
        ik = (sk[:, None] + torch.arange(lk_, device=dev)[None]).reshape(-1)
        g = len(ids)
        qq = q.index_select(0, iq).reshape(g, lq_, *q.shape[1:]).transpose(1, 2)
        kk = k.index_select(0, ik).reshape(g, lk_, *k.shape[1:]).transpose(1, 2)
        vv = v.index_select(0, ik).reshape(g, lk_, *v.shape[1:]).transpose(1, 2)
        res = _sdpa(qq, kk, vv, scale).transpose(1, 2).reshape(g * lq_, *q.shape[1:])
        out.index_copy_(0, iq, res)
        del qq, kk, vv, res, iq, ik
    return out


def flash_attn_varlen_qkvpacked_func(
    qkv, cu_seqlens, max_seqlen=None, dropout_p=0.0, softmax_scale=None, causal=False, **_
):
    if causal:
        raise NotImplementedError("causal wird in Direct3D-V3 nicht benutzt")
    if dropout_p:
        raise NotImplementedError("dropout wird in der Inferenz nicht benutzt")
    q, k, v = qkv.unbind(dim=1)
    return _varlen(q, k, v, cu_seqlens, cu_seqlens, softmax_scale)


def flash_attn_varlen_kvpacked_func(
    q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None,
    dropout_p=0.0, softmax_scale=None, causal=False, **_
):
    if causal:
        raise NotImplementedError("causal wird in Direct3D-V3 nicht benutzt")
    if dropout_p:
        raise NotImplementedError("dropout wird in der Inferenz nicht benutzt")
    k, v = kv.unbind(dim=1)
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False, **_):
    """qkv [B, N, 3, H, D] -> [B, N, H, D] (Direct3D-V3: alle Fenster gleich lang)."""
    if causal or dropout_p:
        raise NotImplementedError("causal/dropout nicht benutzt")
    q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
    return _sdpa(q, k, v, softmax_scale).transpose(1, 2)
