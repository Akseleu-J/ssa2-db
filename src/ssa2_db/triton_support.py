"""Triton fused kernel for the SSA2-DB support attention.

Computes exact causal-support attention for one query block per program:
loads the [BQ, D] query tile once, iterates the concatenated support
(KT = local window + selected compressed tokens) in BLOCK_N key tiles, and
keeps a running (max, denom, accumulator) online-softmax state — the full
[BQ, KT] score matrix is never materialized. Mathematically identical to the
``math`` backend (fp32 IEEE dots, fp32 online softmax); the first launch
compiles for the device, so run the conformance check once per session.

Shapes are fixed by DBConfig: BQ=query_block, D=head_dim, KT=W+kappa*BC,
KT % BLOCK_N == 0.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU/local environments
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def triton_available() -> bool:
    return TRITON_AVAILABLE


if TRITON_AVAILABLE:

    @triton.jit
    def _support_attn_kernel(
        Q, K, V, B, O,
        sq_p, sq_g, sq_m, sq_d,
        sk_p, sk_n, sk_d,
        sv_p, sv_n, sv_d,
        sb_p, sb_m, sb_n,
        so_p, so_g, so_m, so_d,
        scale,
        GROUP: tl.constexpr, BM: tl.constexpr, KT: tl.constexpr,
        D: tl.constexpr, BN: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        for g in range(GROUP):
            q_ptrs = Q + pid * sq_p + g * sq_g + offs_m[:, None] * sq_m + offs_d[None, :] * sq_d
            q = tl.load(q_ptrs)
            m_i = tl.full([BM], float("-inf"), tl.float32)
            l_i = tl.zeros([BM], tl.float32)
            acc = tl.zeros([BM, D], tl.float32)
            for n0 in range(0, KT, BN):
                offs_n = n0 + tl.arange(0, BN)
                k_ptrs = K + pid * sk_p + offs_n[:, None] * sk_n + offs_d[None, :] * sk_d
                k_t = tl.load(k_ptrs)
                v_t = tl.load(V + pid * sv_p + offs_n[:, None] * sv_n + offs_d[None, :] * sv_d)
                b_ptrs = B + pid * sb_p + offs_m[:, None] * sb_m + offs_n[None, :] * sb_n
                bias = tl.load(b_ptrs).to(tl.float32)
                s = tl.dot(q, tl.trans(k_t)).to(tl.float32) * scale + bias
                m_new = tl.maximum(m_i, tl.max(s, 1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.exp(m_i - m_safe)
                p = tl.exp(s - m_safe[:, None])
                l_i = l_i * alpha + tl.sum(p, 1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_t.dtype), v_t)
                m_i = m_new
            acc = acc / l_i[:, None]
            o_ptrs = O + pid * so_p + g * so_g + offs_m[:, None] * so_m + offs_d[None, :] * so_d
            tl.store(o_ptrs, acc)

    def _launch(q6, k_cat, v_cat, bias, scale):
        """Raw fused-kernel launch (no autograd). Same contract as the docstring
        of support_attention_triton."""
        if not TRITON_AVAILABLE:
            raise RuntimeError("triton is not installed")
        B, Hkv, G, NBq, BM, D = q6.shape
        KT = k_cat.shape[3]
        BN = 64
        if KT % BN != 0:
            raise ValueError(f"support length {KT} must be a multiple of {BN}")
        P = B * Hkv * NBq
        # q6 is [B, Hkv, G, NBq, BM, D]: G sits BETWEEN Hkv and NBq, so a plain
        # reshape would interleave queries — permute NBq next to Hkv first.
        qf = q6.permute(0, 1, 3, 2, 4, 5).reshape(P, G, BM, D).contiguous()
        kf = k_cat.reshape(P, KT, D).contiguous()
        vf = v_cat.reshape(P, KT, D).contiguous()
        bf = bias.reshape(P, BM, KT).to(torch.bfloat16).contiguous()
        o = torch.empty(P, G, BM, D, device=q6.device, dtype=torch.float32)
        grid = (P,)
        _support_attn_kernel[grid](
            qf, kf, vf, bf, o,
            qf.stride(0), qf.stride(1), qf.stride(2), qf.stride(3),
            kf.stride(0), kf.stride(1), kf.stride(2),
            vf.stride(0), vf.stride(1), vf.stride(2),
            bf.stride(0), bf.stride(1), bf.stride(2),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            float(scale),
            GROUP=G, BM=BM, KT=KT, D=D, BN=BN,
            num_warps=4, num_stages=1,
        )
        return o.view(B, Hkv, NBq, G, BM, D).permute(0, 1, 3, 2, 4, 5).contiguous()

    class _SupportAttnFn(torch.autograd.Function):
        """Autograd bridge for the fused kernel.

        The kernel writes into torch.empty — its output is detached from the
        graph, so without this wrapper NO gradient reaches the K/V compressors
        on the triton backend (the db07 flat-KL root cause; the v23/v24 'triton'
        runs actually trained on the math backend because the notebook override
        replaced cfg without re-converting the student). The backward recomputes
        the exact fp32 softmax on the gathered support and applies the standard
        softmax-attention gradients:
            dV = W^T dO;  dlogit = W . (dO V^T - <dO V^T, W>);  dK = scale dlogit^T q;  dQ = scale dlogit K
        """

        @staticmethod
        def forward(ctx, q6, k_cat, v_cat, bias, scale):
            out = _launch(q6, k_cat, v_cat, bias, scale)
            ctx.save_for_backward(q6, k_cat, v_cat, bias)
            ctx.scale = float(scale)
            return out

        @staticmethod
        def backward(ctx, dO):
            q6, k_cat, v_cat, bias = ctx.saved_tensors
            scale = ctx.scale
            qg = q6.to(torch.float32)
            kf = k_cat.to(torch.float32)
            vf = v_cat.to(torch.float32)
            go = dO.to(torch.float32)
            logits = torch.einsum("bhgqmd,bhqnd->bhgqmn", qg, kf) * scale + bias.unsqueeze(2)
            w = torch.softmax(logits, dim=-1)
            need_q = ctx.needs_input_grad[0]
            grad_k = grad_v = None
            if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
                dw = torch.einsum("bhgqmd,bhqnd->bhgqmn", go, vf)
                dlog = w * (dw - (dw * w).sum(-1, keepdim=True))
                if ctx.needs_input_grad[2]:
                    grad_v = torch.einsum("bhgqmn,bhgqmd->bhqnd", w, go)
                if ctx.needs_input_grad[1]:
                    grad_k = scale * torch.einsum("bhgqmn,bhgqmd->bhqnd", dlog, qg)
            grad_q = scale * torch.einsum("bhgqmn,bhqnd->bhgqmd", dlog, kf) if need_q else None
            return grad_q, grad_k, grad_v, None, None

    def support_attention_triton(q6, k_cat, v_cat, bias, scale):
        """Fused exact attention over the gathered support (autograd-aware).

        q6:   [B, Hkv, G, NBq, BM, D] queries (bf16/fp32)
        k_cat/v_cat: [B, Hkv, NBq, KT, D] gathered support (same dtype)
        bias: [B, Hkv, NBq, BM, KT] fp32 additive mask (0 / -inf)
        Returns fp32 [B, Hkv, G, NBq, BM, D]; gradients flow to q6/k_cat/v_cat.
        """
        return _SupportAttnFn.apply(q6, k_cat, v_cat, bias, scale)

else:  # pragma: no cover

    def support_attention_triton(*args, **kwargs):
        raise RuntimeError("triton is not installed")
