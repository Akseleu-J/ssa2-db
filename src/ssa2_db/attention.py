"""SSA2-DB sparse attention core: local window + two-level routed banks.

Pipeline per prefill call (one decoder layer):

  1. compress post-RoPE K/V 4:1 (``CSACompressor``),
  2. ``DynamicBankManager.ingest`` archives compressed tokens into
     saturation-closed banks,
  3. ``BankRouter`` picks the top-N strictly-past banks per query block,
  4. ``SSARouter`` picks kappa compressed blocks inside them (second-cumulant
     scores, jonsmirl/ssa §4.2 convention),
  5. selected compressed K/V are concatenated with the exact local window and
     attended with exact fp32 softmax over that support.

Queries share one routing decision per ``query_block`` positions, and the
selection is shared across the query heads of each KV group. Causality is
exact: compressed tokens are keyed by the raw end position they summarize, and
only banks/blocks ending before the query block can be selected; the final
attention mask enforces position-level causality on top. Routing selections are
nondifferentiable; gathered K/V keep their gradients.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .banks import DynamicBankManager
from .compressor import CSACompressor, SoftmaxCompressor
from .config import DBConfig
from .routers import BankRouter, IndexerBankRouter, QuestBoundRouter, SeerBankRouter, SSARouter, TriadicBankRouter
from .triton_support import support_attention_triton, triton_available


class SSA2DBLayerModules(nn.Module):
    """Per-layer trainable pieces of SSA2-DB, attached to ``Qwen2Attention.ssa2``.

    Trainable in the MVP: the K/V compressors. ``router_q`` starts at identity;
    it only affects nondifferentiable selection, so it learns nothing from the
    output distillation loss alone (routing supervision is phase 2).
    """

    def __init__(self, config: DBConfig, num_kv_heads: int, head_dim: int, num_heads: int):
        super().__init__()
        if num_heads % num_kv_heads:
            raise ValueError("query heads must be a multiple of KV heads")
        self.config = config
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        if config.csa_mode == "softmax2":
            self.comp_k = SoftmaxCompressor(num_kv_heads, head_dim, config.csa_stride)
            self.comp_v = SoftmaxCompressor(num_kv_heads, head_dim, config.csa_stride)
        else:
            self.comp_k = CSACompressor(num_kv_heads, head_dim, config.csa_stride, gated=config.csa_gate)
            self.comp_v = CSACompressor(num_kv_heads, head_dim, config.csa_stride, gated=config.csa_gate)
        # Attention sink (V4 Eq 27): per-Q-head logit in the support softmax
        # denominator. Init -20 so exp(sink) ~ 0 -> exactly the baseline softmax
        # at initialization; it learns to absorb unselected global mass.
        # init 0 (exp=1): at -20 the sink gradient vanishes with exp(sink) and the
        # parameter never activates (db14: sink == baseline after 1500 steps).
        # init 0 adds one constant to the softmax denominator — harmless noise.
        self.sink_logit = nn.Parameter(torch.zeros(num_heads)) if config.attn_sink else None
        # CCQ (GDN3 C1): query correction by the archive key covariance before
        # level-1 scoring. Lambda per Q-head, init -20 -> sigmoid ~ 0 -> exact
        # identity at initialization; it learns only through routing supervision.
        # init 0 (lambda = 0.5): at -20 the sigmoid parameter is self-dead
        # (gradient ~2e-9), the same failure mode the old sink init had (audit F3).
        self.ccq_lambda = nn.Parameter(torch.zeros(num_heads)) if config.ccq else None
        self.router_q = nn.Parameter(torch.zeros(num_heads, head_dim, head_dim))
        with torch.no_grad():
            self.router_q.copy_(torch.eye(head_dim).expand(num_heads, head_dim, head_dim))
        self.bank_manager = DynamicBankManager(config)
        if config.bank_score == "triadic":
            self.bank_router = TriadicBankRouter(head_dim)
        elif config.bank_score == "indexer":
            self.bank_router = IndexerBankRouter(head_dim)
        elif config.bank_score == "seer":
            self.bank_router = SeerBankRouter(head_dim)
        elif config.bank_score == "quest":
            self.bank_router = QuestBoundRouter()
        else:
            self.bank_router = BankRouter()
        self.ssa_router = SSARouter(config)
        self.last_stats: dict | None = None
        self.last_route: dict | None = None


def ssa2_sparse_attention(q: Tensor, k: Tensor, v: Tensor, mods: SSA2DBLayerModules) -> Tensor:
    """Attend q[B,Hq,L,D] to k/v[B,Hkv,L,D]; return [B, L, Hq, D].

    Unpadded causal prefill only; the first query sits at absolute position 0.
    """
    cfg = mods.config
    batch, num_heads, length, dim = q.shape
    kv_heads = k.shape[1]
    if v.shape != k.shape:
        raise ValueError("v must match k's shape")
    if q.shape[0] != batch or q.shape[2] != length or q.shape[-1] != dim:
        raise ValueError("q, k and v must describe the same prefill pass")
    if num_heads % kv_heads:
        raise ValueError("query heads must be a multiple of KV heads")
    group = num_heads // kv_heads
    block = cfg.query_block
    window = cfg.local_window
    padded = -(-length // block) * block
    if padded != length:
        q = F.pad(q, (0, 0, 0, padded - length))
        k = F.pad(k, (0, 0, 0, padded - length))
        v = F.pad(v, (0, 0, 0, padded - length))
    n_qblocks = padded // block
    device = q.device

    donor = getattr(mods, "archive_donor", None)
    if donor is not None:
        # CLA-style archive share: reuse the group-donor layer's table (the donor
        # runs earlier in the sequential stack, so its table exists this pass).
        # The member skips its own compression+ingest entirely (cost saving);
        # gradients reach the donor compressors through the shared table values.
        dr = donor.last_route
        if dr is None or dr.get("table") is None:
            raise RuntimeError("archive_share: donor layer has no table yet")
        table = dr["table"]
    else:
        k_csa, _ = mods.comp_k(k)
        v_csa, _ = mods.comp_v(v)
        # Real compressed count from the ORIGINAL length: pad-region slots must not
        # be treated as valid bank contents.
        lc_real = -(-length // cfg.csa_stride)
        table = mods.bank_manager.ingest(k_csa, v_csa, lc_real)

    # Adapted routing queries: block-mean query through a per-head linear map,
    # grouped by KV head (head = kv*G + g, matching Qwen's repeat_kv). With
    # routing supervision the block-mean query keeps its graph so the probe
    # loss can reach router_q.
    q_blocks = q.reshape(batch, num_heads, n_qblocks, block, dim)
    q_mean = q_blocks.mean(dim=3)
    # Causal routing (audit F2): block b is routed by the mean query of block b-1
    # (SeerAttention-R removed query pooling for autoregressive decode). Block 0
    # is routed by its own first query. Preserves the rectangular gather.
    q_first = q_blocks[:, :, :, :1].mean(dim=3)[:, :, :1]  # [B,H,1,D] first query of block 0
    q_route = torch.cat([q_first, q_mean[:, :, :-1]], dim=2) if n_qblocks > 1 else q_first
    q_source = q_route if cfg.routing_supervision else q_route.detach()
    q_r = torch.einsum("bhqd,hde->bhqe", q_source.to(torch.float32), mods.router_q.to(torch.float32))
    q_r = q_r.reshape(batch, kv_heads, group, n_qblocks, dim)
    if mods.ccq_lambda is not None:
        # GDN3 C1: q_clean = (I - lambda * Sigma) q, Sigma = key covariance of the
        # archive. Statistics detached; gradients reach lambda and router_q through
        # the linear correction. (Audit F3: full rewrite — the old version raised on
        # einsum dims, computed q * colsum(Sigma) instead of Sigma q, and init -20
        # made the sigmoid parameter self-dead.)
        with torch.no_grad():
            kf = table.k.to(torch.float32)                                     # [B,Hkv,NB,cap,d]
            vslot = (torch.arange(table.bank_capacity, device=device).view(1, 1, 1, -1)
                     < table.bank_len.unsqueeze(-1)).to(kf.dtype)              # [B,Hkv,NB,cap]
            n = vslot.sum(-1, keepdim=True).clamp(min=1.0)                     # [B,Hkv,NB,1]
            mu_bank = (kf * vslot.unsqueeze(-1)).sum(-2) / n                   # [B,Hkv,NB,d]
            sec_bank = torch.einsum("bhnsc,bhnsd->bhncd", kf * vslot.unsqueeze(-1), kf) / n.unsqueeze(-1)  # E[kk^T] per bank
            Sigma_bank = sec_bank - mu_bank.unsqueeze(-1) * mu_bank.unsqueeze(-2)  # [B,Hkv,NB,d,d]
            cnt = table.bank_len.to(torch.float32).clamp(min=1.0)              # [B,Hkv,NB]
            N_tot = cnt.sum(-1, keepdim=True).clamp(min=1.0)                   # [B,Hkv,1]
            mu = (mu_bank * cnt.unsqueeze(-1)).sum(2) / N_tot                  # [B,Hkv,d]
            sec = (sec_bank * cnt.unsqueeze(-1).unsqueeze(-1)).sum(2) / N_tot.unsqueeze(-1)  # [B,Hkv,d,d]
            Sigma = sec - mu.unsqueeze(-1) * mu.unsqueeze(-2)                  # [B,Hkv,d,d]
        lam = torch.sigmoid(mods.ccq_lambda.to(torch.float32)).view(1, kv_heads, group, 1, 1)
        q_r = q_r - lam * torch.einsum("bhde,bhgtd->bhgte", Sigma, q_r)

    block_start = torch.arange(n_qblocks, device=device, dtype=torch.long) * block
    collect = cfg.routing_supervision or cfg.raw_read_blocks > 0
    bank_out = mods.bank_router(q_r, table, block_start, cfg.top_banks, collect=collect)
    if collect:
        bank_idx, bank_scores, bank_eligible = bank_out
    else:
        bank_idx = bank_out
    ssa_out = mods.ssa_router(q_r, table, bank_idx, block_start, collect=collect)
    if collect:
        tok_slot, tok_valid, tok_pos, block_scores, block_keep = ssa_out
    else:
        tok_slot, tok_valid, tok_pos = ssa_out
    tok_valid = tok_valid.reshape(batch, kv_heads, n_qblocks, -1)
    tok_pos = tok_pos.reshape(batch, kv_heads, n_qblocks, -1)
    if collect:
        mods.last_route = {
            "table": table,
            "bank_scores": bank_scores,      # [B, Hkv, NBq, NB], gradful
            "bank_eligible": bank_eligible,  # bool
            "block_scores": block_scores,    # [B, Hkv, NBq, NB*nBlk], gradful
            "block_keep": block_keep,        # bool
        }

    flat_tokens = table.k.shape[2] * table.k.shape[3]
    gather_at = tok_slot.reshape(batch, kv_heads, -1)
    k_sel = table.k.reshape(batch, kv_heads, flat_tokens, dim).gather(
        2, gather_at.unsqueeze(-1).expand(-1, -1, -1, dim)
    ).reshape(batch, kv_heads, n_qblocks, -1, dim)
    v_sel = table.v.reshape(batch, kv_heads, flat_tokens, dim).gather(
        2, gather_at.unsqueeze(-1).expand(-1, -1, -1, dim)
    ).reshape(batch, kv_heads, n_qblocks, -1, dim)

    # Exact local window: the last W raw positions ENDING at the query block
    # (block_start + block). Anchoring at block_start would exclude the block's
    # own tokens and leave the first block with no valid keys at all.
    local_pos = (block_start + block).view(-1, 1) - window + torch.arange(window, device=device).view(1, -1)
    local_valid = (local_pos >= 0) & (local_pos < length)
    k_local = k[:, :, local_pos.clamp(min=0)]
    v_local = v[:, :, local_pos.clamp(min=0)]

    # Recency range held RAW for each query block: [rec_lo, block_start + block)
    # = local window (+ middle tier). Sink masking and dedup_raw test against it.
    mw = cfg.middle_window
    rec_lo = local_pos[:, :1] - mw                                     # [NBq, 1]

    if mw:
        # Middle tier (Phase 2, audit F4): contiguous RAW block immediately before
        # the local window, at TRUE positions. Covers the recency hole (the active
        # bank is unreachable right before the window) at a fixed raw cost of
        # middle_window tokens per query block.
        middle_pos = rec_lo + torch.arange(mw, device=device).view(1, -1)  # [NBq, mw]
        middle_valid = (middle_pos >= 0) & (middle_pos < length)
        k_mid = k[:, :, middle_pos.clamp(min=0)]
        v_mid = v[:, :, middle_pos.clamp(min=0)]

    n_sink = min(cfg.sink_tokens, length)
    if n_sink:
        # Attention sink (audit-2 N4; StreamingLLM 2309.17453): the raw K/V of the
        # first tokens at their TRUE positions 0..S-1 — the same keys every query
        # sees under dense attention, so RoPE distances are genuine. Causal: a
        # sink slot is valid only below rec_lo <= block_start, i.e. strictly before
        # every query of the block; slots the window/middle already hold are
        # masked so a token is never counted twice.
        sink_pos = torch.arange(n_sink, device=device).view(1, -1).expand(n_qblocks, -1)  # [NBq, S]
        sink_valid = sink_pos < rec_lo
        k_sink = k[:, :, sink_pos]                                     # [B, Hkv, NBq, S, D], gradful
        v_sink = v[:, :, sink_pos]

    if cfg.raw_read_blocks:
        # "Compress for routing, read raw" (audit P2; db22-v2/db24-v2 conclusion):
        # the top-r router-selected ssa blocks are ALSO read as RAW K/V. Without
        # dedup_raw their compressed slots stay in the support (the same content
        # counted twice — audit-2 N5); with dedup_raw the compressed slots of these
        # blocks are dropped below, which makes this a replacement.
        # Causal by construction — blocks belong to fully-past banks
        # (bank_end < block_start), so every raw position is <= bank_end <
        # block_start <= every query of the block.
        r = cfg.raw_read_blocks
        scores_m = block_scores.to(torch.float32).masked_fill(~block_keep, -torch.inf)
        nBlk = cfg.bank_capacity // cfg.ssa_block_size
        top_r = scores_m.topk(r, dim=-1).indices                     # [B,Hkv,NBq,r]
        sel_kept = block_keep.gather(-1, top_r)                      # False pads when < r kept
        bank_of = (top_r // nBlk).clamp(max=table.bank_start.shape[2] - 1)
        blk_in = top_r % nBlk
        bof = bank_of.reshape(batch, kv_heads, -1)                   # [B,Hkv,NBq*r]
        bstart = table.bank_start.gather(2, bof).view(batch, kv_heads, n_qblocks, r)
        bend = table.bank_end.gather(2, bof).view(batch, kv_heads, n_qblocks, r)
        w_raw = cfg.ssa_block_size * cfg.csa_stride
        raw0 = bstart + blk_in * w_raw                               # [B,Hkv,NBq,r]
        offs = torch.arange(w_raw, device=device).view(1, 1, 1, 1, w_raw)
        raw_pos = raw0.unsqueeze(-1) + offs                          # [B,Hkv,NBq,r,w]
        raw_valid = (sel_kept.unsqueeze(-1) & (raw_pos >= 0)
                     & (raw_pos <= bend.unsqueeze(-1)) & (raw_pos < length))
        if cfg.dedup_raw:
            # raw tokens the window / middle tier / sink already hold
            raw_valid = raw_valid & (raw_pos < rec_lo.view(1, 1, n_qblocks, 1, 1)) & (raw_pos >= n_sink)
        raw_pos_flat = raw_pos.reshape(batch, kv_heads, n_qblocks, r * w_raw).clamp(0, length - 1)
        raw_flat3 = raw_pos_flat.reshape(batch, kv_heads, n_qblocks * r * w_raw)
        expand = raw_flat3.unsqueeze(-1).expand(-1, -1, -1, dim)
        k_rawsel = k.gather(2, expand).view(batch, kv_heads, n_qblocks, r * w_raw, dim)   # gradful
        v_rawsel = v.gather(2, expand).view(batch, kv_heads, n_qblocks, r * w_raw, dim)
        raw_valid_flat = raw_valid.reshape(batch, kv_heads, n_qblocks, r * w_raw)

    if cfg.dedup_raw:
        # Audit-2 N5: a compressed slot with end position t summarizes raw tokens
        # t-m+1..t (its own stride window). Drop it when those tokens are already
        # in the raw support: the recency range (window + middle), the sink, or a
        # raw-read block. Masks only — routing scores and the probe are unchanged.
        # (softmax2's b-branch also reads the previous window; that one-window
        # overlap at a raw-block edge is not removed.)
        s = cfg.csa_stride
        dup = tok_pos >= rec_lo.view(1, 1, n_qblocks, 1)              # [B,Hkv,NBq,kappa*BC]
        if n_sink:
            dup = dup | (tok_pos - (s - 1) < n_sink)
        if cfg.raw_read_blocks:
            cap, bc = table.bank_capacity, cfg.ssa_block_size
            first = tok_slot[..., 0]                                  # [B,Hkv,NBq,kappa] flat slot of each block
            flat_blk = (first // cap) * (cap // bc) + (first % cap) // bc
            in_r = ((flat_blk.unsqueeze(-1) == top_r.unsqueeze(-2)) & sel_kept.unsqueeze(-2)).any(-1)
            dup = dup | in_r.unsqueeze(-1).expand(-1, -1, -1, -1, bc).reshape(batch, kv_heads, n_qblocks, -1)
        tok_valid = tok_valid & ~dup

    if cfg.hola_w:
        # HOLA stock (GDN3 B8): the top-w RAW tokens farthest from their bank
        # centroid join the support as exact slots. Selection is no_grad; the
        # gathered raw K/V keep gradients. Slots already covered by a query
        # block's local window are masked out so a token is never counted twice.
        w = min(cfg.hola_w, padded)
        block_starts = torch.arange(n_qblocks, device=device, dtype=torch.long) * block
        with torch.no_grad():
            # Causal stock (audit F2): for each query block, candidates are tokens of
            # FULLY-PAST banks only (bank_end < block_start) — the centroid mu of such
            # a bank never depends on future keys, so the stock selection is causal.
            kf32 = table.k.to(torch.float32)
            vslot = ((torch.arange(table.bank_capacity, device=device).view(1, 1, 1, -1)
                      < table.bank_len.unsqueeze(-1)) & table.slot_valid).to(kf32.dtype)       # [B,Hkv,NB,cap] (audit: unwritten excluded)
            n = vslot.sum(-1, keepdim=True).clamp(min=1.0)                                   # [B,Hkv,NB,1]
            mu = (kf32 * vslot.unsqueeze(-1)).sum(-2) / n                                    # [B,Hkv,NB,d]
            pos_l = torch.arange(padded, device=device).view(1, 1, -1)                       # padded domain
            bank_ok = table.bank_end.unsqueeze(2) < block_starts.view(1, 1, -1, 1)           # [B,Hkv,NBq,NB]
            in_bank = (pos_l >= table.bank_start.unsqueeze(-1)) & (pos_l <= table.bank_end.unsqueeze(-1))  # [B,Hkv,NB,padded]
            mem_c = bank_ok.unsqueeze(-1) & in_bank.unsqueeze(2)                             # [B,Hkv,NBq,NB,padded]
            covered_c = mem_c.any(dim=3)                                                     # [B,Hkv,NBq,padded] (reduce NB)
            bank_of_c = mem_c.long().argmax(dim=3)                                           # [B,Hkv,NBq,padded]
            mu_flat = mu.reshape(batch * kv_heads, -1, dim)
            boc_flat = bank_of_c.reshape(batch * kv_heads, -1)
            mu_tok_c = mu_flat.gather(1, boc_flat.unsqueeze(-1).expand(-1, -1, dim)).view(
                batch, kv_heads, n_qblocks, padded, dim)
            kf_lat = k.to(torch.float32).reshape(batch * kv_heads, 1, padded, dim).expand(
                batch * kv_heads, n_qblocks, padded, dim)
            div_c = (kf_lat - mu_tok_c.reshape(batch * kv_heads, n_qblocks, padded, dim)).norm(dim=-1)  # [B*Hkv,NBq,padded]
            div_c = div_c.view(batch, kv_heads, n_qblocks, padded).masked_fill(~covered_c, -1.0)
            idx = div_c.topk(w, dim=-1).indices                                              # [B,Hkv,NBq,w]
        idx_flat = idx.reshape(batch * kv_heads, n_qblocks * w)                  # [B*Hkv, NBq*w]
        kf_lat = k.reshape(batch * kv_heads, padded, dim)
        vf_lat = v.reshape(batch * kv_heads, padded, dim)
        k_hola = kf_lat.gather(1, idx_flat.unsqueeze(-1).expand(-1, -1, dim)).view(
            batch, kv_heads, n_qblocks, w, dim)
        v_hola = vf_lat.gather(1, idx_flat.unsqueeze(-1).expand(-1, -1, dim)).view(
            batch, kv_heads, n_qblocks, w, dim)
        # redundant if the slot sits inside THIS query block's local window;
        # pad-region slots excluded (idx >= length)
        # local_pos is [NBq, W] (2-D); its first column is each block's window start
        hola_valid = (idx < local_pos[:, :1].view(1, 1, n_qblocks, 1)) & (idx < length)  # idx [B,Hkv,NBq,w]; length scalar broadcasts
        if cfg.dedup_raw:
            # also drop stock tokens the middle tier, sink or a raw-read block hold.
            # (A stock token's compressed slot stays in the support: dropping the
            # slot would lose its other m-1 tokens — the one documented overlap.)
            hola_valid = hola_valid & (idx < rec_lo.view(1, 1, n_qblocks, 1)) & (idx >= n_sink)
            if cfg.raw_read_blocks:
                in_raw = ((idx.unsqueeze(-1) >= raw0.unsqueeze(-2))
                          & (idx.unsqueeze(-1) < (raw0 + w_raw).unsqueeze(-2))
                          & sel_kept.unsqueeze(-2)).any(-1)
                hola_valid = hola_valid & ~in_raw

    # Support order: window | middle tier | sink | banks | raw-read blocks | HOLA.
    # Each part carries its own is_comp flag (True only for compressed bank slots).
    parts = [(k_local, v_local, local_pos.expand(batch, kv_heads, -1, -1),
              local_valid.expand(batch, kv_heads, -1, -1), False)]
    if mw:
        parts.append((k_mid, v_mid, middle_pos.expand(batch, kv_heads, -1, -1),
                      middle_valid.expand(batch, kv_heads, -1, -1), False))
    if n_sink:
        parts.append((k_sink, v_sink, sink_pos.expand(batch, kv_heads, -1, -1),
                      sink_valid.expand(batch, kv_heads, -1, -1), False))
    parts.append((k_sel, v_sel, tok_pos, tok_valid, True))
    if cfg.raw_read_blocks:
        parts.append((k_rawsel, v_rawsel, raw_pos_flat, raw_valid_flat, False))
    if cfg.hola_w:
        parts.append((k_hola, v_hola, idx, hola_valid, False))
    if cfg.attention_backend == "triton":
        # the fused kernel tiles the support in 64-key tiles: pad with masked keys
        kt = sum(p[0].shape[3] for p in parts)
        if kt % 64:
            n_pad = 64 - kt % 64
            parts.append((k_local.new_zeros(batch, kv_heads, n_qblocks, n_pad, dim),
                          v_local.new_zeros(batch, kv_heads, n_qblocks, n_pad, dim),
                          torch.zeros(batch, kv_heads, n_qblocks, n_pad, dtype=torch.long, device=device),
                          torch.zeros(batch, kv_heads, n_qblocks, n_pad, dtype=torch.bool, device=device),
                          False))
    k_cat = torch.cat([p[0] for p in parts], dim=3)
    v_cat = torch.cat([p[1] for p in parts], dim=3)
    positions = torch.cat([p[2] for p in parts], dim=3)
    valid = torch.cat([p[3] for p in parts], dim=3)
    is_comp = torch.cat([torch.full(p[3].shape, p[4], dtype=torch.bool, device=device) for p in parts], dim=3)  # [B,Hkv,NBq,KT]
    if cfg.collect_stats:
        # diagnostics (audit-2 dedup tests): what the support holds, per query block
        mods.last_support = {"positions": positions.detach(), "valid": valid.detach(),
                             "is_comp": is_comp, "csa_stride": cfg.csa_stride, "length": length}

    query_pos = torch.arange(padded, device=device, dtype=torch.long).view(n_qblocks, block)
    keep = (positions.unsqueeze(3) <= query_pos.view(1, 1, n_qblocks, block, 1)) & valid.unsqueeze(3)
    # +ln(m) for compressed slots (audit F9): each compressed slot represents
    # csa_stride raw tokens whose combined softmax mass is ~m× a single token.
    # Without the bias, compressed slots are underweighted 4x relative to raw
    # window tokens. The bias is added to the logit (before softmax) as a
    # constant offset per compressed slot.
    if cfg.ln_m_bias:
        ln_m = math.log(cfg.csa_stride)
        comp_bias = torch.where(is_comp.unsqueeze(3), ln_m, 0.0)  # [B, Hkv, NBq, 1, KT] (Bq axis broadcast via keep)
        bias = torch.where(keep, comp_bias, -torch.inf).unsqueeze(2)  # [B, Hkv, 1, NBq, Bq, KT]
    else:
        bias = torch.where(keep, 0.0, -torch.inf)[:, :, None]  # [B, Hkv, 1, NBq, Bq, KT]

    qg = q_blocks.reshape(batch, kv_heads, group, n_qblocks, block, dim)
    if cfg.attention_backend == "triton":
        if not triton_available():
            raise RuntimeError("attention_backend='triton' but triton is not installed")
        if mods.sink_logit is not None:
            raise RuntimeError("attn_sink is math-backend only (kernel softmax is fused)")
        out6 = support_attention_triton(qg, k_cat, v_cat, bias.squeeze(2), 1.0 / math.sqrt(dim))
    else:
        # Query blocks are processed in chunks: the [.., NBq, Bq, KT] fp32 score / weight
        # tensors are the memory peak (db30: 3.4 GiB at 32K on a T4). Identical math.
        q_chunk = 64
        outs = []
        for c0 in range(0, n_qblocks, q_chunk):
            sl = slice(c0, min(c0 + q_chunk, n_qblocks))
            scores = torch.matmul(qg[:, :, :, sl].to(torch.float32),
                                  k_cat[:, :, sl].to(torch.float32).unsqueeze(2).transpose(-1, -2))
            logits = scores / math.sqrt(dim) + bias[:, :, :, sl]
            del scores
            if mods.sink_logit is not None:
                # V4 Eq 27: one extra zero-value logit column under the standard softmax
                # (identical to e / (sum e + exp(sink - max)) without its overflow: the
                # manual form gave 0 * inf = NaN gradients once max << sink; audit-2, Q-sink).
                sink = mods.sink_logit.to(torch.float32).view(1, kv_heads, group, 1, 1, 1)
                sink = sink.expand(*logits.shape[:-1], 1)
                weights = torch.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1]
            else:
                weights = torch.softmax(logits, dim=-1)
            del logits
            outs.append(torch.matmul(weights, v_cat[:, :, sl].to(torch.float32).unsqueeze(2)))
            del weights
        out6 = torch.cat(outs, dim=3)
    out = out6.reshape(batch, num_heads, padded, dim)[:, :, :length]
    out = out.to(q.dtype).transpose(1, 2).contiguous()  # [B, L, Hq, D]

    if cfg.collect_stats:
        used = table.bank_len > 0
        mods.last_stats = {
            "num_banks_max": int(used.sum(-1).max()),
            "num_banks_mean": float(used.float().mean()),
            "bank_len_mean": float(table.bank_len[used].mean()),
            "support_tokens": int(k_cat.shape[3]),
        }
    return out
