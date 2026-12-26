"""Chunked decode for SSA2-DB: incremental banks + constant-support extension.

After the prefill builds per-layer banks, ``DecodeEngine.extend`` feeds new
64-token chunks through the converted model with a DynamicCache. The patched
attention forward detects the decode state and, per layer:

  1. compresses the chunk's new K/V 4:1 (CSA),
  2. appends the compressed tokens to the open tail bank — sealing it and
     opening a new one on saturation (cosine vs the open bank centroid) or
     capacity, with the same thresholds as prefill,
  3. routes the chunk's single query block over the grown archive,
  4. attends with exact softmax over the local window (last W raw keys from
     the cache) plus the selected support.

Per-step attention cost is constant in context length: O(W + kappa*BC).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .banks import BankTable
from .config import DBConfig


class DecodeLayerState:
    """Per-layer growing bank archive for chunked decode.

    Tensors are preallocated to ``nb_alloc`` banks and re-padded when the bank
    count would exceed them. The open tail bank receives every new compressed
    token; sealing mirrors the prefill thresholds.
    """

    def __init__(self, table: BankTable, cfg: DBConfig, nb_alloc: int):
        self.cfg = cfg
        B, Hkv, NB, cap, D = table.k.shape
        self.B, self.Hkv, self.cap, self.D = B, Hkv, cap, D
        self.nb_alloc = max(nb_alloc, NB + 1)
        device = table.k.device
        k3 = self.nb_alloc - NB  # pad amount for the NB dim (last dim of 3-D)

        self.bk = torch.nn.functional.pad(table.k, (0, 0, 0, 0, 0, k3))          # 5-D, pad dim -3
        self.bv = torch.nn.functional.pad(table.v, (0, 0, 0, 0, 0, k3))
        self.blen = torch.nn.functional.pad(table.bank_len, (0, k3))             # 3-D, pad last
        self.bstart = torch.nn.functional.pad(table.bank_start, (0, k3))
        self.bend = torch.nn.functional.pad(table.bank_end, (0, k3))
        # unwritten slots: token_pos sentinel < 0 and slot_valid False, as in prefill
        # (BankTable gained slot_valid in Phase 0.5; the decode state never carried it)
        self.btpos = torch.nn.functional.pad(table.token_pos, (0, 0, 0, k3), value=-1)  # 4-D, pad dim -2
        self.bvalid = torch.nn.functional.pad(table.slot_valid, (0, 0, 0, k3), value=False)

        # per-(b, h) bookkeeping
        self.nb_used = (table.bank_len > 0).sum(dim=-1).to(torch.long)  # [B, Hkv]
        open_idx = (self.nb_used - 1).clamp(min=0)
        self.cnt_open = table.bank_len.gather(2, open_idx.unsqueeze(-1)).squeeze(-1).clone()
        # open bank's centroid sum, rebuilt from its slots
        slots = torch.arange(cap, device=device).view(1, 1, 1, cap)
        w = (slots < self.cnt_open.unsqueeze(-1)).to(table.k.dtype)
        idx = open_idx.view(B, Hkv, 1, 1, 1).expand(B, Hkv, 1, cap, D)
        open_k = table.k.gather(2, idx).squeeze(2)  # [B, Hkv, cap, D]
        self.sum_open = (open_k.float() * w.unsqueeze(-1)).sum(dim=(2, 3))  # [B, Hkv, D]
        last_pos = table.token_pos.reshape(B, Hkv, -1).max(dim=-1).values  # raw end of last token
        self.next_cidx = ((last_pos + 1) // cfg.csa_stride).to(torch.long)
        self.open_start_cidx = (self.next_cidx - self.cnt_open.to(torch.long)).clamp(min=0)

    def _grow_nb(self):
        self.nb_alloc *= 2
        k3 = self.nb_alloc - self.bk.shape[2]
        self.bk = torch.nn.functional.pad(self.bk, (0, 0, 0, 0, 0, k3))
        self.bv = torch.nn.functional.pad(self.bv, (0, 0, 0, 0, 0, k3))
        k2 = self.nb_alloc - self.blen.shape[2]
        self.blen = torch.nn.functional.pad(self.blen, (0, k2))
        self.bstart = torch.nn.functional.pad(self.bstart, (0, k2))
        self.bend = torch.nn.functional.pad(self.bend, (0, k2))
        k4 = self.nb_alloc - self.btpos.shape[2]
        self.btpos = torch.nn.functional.pad(self.btpos, (0, 0, 0, k4), value=-1)
        self.bvalid = torch.nn.functional.pad(self.bvalid, (0, 0, 0, k4), value=False)

    def ingest(self, k_new: Tensor, v_new: Tensor) -> None:
        """Append new compressed tokens [B, Hkv, Lc, D] to the open banks."""
        cfg = self.cfg
        B, Hkv, Lc, D = k_new.shape
        cap, stride = self.cap, cfg.csa_stride
        # 1) seal the open bank on saturation / capacity (mirrors prefill rules)
        cnt = self.cnt_open  # [B, Hkv]
        open_mean = self.sum_open / cnt.clamp(min=1.0).unsqueeze(-1)
        chunk_mean = k_new.float().mean(dim=2)
        norm = chunk_mean.norm(dim=-1) * open_mean.norm(dim=-1) + 1e-6
        cos = (chunk_mean * open_mean).sum(-1) / norm
        seal = (((cos < cfg.sat_sim_threshold) & (cnt >= cfg.min_bank_size)) | (cnt + Lc > cap)) & (cnt > 0)
        if bool(seal.any()):
            if int(self.nb_used.max()) + 1 > self.nb_alloc:
                self._grow_nb()
            seal_idx = (self.nb_used - 1).unsqueeze(-1)  # [B, Hkv, 1]
            end_raw = (self.next_cidx * stride - 1).clamp(min=0)
            new_len = torch.where(seal, cnt, self.blen.gather(2, seal_idx).squeeze(-1)).unsqueeze(-1)
            new_end = torch.where(seal, end_raw, self.bend.gather(2, seal_idx).squeeze(-1)).unsqueeze(-1)
            self.blen.scatter_(2, seal_idx, new_len)
            self.bend.scatter_(2, seal_idx, new_end)
            self.nb_used = self.nb_used + seal.to(torch.long)
            self.cnt_open = torch.where(seal, torch.zeros_like(cnt), cnt)
            self.sum_open = torch.where(seal.unsqueeze(-1), torch.zeros_like(self.sum_open), self.sum_open)
            self.open_start_cidx = torch.where(seal, self.next_cidx, self.open_start_cidx)
        # 2) append Lc compressed tokens to the (possibly fresh) open bank
        open_idx = self.nb_used - 1  # [B, Hkv]
        if int(self.nb_used.max()) > self.nb_alloc:
            self._grow_nb()
        open_idx = open_idx.unsqueeze(-1)  # [B, Hkv, 1]
        slots = self.cnt_open.to(torch.long).unsqueeze(-1) + torch.arange(Lc, device=k_new.device).view(1, 1, -1)
        slots_c = slots.clamp(max=cap - 1)
        flat = ((open_idx * cap) + slots_c).clamp(max=self.nb_alloc * cap - 1).to(torch.long)  # [B, Hkv, Lc]
        flat_k = self.bk.view(B, Hkv, -1, D)
        flat_v = self.bv.view(B, Hkv, -1, D)
        flat_k.scatter_(2, flat.unsqueeze(-1).expand(-1, -1, -1, D), k_new)
        flat_v.scatter_(2, flat.unsqueeze(-1).expand(-1, -1, -1, D), v_new)
        tpos_new = (self.next_cidx.unsqueeze(-1) + torch.arange(Lc, device=k_new.device).view(1, 1, -1)) \
            * stride + (stride - 1)
        self.btpos.view(B, Hkv, -1).scatter_(2, flat, tpos_new)
        self.bvalid.view(B, Hkv, -1).scatter_(2, flat, torch.ones_like(flat, dtype=torch.bool))
        # open-bank metadata (3-D src for 3-D self)
        self.blen.scatter_(2, open_idx, (self.cnt_open + Lc).to(self.blen.dtype).unsqueeze(-1))
        self.bend.scatter_(2, open_idx,
                           ((self.next_cidx + Lc) * stride - 1).clamp(min=0).unsqueeze(-1))
        self.bstart.scatter_(2, open_idx, (self.open_start_cidx * stride).unsqueeze(-1))
        self.cnt_open = self.cnt_open + Lc
        self.sum_open = self.sum_open + k_new.float().sum(dim=2)
        self.next_cidx = self.next_cidx + Lc

    def table(self) -> BankTable:
        """BankTable view over the used banks (routers consume this)."""
        NB = int(self.nb_used.max())
        return BankTable(
            k=self.bk[:, :, :NB],
            v=self.bv[:, :, :NB],
            token_pos=self.btpos[:, :, :NB],
            slot_valid=self.bvalid[:, :, :NB],
            bank_len=self.blen[:, :, :NB],
            bank_start=self.bstart[:, :, :NB],
            bank_end=self.bend[:, :, :NB],
        )


def ssa2_decode_step(q, k, v, k_full, v_full, mods):
    """Decode attention for one query-block chunk through the sparse machinery.

    q/k/v: chunk tensors post-RoPE [B, H, Lc, D] (Lc == cfg.query_block).
    k_full/v_full: full raw K/V from the cache, [B, Hkv, L_prev + Lc, D].
    Returns [B, Hq, Lc, D] (pre-o_proj, head-major).
    """
    cfg = mods.config
    unsupported = [name for name, on in (("raw_read_blocks", cfg.raw_read_blocks), ("hola_w", cfg.hola_w),
                                         ("attn_sink", mods.sink_logit is not None)) if on]
    if unsupported:
        # Refuse instead of silently computing a different function than prefill.
        raise NotImplementedError(f"decode path does not implement {unsupported}")
    state = mods.decode_state
    B, Hq, Lc, D = q.shape
    Hkv = k.shape[1]
    group = Hq // Hkv
    chunk_start = int(k_full.shape[2]) - Lc

    # 1) CSA-compress the chunk and append to the banks
    k_csa_new, _ = mods.comp_k(k)
    v_csa_new, _ = mods.comp_v(v)
    state.ingest(k_csa_new, v_csa_new)
    table = state.table()

    # 2) routing for the single query block
    q_mean = q.mean(dim=2)  # [B, Hq, D]
    q_source = q_mean if cfg.routing_supervision else q_mean.detach()
    q_r = torch.einsum("bhd,hde->bhe", q_source.to(torch.float32), mods.router_q.to(torch.float32))
    q_r = q_r.reshape(B, Hkv, group, 1, D)
    block_start = torch.full((1,), chunk_start, device=q.device, dtype=torch.long)
    bank_idx = mods.bank_router(q_r, table, block_start, cfg.top_banks)
    NB = table.num_banks
    if bool((bank_idx < 0).any()) or bool((bank_idx >= NB).any()):
        raise RuntimeError(
            f"decode routing: bank_idx out of [0,{NB}) — "
            f"min={int(bank_idx.min())}, max={int(bank_idx.max())}")
    tok_slot, tok_valid, tok_pos = mods.ssa_router(q_r, table, bank_idx, block_start)
    tok_valid = tok_valid.reshape(B, Hkv, 1, -1)
    tok_pos = tok_pos.reshape(B, Hkv, 1, -1)
    cap_total = table.num_banks * table.bank_capacity
    if bool((tok_slot < 0).any()) or bool((tok_slot >= cap_total).any()):
        raise RuntimeError(
            f"decode routing: tok_slot out of range — "
            f"min={int(tok_slot.min())}, max={int(tok_slot.max())}, cap={cap_total}")

    # 3) gather selected compressed tokens
    flat_tokens = table.k.shape[2] * table.k.shape[3]
    gather_at = tok_slot.reshape(B, Hkv, -1)
    k_sel = table.k.reshape(B, Hkv, flat_tokens, D).gather(
        2, gather_at.unsqueeze(-1).expand(-1, -1, -1, D))  # [B, Hkv, KT, D]
    v_sel = table.v.reshape(B, Hkv, flat_tokens, D).gather(
        2, gather_at.unsqueeze(-1).expand(-1, -1, -1, D))

    # 4) raw support, mirroring prefill: local window (last W raw keys incl. the
    #    chunk), middle tier right before it, sink tokens 0..S-1 at true positions
    W = cfg.local_window
    base = k_full.shape[2]
    dev = q.device
    lpos = base - W + torch.arange(W, device=dev)
    lvalid = lpos >= 0
    rec_lo = base - W - cfg.middle_window          # recency range held raw: [rec_lo, base)
    raw_parts = [(lpos, lvalid)]
    if cfg.middle_window:
        mpos = rec_lo + torch.arange(cfg.middle_window, device=dev)
        raw_parts.append((mpos, mpos >= 0))
    n_sink = min(cfg.sink_tokens, base)
    if n_sink:
        spos = torch.arange(n_sink, device=dev)
        raw_parts.append((spos, spos < rec_lo))
    if cfg.dedup_raw:
        tp = tok_pos.squeeze(2)
        dup = tp >= rec_lo
        if n_sink:
            dup = dup | (tp - (cfg.csa_stride - 1) < n_sink)
        tok_valid = tok_valid & ~dup.unsqueeze(2)
    k_raw = torch.cat([k_full[:, :, p.clamp(min=0)] for p, _ in raw_parts], dim=2)
    v_raw = torch.cat([v_full[:, :, p.clamp(min=0)] for p, _ in raw_parts], dim=2)
    raw_pos = torch.cat([p for p, _ in raw_parts])
    raw_valid = torch.cat([ok for _, ok in raw_parts])

    k_cat = torch.cat([k_raw, k_sel], dim=2)   # [B, Hkv, KT, D]
    v_cat = torch.cat([v_raw, v_sel], dim=2)
    KT = k_cat.shape[2]

    # 5) exact softmax over the support
    pos_q = torch.arange(chunk_start, chunk_start + Lc, device=dev)
    key_pos = torch.cat([
        raw_pos.view(1, 1, -1).expand(B, Hkv, -1),
        tok_pos.squeeze(2),
    ], dim=2)  # [B, Hkv, KT]
    valid = torch.cat([
        raw_valid.view(1, 1, -1).expand(B, Hkv, -1), tok_valid.squeeze(2)], dim=2)
    keep = (key_pos.unsqueeze(2) <= pos_q.view(1, 1, Lc, 1)) & valid.unsqueeze(2)  # [B, Hkv, Lc, KT]
    if cfg.ln_m_bias:
        is_comp = torch.arange(KT, device=dev) >= raw_pos.shape[0]
        comp_bias = torch.where(is_comp, math.log(cfg.csa_stride), 0.0).view(1, 1, 1, KT)
        bias = torch.where(keep, comp_bias, -torch.inf).unsqueeze(2)  # [B, Hkv, 1, Lc, KT]
    else:
        bias = torch.where(keep, 0.0, -torch.inf).unsqueeze(2)  # [B, Hkv, 1, Lc, KT]

    qg = q.reshape(B, Hkv, group, Lc, D)
    scores = torch.matmul(qg.to(torch.float32), k_cat.to(torch.float32).unsqueeze(2).transpose(-1, -2))
    weights = torch.softmax(scores / math.sqrt(D) + bias, dim=-1)
    out = torch.matmul(weights, v_cat.to(torch.float32).unsqueeze(2))
    return out.reshape(B, Hq, Lc, D).to(q.dtype)


class DecodeEngine:
    """Chunked teacher-forced extension over a converted model.

    ``prefill`` runs the existing sparse prefill path (banks built in one
    shot), captures each layer's BankTable and the raw K/V cache, and arms
    the per-layer decode states. ``extend`` then feeds 64-token chunks: the
    patched attention forward compresses + ingests new compressed tokens
    into the open banks and attends over local window + selected support.
    """

    def __init__(self, model, nb_headroom: int = 32):
        self.model = model
        self.cache = None
        self.cfg = None
        self.nb_headroom = nb_headroom
        self.layers = []
        for layer in model.model.layers:
            mods = getattr(layer.self_attn, "ssa2", None)
            if mods is None:
                raise RuntimeError("model is not converted — call convert_qwen_to_ssa2db first")
            self.layers.append(mods)
        self.cfg = self.layers[0].config

    def prefill(self, input_ids):
        from transformers.cache_utils import DynamicCache

        self.cache = DynamicCache()
        self.model.config.use_cache = True
        out = self.model(input_ids=input_ids, past_key_values=self.cache, use_cache=True)
        for mods in self.layers:
            route = getattr(mods, "last_route", None)
            table = route["table"] if route else None
            if table is None:
                raise RuntimeError("prefill did not stash a BankTable (routing_supervision must be on)")
            mods.decode_state = DecodeLayerState(table, self.cfg, table.num_banks + self.nb_headroom)
        self.model.config.use_cache = False
        return out.logits

    def extend(self, chunk_ids):
        """Feed one 64-token chunk (teacher-forced); returns logits [B, Lc, V]."""
        if self.cache is None:
            raise RuntimeError("call prefill first")
        if chunk_ids.shape[-1] != self.cfg.query_block:
            raise ValueError(f"chunk length must equal query_block ({self.cfg.query_block})")
        self.model.config.use_cache = True
        out = self.model(input_ids=chunk_ids, past_key_values=self.cache, use_cache=True)
        self.model.config.use_cache = False
        return out.logits
