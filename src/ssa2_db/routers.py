"""Two-level routing over archived banks (level 1) and their blocks (level 2).

Level 1 scores banks by the dot product between the adapted block query and the
bank centroid. Level 2 applies second-cumulant scoring (section 4.2 of
jonsmirl/ssa's ``paper/subquadratic_attention.md``, an independent
implementation): with x = q / sqrt(head_dim) the score is
``x @ mean + beta / 2 * x @ covariance @ x`` over the population covariance of
the block, accumulated in fp32 — applied to compressed blocks inside the
selected banks.

Causality: a bank is a candidate only if it ends strictly before the query
block starts, and only blocks that end before the query block can be selected,
so block summaries never see the future.
Selection is shared across the query heads of each KV group to keep the KV
gather rectangular, and it is nondifferentiable; the gathered K/V keep their
gradients. All routing math runs under ``no_grad``.
"""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .banks import BankTable
from .config import DBConfig


def _masked_block_stats(k: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Population mean/covariance per block over valid slots, in fp32.

    k is [B, Hkv, NB, nBlk, BC, D] and valid is the boolean mask without the
    trailing D. Returns means [..., D], covariance [..., D, D] and counts.
    Invalid slots are zero in k and contribute nothing.
    """
    kf = k.to(torch.float32)
    vf = valid.to(kf.dtype)
    count = vf.sum(-1)
    means = (kf * vf.unsqueeze(-1)).sum(-2) / count.clamp(min=1.0).unsqueeze(-1)
    centered = (kf - means.unsqueeze(-2)) * vf.unsqueeze(-1)
    covariance = centered.transpose(-1, -2) @ centered / count.clamp(min=1.0).view(*count.shape, 1, 1)
    return means, covariance, count


class BankRouter(nn.Module):
    """Level 1: score_j = (q/sqrt(D)) . centroid_j; top-N banks per query block.

    With ``collect=True`` the scores are computed WITH gradients (for the
    teacher-probe routing loss) and returned alongside the eligibility mask;
    the selection itself stays non-differentiable.
    """

    def forward(
        self, x_r: Tensor, table: BankTable, block_start: Tensor, num_select: int, collect: bool = False
    ):
        # x_r: [B, Hkv, G, NBq, D] fp32 adapted routing queries, grouped by KV head.
        batch, kv_heads, group, n_qblocks, dim = x_r.shape
        device = x_r.device
        slot_ids = torch.arange(table.bank_capacity, device=device).view(1, 1, 1, -1)
        valid_slot = (slot_ids < table.bank_len.unsqueeze(-1)) & table.slot_valid  # [B, Hkv, NB, cap] (audit: unwritten slots excluded)
        kf = table.k.to(torch.float32)
        centroid = (kf * valid_slot.unsqueeze(-1)).sum(-2) / valid_slot.sum(-1, keepdim=True).clamp(min=1.0)
        ctx = contextlib.nullcontext() if collect else torch.no_grad()
        with ctx:
            scores = torch.einsum("bhgtd,bhmd->bhgtm", x_r / math.sqrt(dim), centroid)
            scores = scores.mean(dim=2)  # one selection per (batch, KV head, query block)
            eligible = (table.bank_len > 0).unsqueeze(2) & (
                table.bank_end.unsqueeze(2) < block_start.view(1, 1, -1, 1)
            )
            masked = scores.masked_fill(~eligible, -torch.inf)
            # Stable positional tie-breaking, as in the sprint-1 ssa_router.
            order = torch.argsort(masked, dim=-1, descending=True, stable=True)
            order = order[..., :num_select]  # [B, Hkv, NBq, <=num_select]
        if collect:
            return order, scores, eligible
        return order


class TriadicBankRouter(nn.Module):
    """Level 1 scoring via a per-bank triadic key state (GDN3-router trick).

    Each bank carries ``S_j = sum_n k1_n k2_n^T`` over its valid compressed
    keys, with k1/k2 learned D->D/2 projections (identity channel halves at
    init). The score is the bilinear form ``q1^T S_j q2`` — D/2 x D/2
    query-bank interactions instead of the single D-dim dot with the bank
    centroid, whose coarseness is the ranking bottleneck behind the v26
    overlap plateau (0.55). Same forward signature as :class:`BankRouter`.
    """

    def __init__(self, head_dim: int):
        super().__init__()
        if head_dim < 4 or head_dim % 2:
            raise ValueError("head_dim must be even and >= 4")
        dh = head_dim // 2
        self.dh = dh
        self.wq1 = nn.Linear(head_dim, dh, bias=False)
        self.wq2 = nn.Linear(head_dim, dh, bias=False)
        self.wk1 = nn.Linear(head_dim, dh, bias=False)
        self.wk2 = nn.Linear(head_dim, dh, bias=False)
        first = torch.zeros(dh, head_dim)
        first[torch.arange(dh), torch.arange(dh)] = 1.0
        second = torch.zeros(dh, head_dim)
        second[torch.arange(dh), dh + torch.arange(dh)] = 1.0
        with torch.no_grad():
            self.wq1.weight.copy_(first)
            self.wk1.weight.copy_(first)
            self.wq2.weight.copy_(second)
            self.wk2.weight.copy_(second)

    def forward(
        self, x_r: Tensor, table: BankTable, block_start: Tensor, num_select: int, collect: bool = False
    ):
        batch, kv_heads, group, n_qblocks, dim = x_r.shape
        device = x_r.device
        ctx = contextlib.nullcontext() if collect else torch.no_grad()
        with ctx:
            slot_ids = torch.arange(table.bank_capacity, device=device).view(1, 1, 1, -1)
            valid_slot = (slot_ids < table.bank_len.unsqueeze(-1)) & table.slot_valid  # [B, Hkv, NB, cap] (audit: unwritten slots excluded)
            kf = table.k.to(torch.float32)
            vf = valid_slot.to(kf.dtype)
            k1 = self.wk1(kf) * vf.unsqueeze(-1)                  # [B, Hkv, NB, cap, dh]
            k2 = self.wk2(kf) * vf.unsqueeze(-1)
            q1 = self.wq1(x_r)                                    # [B, Hkv, G, NBq, dh]
            q2 = self.wq2(x_r)
            tri = torch.einsum("bhinx,bhiny->bhixy", k1, k2)      # [B, Hkv, NB, dh, dh]
            scores = torch.einsum("bhgtx,bhixy,bhgty->bhgti", q1, tri, q2) / math.sqrt(self.dh)
            scores = scores.mean(dim=2)  # one selection per (batch, KV head, query block)
            eligible = (table.bank_len > 0).unsqueeze(2) & (
                table.bank_end.unsqueeze(2) < block_start.view(1, 1, -1, 1)
            )
            masked = scores.masked_fill(~eligible, -torch.inf)
            order = torch.argsort(masked, dim=-1, descending=True, stable=True)
            order = order[..., :num_select]
        if collect:
            return order, scores, eligible
        return order


class IndexerBankRouter(nn.Module):
    """Level 1 scoring via a DSA-style lightning indexer over bank summaries
    (reconstructed SubQ selector math, docs/SUBQ_MATH.md sections 4-5).

    Per indexer head h with low-dim projections (d_idx), the bank summary is
    the indexer-key centroid mu_c; the score combines per-head ReLU inner
    products with query-dependent head weights:

        s_c = sum_h w_t[h] * ReLU(<q_idx_t[h], mu_idx_c[h]>) / sqrt(d_idx)

    ReLU keeps scores non-negative (antagonistic pairs contribute zero), the
    variance-free summary keeps selection linear in sequence length. Same
    forward signature as BankRouter; collect=True exposes gradful scores so
    the teacher-probe routing loss (DSA-style indexer distillation) trains
    the projections and head weights.
    """

    def __init__(self, head_dim: int, d_idx: int = 32, n_heads_idx: int = 4):
        super().__init__()
        if head_dim < 8 or d_idx < 4 or n_heads_idx < 1:
            raise ValueError("head_dim >= 8, d_idx >= 4, n_heads_idx >= 1 required")
        self.d_idx = d_idx
        self.H = n_heads_idx
        self.wq = nn.Linear(head_dim, n_heads_idx * d_idx)
        self.wk = nn.Linear(head_dim, n_heads_idx * d_idx)
        self.ww = nn.Linear(head_dim, n_heads_idx)
        nn.init.zeros_(self.ww.weight)
        nn.init.zeros_(self.ww.bias)  # uniform head weights at init

    def forward(
        self, x_r: Tensor, table: BankTable, block_start: Tensor, num_select: int, collect: bool = False
    ):
        batch, kv_heads, group, n_qblocks, dim = x_r.shape
        device = x_r.device
        num_banks, cap = table.num_banks, table.bank_capacity
        ctx = contextlib.nullcontext() if collect else torch.no_grad()
        with ctx:
            slot_ids = torch.arange(cap, device=device).view(1, 1, 1, -1)
            valid_slot = (slot_ids < table.bank_len.unsqueeze(-1)) & table.slot_valid  # [B, Hkv, NB, cap] (audit: unwritten slots excluded)
            kf = table.k.to(torch.float32)
            vf = valid_slot.to(kf.dtype)
            k_idx = self.wk(kf).view(batch, kv_heads, num_banks, cap, self.H, self.d_idx)
            denom = vf.sum(-1, keepdim=True).clamp(min=1.0)  # [B, Hkv, NB, 1]
            mu = (k_idx * vf.unsqueeze(-1).unsqueeze(-1)).sum(3) / denom.unsqueeze(-1)  # [B,Hkv,NB,1,1]
            q_idx = self.wq(x_r).view(batch, kv_heads, group, n_qblocks, self.H, self.d_idx)
            w = torch.softmax(self.ww(x_r), dim=-1)  # [B, Hkv, G, NBq, H]
            dot = F.relu(torch.einsum("bmgthd,bmnhd->bmgtnh", q_idx, mu))
            scores = torch.einsum("bmgth,bmgtnh->bmgtn", w, dot) / math.sqrt(self.d_idx)
            scores = scores.mean(dim=2)  # one selection per (batch, KV head, query block)
            eligible = (table.bank_len > 0).unsqueeze(2) & (
                table.bank_end.unsqueeze(2) < block_start.view(1, 1, -1, 1)
            )
            masked = scores.masked_fill(~eligible, -torch.inf)
            order = torch.argsort(masked, dim=-1, descending=True, stable=True)
            order = order[..., :num_select]
        if collect:
            return order, scores, eligible
        return order


class SeerBankRouter(nn.Module):
    """Level 1 scoring via a SeerAttention-style low-rank bilinear gate.

    Bank features are max+min pooled valid keys (SeerAttention pools K with
    max+min; Q is block-mean already), projected jointly with the routing
    query into a shared d_r space:

        s_j = < W_a q_i , W_b [max_j(K); min_j(K)] > / sqrt(d_r)

    Same forward signature as BankRouter; collect=True exposes gradful scores
    for the teacher-probe routing loss (SeerAttention trains its gate by MSE
    against max-pooled dense attention; our soft-CE over teacher mass is the
    mass-normalized equivalent).
    """

    def __init__(self, head_dim: int, d_r: int = 64):
        super().__init__()
        if head_dim < 8 or d_r < 8:
            raise ValueError("head_dim >= 8 and d_r >= 8 required")
        self.d_r = d_r
        self.wa = nn.Linear(head_dim, d_r, bias=False)
        self.wb = nn.Linear(2 * head_dim, d_r, bias=False)

    def forward(
        self, x_r: Tensor, table: BankTable, block_start: Tensor, num_select: int, collect: bool = False
    ):
        batch, kv_heads, group, n_qblocks, dim = x_r.shape
        device = x_r.device
        ctx = contextlib.nullcontext() if collect else torch.no_grad()
        with ctx:
            slot_ids = torch.arange(table.bank_capacity, device=device).view(1, 1, 1, -1)
            valid_slot = (slot_ids < table.bank_len.unsqueeze(-1)) & table.slot_valid  # [B, Hkv, NB, cap] (audit: unwritten slots excluded)
            kf = table.k.to(torch.float32)
            neg = torch.finfo(kf.dtype).min
            pos = torch.finfo(kf.dtype).max
            kmax = kf.masked_fill(~valid_slot.unsqueeze(-1), neg).amax(dim=3)   # [B,Hkv,NB,D]
            kmin = kf.masked_fill(~valid_slot.unsqueeze(-1), pos).amin(dim=3)
            kpool = torch.cat([kmax, kmin], dim=-1)                             # [B,Hkv,NB,2D]
            qa = self.wa(x_r)                                                   # [B,Hkv,G,NBq,d_r]
            kb = self.wb(kpool)                                                 # [B,Hkv,NB,d_r]
            scores = torch.einsum("bhgtr,bhnr->bhgtn", qa, kb) / math.sqrt(self.d_r)
            scores = scores.mean(dim=2)
            eligible = (table.bank_len > 0).unsqueeze(2) & (
                table.bank_end.unsqueeze(2) < block_start.view(1, 1, -1, 1)
            )
            masked = scores.masked_fill(~eligible, -torch.inf)
            order = torch.argsort(masked, dim=-1, descending=True, stable=True)
            order = order[..., :num_select]
        if collect:
            return order, scores, eligible
        return order


class QuestBoundRouter(nn.Module):
    """Level 1 scoring via Quest-style min/max page metadata (ICML 2024).

    Each bank stores element-wise min/max over its valid key slots; the score
    is a certified upper bound on the best inner product between the routing
    query and ANY slot of the bank:

        s_j = sum_c max(q_c * kmin_{j,c}, q_c * kmax_{j,c}) / sqrt(d)

    Parameter-free and training-free: the ranking is correct w.r.t. the bound
    (a bank containing the best-matching slot can never be ranked below a bank
    whose bound is lower). Ties break by stable creation order (stable argsort).
    """

    def forward(
        self, x_r: Tensor, table: BankTable, block_start: Tensor, num_select: int, collect: bool = False
    ):
        batch, kv_heads, group, n_qblocks, dim = x_r.shape
        device = x_r.device
        ctx = contextlib.nullcontext() if collect else torch.no_grad()
        with ctx:
            slot_ids = torch.arange(table.bank_capacity, device=device).view(1, 1, 1, -1)
            valid_slot = (slot_ids < table.bank_len.unsqueeze(-1)) & table.slot_valid  # [B, Hkv, NB, cap] (audit: unwritten slots excluded)
            kf = table.k.to(torch.float32)
            kmin = kf.masked_fill(~valid_slot.unsqueeze(-1), torch.finfo(kf.dtype).max).amin(dim=3)
            kmax = kf.masked_fill(~valid_slot.unsqueeze(-1), torch.finfo(kf.dtype).min).amax(dim=3)
            q = x_r.unsqueeze(4)  # [B, Hkv, G, NBq, 1, d]
            prod_min = q * kmin.unsqueeze(2).unsqueeze(3)  # [B, Hkv, G, NBq, NB, d]
            prod_max = q * kmax.unsqueeze(2).unsqueeze(3)
            scores = torch.maximum(prod_min, prod_max).sum(-1) / math.sqrt(dim)
            scores = scores.mean(dim=2)  # one selection per (batch, KV head, query block)
            eligible = (table.bank_len > 0).unsqueeze(2) & (
                table.bank_end.unsqueeze(2) < block_start.view(1, 1, -1, 1)
            )
            masked = scores.masked_fill(~eligible, -torch.inf)
            order = torch.argsort(masked, dim=-1, descending=True, stable=True)
            order = order[..., :num_select]
        if collect:
            return order, scores, eligible
        return order


class SSARouter(nn.Module):
    """Level 2: second-cumulant block scoring inside the selected banks."""

    def __init__(self, config: DBConfig):
        super().__init__()
        self.config = config

    def forward(
        self, x_r: Tensor, table: BankTable, bank_idx: Tensor, block_start: Tensor, collect: bool = False
    ):
        """Return (token_slots, token_valid, token_pos) for the top-kappa blocks.

        token_slots: [B, Hkv, NBq, kappa, BC] long; flat slot inside the bank
        archive ([B, Hkv, NB*cap, D] view). token_valid marks slots that hold a
        real compressed token; token_pos is the raw end position of each slot.
        With ``collect=True`` the flat pre-mask block scores are returned with
        gradients and the keep-mask for the teacher-probe routing loss.
        """
        cfg = self.config
        batch, kv_heads, group, n_qblocks, dim = x_r.shape
        device = x_r.device
        num_banks, cap = table.num_banks, table.bank_capacity
        bc = cfg.ssa_block_size
        blocks_per_bank = cap // bc
        kappa = cfg.ssa_top_blocks
        ctx = contextlib.nullcontext() if collect else torch.no_grad()

        with ctx:
            # Block statistics: no-grad statistics even in collect mode — the
            # routing gradient flows through the mean-logit term (x_r), while
            # the covariance branch would only add graph weight on a T4.
            with torch.no_grad():
                kf = table.k.reshape(batch, kv_heads, num_banks, blocks_per_bank, bc, dim)
                slot_ids = torch.arange(cap, device=device).view(1, 1, 1, blocks_per_bank, bc)
                vlen = slot_ids < table.bank_len.unsqueeze(-1).unsqueeze(-1)
                slot_ok = table.slot_valid.reshape(batch, kv_heads, num_banks, blocks_per_bank, bc)
                valid = vlen & slot_ok  # audit: unwritten slots excluded
                means, covariance, count = _masked_block_stats(kf, valid)

                block_ids = torch.arange(blocks_per_bank, device=device) * bc  # [nBlk]
                has_tokens = count > 0  # [B, Hkv, NB, nBlk]
                # Raw end position of each block's last valid token.
                block_end = table.bank_start.unsqueeze(-1) \
                    + (block_ids.view(1, 1, 1, -1) + count.to(torch.long)) * cfg.csa_stride - 1
                past = block_end.unsqueeze(2) < block_start.view(1, 1, -1, 1, 1)  # [B, Hkv, NBq, NB, nBlk]

                variance = torch.einsum("bhgtd,bhncde,bhgte->bhgtnc", x_r / math.sqrt(dim), covariance, x_r / math.sqrt(dim))
                variance = variance.clamp_min(0).mean(dim=2)

            # bank_idx holds BANK ids — scatter into the num_banks dim (3), not NBq
            selected = torch.zeros(batch, kv_heads, n_qblocks, num_banks, device=device, dtype=torch.bool)
            selected = selected.scatter(3, bank_idx, torch.ones_like(bank_idx, dtype=torch.bool))

            keep = selected.unsqueeze(-1) & has_tokens.unsqueeze(2) & past
            mean_logit = torch.einsum("bhgtd,bhncd->bhgtnc", x_r / math.sqrt(dim), means).mean(dim=2)
            scores = mean_logit + (cfg.beta / 2.0) * variance  # [B, Hkv, NBq, NB, nBlk]
            flat_scores = scores.reshape(batch, kv_heads, n_qblocks, num_banks * blocks_per_bank)
            keep_flat = keep.reshape(batch, kv_heads, n_qblocks, num_banks * blocks_per_bank)
            masked = flat_scores.masked_fill(~keep_flat, -torch.inf)
            order = torch.argsort(masked, dim=-1, descending=True, stable=True)[..., :kappa]
            # When fewer than kappa blocks are kept, argsort pads the selection with
            # NON-kept blocks (unselected banks, empty, or not ending before the
            # query block). Their tokens used to be read anyway (causal only through
            # the final position mask) — duplicating the local window for early
            # queries and breaking the "only past blocks are selected" contract
            # (audit-2). strict_select drops them.
            sel_keep = keep_flat.gather(-1, order)  # [B, Hkv, NBq, kappa]

        n_sel, c_sel = order // blocks_per_bank, order % blocks_per_bank  # [B, Hkv, NBq, kappa]

        with torch.no_grad():
            tok_slot = (n_sel * cap + c_sel * bc).unsqueeze(-1) + torch.arange(bc, device=device)
            blen_sel = table.bank_len.unsqueeze(2).expand(-1, -1, n_qblocks, -1).gather(3, n_sel)
            token_pos = table.token_pos.reshape(batch, kv_heads, -1).gather(
                2, tok_slot.reshape(batch, kv_heads, -1)
            ).reshape(batch, kv_heads, n_qblocks, kappa, bc)
            # audit: unwritten slots (token_pos < 0) excluded from the support
            token_valid = (torch.arange(bc, device=device).view(1, 1, 1, 1, -1) < (
                blen_sel.unsqueeze(-1) - (c_sel * bc).unsqueeze(-1)
            ).clamp(min=0)) & (token_pos >= 0)
            if cfg.strict_select:
                token_valid = token_valid & sel_keep.unsqueeze(-1)
        if collect:
            return tok_slot, token_valid, token_pos, flat_scores, keep_flat
        return tok_slot, token_valid, token_pos
