"""Dynamic banks with information-saturation closure (GDN-3-style lifecycle).

Compressed tokens stream into the open bank. A micro-chunk of ``bank_micro``
compressed tokens closes the current bank when

  (a) its centroid's cosine similarity to the running bank centroid drops below
      ``sat_sim_threshold`` while the bank already holds ``bank_min_micros``
      micro-chunks (information saturation), or
  (b) the hard capacity is reached.

Closed banks are archived; the partially filled tail stays open and remains
routable like any other bank. Boundaries are decided per (batch, KV head); all
decisions are branchless tensor ops (no ``.item()``), so tensor shapes stay
static and the code is XLA-safe.

MVP scope: stateless ``ingest`` of a full prefill. Incremental decode updates
are phase 2. The bank structure is planned under ``no_grad``; bank contents are
scattered from the (differentiable) compressed K/V, so gradients reach the
compressor through every gathered value.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

from .config import DBConfig


@dataclass
class BankTable:
    """Padded bank archive built from one prefill pass.

    k, v:          [B, Hkv, NB, cap, D] bank contents (invalid slots are zero).
    token_pos:     [B, Hkv, NB, cap] long; raw end position of each compressed
                   slot (the last raw token it summarizes).
    bank_len:      [B, Hkv, NB] float; valid compressed tokens per bank.
    bank_start:    [B, Hkv, NB] long; raw start position of each bank.
    bank_end:      [B, Hkv, NB] long; raw end position of each bank's last
                   valid token (negative for empty banks).
    """

    k: Tensor
    v: Tensor
    token_pos: Tensor
    bank_len: Tensor
    bank_start: Tensor
    bank_end: Tensor
    slot_valid: Tensor   # [B, Hkv, NB, cap] bool: slot written this pass AND within bank_len

    @property
    def num_banks(self) -> int:
        return self.k.shape[2]

    @property
    def bank_capacity(self) -> int:
        return self.k.shape[3]


class DynamicBankManager:
    """Plans bank boundaries from K centroids and scatters K/V into the archive."""

    def __init__(self, config: DBConfig):
        self.config = config

    @torch.no_grad()
    def _plan(self, k_csa: Tensor, lc_real: int) -> dict:
        cfg = self.config
        micro = cfg.bank_micro
        batch, kv_heads, lc, dim = k_csa.shape
        device = k_csa.device
        cap = cfg.bank_capacity
        min_size = cfg.min_bank_size
        padded_lc = lc + (-lc) % micro
        n_micro = padded_lc // micro
        num_banks = n_micro // cfg.bank_min_micros + 1

        chunk_starts = torch.arange(n_micro, device=device) * micro
        real = (chunk_starts + micro).clamp(max=lc_real) - chunk_starts  # [n_micro]
        real_f = real.to(torch.float32)

        count = torch.zeros(batch, kv_heads, device=device)
        moments = torch.zeros(batch, kv_heads, dim, device=device)
        bank_idx = torch.zeros(batch, kv_heads, device=device, dtype=torch.long)
        open_start = torch.zeros(batch, kv_heads, device=device, dtype=torch.long)
        lengths = torch.zeros(batch, kv_heads, num_banks, device=device)
        starts = torch.zeros(batch, kv_heads, num_banks, device=device, dtype=torch.long)
        ends = torch.zeros(batch, kv_heads, num_banks, device=device, dtype=torch.long)

        values = k_csa.detach().to(torch.float32)
        assign: list[Tensor] = []
        offsets: list[Tensor] = []
        for m in range(n_micro):
            chunk = values[:, :, m * micro:(m + 1) * micro, :]
            chunk_sum = chunk.sum(dim=2)
            chunk_centroid = chunk_sum / real_f[m].clamp(min=1.0)
            run_centroid = moments / count.clamp(min=1.0).unsqueeze(-1)
            full_micro = real_f[m] >= micro
            if cfg.bank_close == "info_var":
                # GDN3 B1/DLA state-variation proxy on key centroids: close when
                # the new chunk CHANGED the running summary a lot (high relative
                # RMS shift), instead of when cosine similarity dropped.
                rms_new = chunk_centroid.norm(dim=-1) / (dim ** 0.5)
                rms_run = run_centroid.norm(dim=-1) / (dim ** 0.5)
                info = (rms_new - rms_run).abs() / (rms_run + 1e-6)
                saturated = (info > cfg.info_var_threshold) & (count >= min_size)
            else:
                similarity = (chunk_centroid * run_centroid).sum(-1) / (
                    chunk_centroid.norm(dim=-1) * run_centroid.norm(dim=-1) + 1e-6
                )
                saturated = (similarity < cfg.sat_sim_threshold) & (count >= min_size)
            overflowing = count + real_f[m] > cap
            # Capacity closure is decided by the bank's own (purely past) count and
            # fires BEFORE ingesting the chunk. Content closure (audit F0.5) must
            # not depend on keys beyond the bank's end, so it fires AFTER the chunk
            # joins the bank: the dissimilar chunk stays in the bank it dissented
            # from, and the boundary at (m+1)*micro is explained by keys <=
            # (m+1)*micro*csa_stride-1 — strictly causal for every later query.
            close_pre = full_micro & overflowing

            slot = bank_idx.unsqueeze(-1)
            lengths = lengths.scatter(
                2, slot, torch.where(close_pre, count, lengths.gather(2, slot).squeeze(-1)).unsqueeze(-1)
            )
            starts = starts.scatter(
                2, slot,
                torch.where(close_pre, open_start, starts.gather(2, slot).squeeze(-1)).unsqueeze(-1),
            )
            bank_end_now = m * micro * cfg.csa_stride - 1
            ends = ends.scatter(
                2, slot,
                torch.where(close_pre, torch.full_like(open_start, bank_end_now),
                            ends.gather(2, slot).squeeze(-1)).unsqueeze(-1),
            )
            bank_idx = bank_idx + close_pre.to(torch.long)
            open_start = torch.where(close_pre, torch.full_like(open_start, m * micro), open_start)

            count = torch.where(close_pre, real_f[m], count + real_f[m])
            moments = torch.where(close_pre.unsqueeze(-1), chunk_sum, moments + chunk_sum)
            assign.append(bank_idx.clone())
            offsets.append(m * micro - open_start)

            close_post = full_micro & saturated & ~close_pre
            bank_end_post = (m + 1) * micro * cfg.csa_stride - 1
            slot = bank_idx.unsqueeze(-1)
            lengths = lengths.scatter(
                2, slot, torch.where(close_post, count, lengths.gather(2, slot).squeeze(-1)).unsqueeze(-1)
            )
            starts = starts.scatter(
                2, slot,
                torch.where(close_post, open_start, starts.gather(2, slot).squeeze(-1)).unsqueeze(-1),
            )
            ends = ends.scatter(
                2, slot,
                torch.where(close_post, torch.full_like(open_start, bank_end_post),
                            ends.gather(2, slot).squeeze(-1)).unsqueeze(-1),
            )
            bank_idx = bank_idx + close_post.to(torch.long)
            open_start = torch.where(close_post, torch.full_like(open_start, (m + 1) * micro), open_start)
            count = torch.where(close_post, torch.zeros_like(count), count)
            moments = torch.where(close_post.unsqueeze(-1), torch.zeros_like(moments), moments)

        slot = bank_idx.unsqueeze(-1)
        lengths = lengths.scatter(
            2, slot, torch.where(count > 0, count, lengths.gather(2, slot).squeeze(-1)).unsqueeze(-1)
        )
        starts = starts.scatter(
            2, slot,
            torch.where(count > 0, open_start, starts.gather(2, slot).squeeze(-1)).unsqueeze(-1),
        )
        tail_end = lc_real * cfg.csa_stride - 1
        ends = ends.scatter(
            2, slot,
            torch.where(count > 0, torch.full_like(open_start, tail_end),
                        ends.gather(2, slot).squeeze(-1)).unsqueeze(-1),
        )
        return {
            "assign": torch.stack(assign).permute(1, 2, 0).contiguous(),  # [B, Hkv, n_micro]
            "offset": torch.stack(offsets).permute(1, 2, 0).contiguous(),
            "bank_len": lengths,
            "bank_start": starts * cfg.csa_stride,
            "bank_end": ends,
            "num_banks": num_banks,
            "capacity": cap,
            "micro": micro,
            "padded_lc": padded_lc,
        }

    def ingest(self, k_csa: Tensor, v_csa: Tensor, lc_real: int) -> BankTable:
        """Archive one prefill's compressed K/V into padded banks.

        ``k_csa``/``v_csa`` keep their gradients; the bank structure does not.
        """
        if k_csa.shape != v_csa.shape:
            raise ValueError("k_csa and v_csa must share shape")
        if not 0 < lc_real <= k_csa.shape[2]:
            raise ValueError("lc_real must be within the compressed length")
        plan = self._plan(k_csa, lc_real)
        cfg = self.config
        batch, kv_heads, lc, dim = k_csa.shape
        num_banks, cap, micro = plan["num_banks"], plan["capacity"], plan["micro"]
        padded_lc = plan["padded_lc"]
        device = k_csa.device
        pad = padded_lc - lc
        if pad:
            k_csa = F.pad(k_csa, (0, 0, 0, pad))
            v_csa = F.pad(v_csa, (0, 0, 0, pad))

        base = plan["assign"] * cap + plan["offset"]  # [B, Hkv, n_micro]
        slots = (base.unsqueeze(-1) + torch.arange(micro, device=device)).reshape(batch, kv_heads, padded_lc)
        slots = slots.clamp(max=num_banks * cap - 1)
        flat = num_banks * cap

        bank_k = torch.zeros(batch, kv_heads, flat, dim, device=device, dtype=k_csa.dtype)
        bank_k = bank_k.scatter(2, slots.unsqueeze(-1).expand(-1, -1, -1, dim),
                                k_csa.reshape(batch, kv_heads, padded_lc, dim))
        bank_v = torch.zeros(batch, kv_heads, flat, dim, device=device, dtype=v_csa.dtype)
        bank_v = bank_v.scatter(2, slots.unsqueeze(-1).expand(-1, -1, -1, dim),
                                v_csa.reshape(batch, kv_heads, padded_lc, dim))
        # Sentinel -1: slots no chunk wrote keep cidx = -1 -> token_pos = -3 < 0.
        # Zero-init made unwritten slots report token_pos = 3 (a VALID early raw
        # position), so which slots looked written depended on future values —
        # a non-causal leak (external audit, Phase 0.5).
        cidx = torch.full((batch, kv_heads, flat), -1, device=device, dtype=torch.long)
        cidx = cidx.scatter(2, slots, torch.arange(padded_lc, device=device).expand(batch, kv_heads, -1))
        slot_valid = (cidx >= 0).reshape(batch, kv_heads, num_banks, cap)
        token_pos = cidx.reshape(batch, kv_heads, num_banks, cap) * cfg.csa_stride + (cfg.csa_stride - 1)

        return BankTable(
            k=bank_k.reshape(batch, kv_heads, num_banks, cap, dim),
            v=bank_v.reshape(batch, kv_heads, num_banks, cap, dim),
            token_pos=token_pos,
            slot_valid=slot_valid,
            bank_len=plan["bank_len"],
            bank_start=plan["bank_start"],
            bank_end=plan["bank_end"],
        )
