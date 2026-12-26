"""Dense-teacher attention probe for routing supervision.

The teacher's causal softmax probabilities are reduced onto the raw token
ranges of the student's banks and blocks, pooled per query block, and the
probability chunk is freed immediately — the full [L, L] matrix is never
materialized. The student's routing scores (stashed with gradients by
``ssa2_sparse_attention`` when ``cfg.routing_supervision`` is on) are then
supervised toward this mass with a soft cross-entropy, which finally gives
``router_q`` a gradient.

Usage per training step:
    s_logits = student(input_ids=x).logits          # stashes mods.last_route
    with TeacherRoutingProbe(teacher, [l.self_attn.ssa2 for l in student.model.layers], cfg) as probe:
        t_logits = teacher(input_ids=x).logits      # accumulates probe.mass
    route_loss = routing_ce_loss(student, probe)
"""

from __future__ import annotations

import math
from types import MethodType

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .config import DBConfig


def _teacher_project(module, hidden_states, position_embeddings, head_dim):
    shape = (*hidden_states.shape[:-1], -1, head_dim)
    q = module.q_proj(hidden_states).view(shape).transpose(1, 2)
    k = module.k_proj(hidden_states).view(shape).transpose(1, 2)
    v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    return q, k, v


def _attention_dims(module):
    """Head geometry with config fallbacks (mirrors qwen_patch)."""
    config = module.config
    num_heads = getattr(module, "num_heads", None) or config.num_attention_heads
    num_kv_heads = getattr(module, "num_key_value_heads", None) or config.num_key_value_heads
    head_dim = getattr(module, "head_dim", None) or getattr(config, "head_dim", None)
    if not head_dim:
        head_dim = config.hidden_size // num_heads
    return int(num_heads), int(num_kv_heads), int(head_dim)


class TeacherRoutingProbe:
    """Patches the teacher for one forward pass and collects per-layer mass."""

    def __init__(self, teacher_model, modules, config: DBConfig, query_chunk: int = 512):
        self.model = teacher_model
        self.modules = list(modules)  # SSA2DBLayerModules per decoder layer, in order
        self.config = config
        self.query_chunk = query_chunk
        self.mass: dict[int, dict[str, Tensor]] = {}
        self._originals: dict[int, object] = {}

    def __enter__(self):
        for idx, layer in enumerate(self.model.model.layers):
            module = layer.self_attn
            mods = self.modules[idx]
            if mods.last_route is None:
                raise RuntimeError(
                    f"layer {idx}: no stashed routing info — run the student forward first"
                )
            self._originals[idx] = module.forward
            module.forward = MethodType(self._make_forward(idx, mods), module)
        return self

    def __exit__(self, *exc):
        for idx, layer in enumerate(self.model.model.layers):
            layer.self_attn.forward = self._originals[idx]
        return False

    def _make_forward(self, layer_idx: int, mods):
        cfg = self.config
        chunk = self.query_chunk

        def forward(this, hidden_states, position_embeddings, attention_mask=None,
                    past_key_values=None, cache_position=None, **kwargs):
            if kwargs.get("output_attentions", False):
                raise ValueError("TeacherRoutingProbe does not materialize attention matrices")
            if past_key_values is not None and past_key_values.get_seq_length(getattr(this, "layer_idx", 0)) > 0:
                raise NotImplementedError("probe supports prefill only")
            num_heads, num_kv_heads, head_dim = _attention_dims(this)
            q, k, v = _teacher_project(this, hidden_states, position_embeddings, head_dim)
            batch, _, length, dim = q.shape
            group = num_heads // num_kv_heads
            block = cfg.query_block
            if length % block:
                raise ValueError("probe expects the query block to divide the sequence length")
            n_qblocks = length // block
            table = mods.last_route["table"]
            num_banks, cap = table.num_banks, table.bank_capacity
            n_blk = cap // cfg.ssa_block_size
            device = q.device
            scale = 1.0 / math.sqrt(dim)

            # key -> bank / block segment maps, per (batch, kv head); -1 = none
            bank_ids = torch.arange(num_banks, device=device).view(1, 1, num_banks, 1)
            block_vals = (torch.arange(num_banks, device=device).view(1, 1, num_banks, 1) * n_blk
                          + torch.arange(cap, device=device).view(1, 1, 1, cap) // cfg.ssa_block_size)
            slots = torch.arange(cap, device=device).view(1, 1, 1, cap)
            pos = table.bank_start.unsqueeze(-1) + slots * cfg.csa_stride
            valid = slots < (table.bank_len * cfg.csa_stride).to(torch.long).unsqueeze(-1)
            safe_pos = pos.clamp(min=0, max=length - 1)
            rows = batch * num_kv_heads
            flat_idx = safe_pos.reshape(rows, -1)
            bank_map = torch.full((batch, num_kv_heads, length), -1, dtype=torch.long, device=device)
            block_map = torch.full((batch, num_kv_heads, length), -1, dtype=torch.long, device=device)
            written = torch.zeros(batch, num_kv_heads, length, dtype=torch.bool, device=device)
            flat_bank = bank_map.view(rows, length)
            flat_block = block_map.view(rows, length)
            flat_written = written.view(rows, length)
            flat_bank.scatter_(1, flat_idx, bank_ids.expand(batch, num_kv_heads, -1, cap).reshape(rows, -1))
            flat_block.scatter_(1, flat_idx, block_vals.expand(batch, num_kv_heads, -1, cap).reshape(rows, -1))
            flat_written.scatter_(1, flat_idx, valid.expand(batch, num_kv_heads, -1, cap).reshape(rows, -1))
            bank_map = bank_map.masked_fill(~written, -1)
            block_map = block_map.masked_fill(~written, -1)

            k_exp = k.unsqueeze(2).expand(batch, num_kv_heads, group, length, dim).reshape(batch, num_heads, length, dim)
            v_exp = v.unsqueeze(2).expand(batch, num_kv_heads, group, length, dim).reshape(batch, num_heads, length, dim)
            out = torch.zeros_like(q)
            bank_pos = torch.zeros(batch, num_kv_heads, length, num_banks, device=device, dtype=torch.float32)
            block_pos = torch.zeros(batch, num_kv_heads, length, num_banks * n_blk, device=device, dtype=torch.float32)
            key_pos = torch.arange(length, device=device)

            for begin in range(0, length, chunk):
                end = min(begin + chunk, length)
                qc = q[:, :, begin:end].to(torch.float32)
                scores = torch.matmul(qc, k_exp.to(torch.float32).transpose(-1, -2)) * scale
                causal = key_pos.view(1, 1, 1, -1) <= torch.arange(begin, end, device=device).view(1, 1, -1, 1)
                probs = torch.softmax(scores.masked_fill(~causal, -torch.inf), dim=-1)
                out[:, :, begin:end] = (probs.to(v_exp.dtype) @ v_exp).to(out.dtype)
                pb = probs.reshape(batch, num_kv_heads, group, end - begin, length).sum(dim=2)
                kmask = (bank_map >= 0).unsqueeze(2).to(pb.dtype)  # key-side validity
                pb = pb * kmask
                kidx = bank_map.unsqueeze(2).expand(batch, num_kv_heads, end - begin, length).clamp(min=0)
                bank_pos[:, :, begin:end].scatter_add_(-1, kidx, pb)
                bidx = block_map.unsqueeze(2).expand(batch, num_kv_heads, end - begin, length).clamp(min=0)
                block_pos[:, :, begin:end].scatter_add_(-1, bidx, pb)

            # pool per query block: [B, Hkv, NBq, ...]
            bank_mass = bank_pos.reshape(batch, num_kv_heads, n_qblocks, block, num_banks).mean(dim=3)
            block_mass = block_pos.reshape(batch, num_kv_heads, n_qblocks, block, num_banks * n_blk).mean(dim=3)
            self.mass[layer_idx] = {"bank": bank_mass.detach(), "block": block_mass.detach()}
            out = out.transpose(1, 2).reshape(*hidden_states.shape[:-1], -1).contiguous()
            return this.o_proj(out), None

        return forward


def _soft_ce(scores: Tensor, mask: Tensor, mass: Tensor, eps: float = 1e-6) -> Tensor:
    """Row-wise soft CE against teacher mass, restricted to eligible candidates.

    Rows with zero eligible candidates (early query blocks have no bank or
    block ending before their start) are excluded: they carry no supervision
    and their all-``-inf`` scores would poison the loss with NaN.
    """
    p = mass.masked_fill(~mask, 0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=eps)
    q = torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=-1)
    ce = -(p * torch.log(q.clamp(min=eps))).sum(dim=-1)
    valid = mask.any(dim=-1)
    return torch.where(valid, ce, torch.zeros_like(ce)), valid


def _hard_bce(scores: Tensor, mask: Tensor, mass: Tensor, top_n: int, eps: float = 1e-6) -> Tensor:
    """Row-wise BCEWithLogits on the teacher's top-N mask (eligible candidates only).

    Order-only supervision: the routing scores feed a discrete argsort, so any
    monotone loss works; BCE on the teacher's hard top-N set pushes the student's
    positives above zero and negatives below zero.
    """
    safe_mass = mass.masked_fill(~mask, -torch.inf)
    target = torch.zeros_like(scores)
    top = torch.argsort(safe_mass, dim=-1, descending=True, stable=True)[..., :top_n]
    target.scatter_(-1, top, 1.0)
    target = target * mask.to(scores.dtype)
    ce = F.binary_cross_entropy_with_logits(scores, target, reduction="none")
    valid = mask.any(dim=-1)
    denom = mask.to(scores.dtype).sum(dim=-1).clamp(min=1.0)
    row = (ce * mask.to(scores.dtype)).sum(dim=-1) / denom
    return torch.where(valid, row, torch.zeros_like(row)), valid


def routing_ce_loss(
    model, probe: TeacherRoutingProbe, eps: float = 1e-6, mode: str = "soft_ce", top_n: int | None = None
) -> Tensor:
    """Mean bank+block routing loss across converted layers.

    mode="soft_ce": soft cross-entropy against the teacher's mass distribution.
    mode="hard_bce": BCEWithLogits against the teacher's hard top-N mask
    (top_n defaults to the config's top_banks).
    """
    parts = []
    for idx, layer in enumerate(model.model.layers):
        route = layer.self_attn.ssa2.last_route
        mass = probe.mass.get(idx)
        if route is None or mass is None:
            continue
        n = top_n
        if mode == "soft_ce":
            ce_bank, bank_valid = _soft_ce(route["bank_scores"], route["bank_eligible"], mass["bank"], eps)
            ce_block, block_valid = _soft_ce(route["block_scores"], route["block_keep"], mass["block"], eps)
        elif mode == "hard_bce":
            ce_bank, bank_valid = _hard_bce(route["bank_scores"], route["bank_eligible"], mass["bank"], n, eps)
            ce_block, block_valid = _hard_bce(
                route["block_scores"], route["block_keep"], mass["block"],
                max(1, n * (route["block_scores"].shape[-1] // max(1, route["bank_scores"].shape[-1]))), eps)
        elif mode == "mse":
            # SeerAttention canon: MSE between the student distribution and the
            # (row-normalized) teacher mass instead of cross-entropy.
            def _mse(scores, mask, teacher, eps):
                valid = mask.any(-1)
                masked = scores.masked_fill(~mask, -torch.inf)
                student = torch.softmax(masked, dim=-1)
                target = teacher / teacher.sum(-1, keepdim=True).clamp(min=eps)
                se = ((student - target) ** 2).sum(-1)
                return torch.where(valid, se, torch.zeros_like(se)), valid
            ce_bank, bank_valid = _mse(route["bank_scores"], route["bank_eligible"], mass["bank"].to(torch.float32), eps)
            ce_block, block_valid = _mse(route["block_scores"], route["block_keep"], mass["block"].to(torch.float32), eps)
        else:
            raise ValueError(f"unknown route loss mode: {mode}")
        bank_mean = (ce_bank * bank_valid).sum() / bank_valid.sum().clamp(min=1)
        block_mean = (ce_block * block_valid).sum() / block_valid.sum().clamp(min=1)
        part = bank_mean + block_mean
        c = layer.self_attn.ssa2.config
        pl_w = float(getattr(c, "route_pl_weight", 0.0))
        if pl_w and mode in ("soft_ce", "hard_bce"):
            # Plackett-Luce listwise term (MLI 2611.03768): log-probability the
            # student assigns to the teacher's top-N ORDER, on eligible rows.
            def _pl(scores, mask, teacher, n, eps):
                valid = mask.any(-1)
                masked = scores.masked_fill(~mask, -torch.inf)
                logp = torch.log_softmax(masked, dim=-1)
                top = torch.argsort(teacher, dim=-1, descending=True, stable=True)[..., :n]
                ll = logp.gather(-1, top).sum(-1)
                return torch.where(valid, -ll, torch.zeros_like(ll)), valid
            pl_bank, plb_valid = _pl(route["bank_scores"], route["bank_eligible"], mass["bank"].to(torch.float32),
                                     top_n or c.top_banks, eps)
            pl_block, plbl_valid = _pl(route["block_scores"], route["block_keep"], mass["block"].to(torch.float32),
                                       c.ssa_top_blocks, eps)
            pl_bank_mean = (pl_bank * plb_valid).sum() / plb_valid.sum().clamp(min=1)
            pl_block_mean = (pl_block * plbl_valid).sum() / plbl_valid.sum().clamp(min=1)
            part = part + pl_w * (pl_bank_mean + pl_block_mean)
        parts.append(part)
    if not parts:
        raise RuntimeError("no layers had stashed routing scores and probe mass")
    return torch.stack(parts).mean()


@torch.no_grad()
def bank_overlap(model, probe: TeacherRoutingProbe, top_n: int) -> tuple[float, list[float]]:
    """Mean fraction of the teacher's top-N banks that the student also ranks top-N."""
    layer_scores = []
    for idx, layer in enumerate(model.model.layers):
        route = layer.self_attn.ssa2.last_route
        mass = probe.mass.get(idx)
        if route is None or mass is None:
            continue
        scores = route["bank_scores"].detach().masked_fill(~route["bank_eligible"], -torch.inf)
        student_top = torch.argsort(scores, dim=-1, descending=True)[..., :top_n]
        teacher_top = torch.argsort(mass["bank"], dim=-1, descending=True)[..., :top_n]
        overlap = []
        for b in range(student_top.shape[0]):
            for h in range(student_top.shape[1]):
                for t in range(student_top.shape[2]):
                    s = set(student_top[b, h, t].tolist())
                    e = set(teacher_top[b, h, t].tolist())
                    overlap.append(len(s & e) / max(1, len(e)))
        if overlap:
            layer_scores.append(sum(overlap) / len(overlap))
    if not layer_scores:
        return 0.0, []
    return sum(layer_scores) / len(layer_scores), layer_scores
