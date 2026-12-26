"""Persistent whole-model Qwen2 retrofit for SSA2-DB (Transformers 4.57.1).

Every ``Qwen2Attention.forward`` is replaced by a MethodType wrapper that
projects + applies RoPE exactly like the pinned upstream implementation
(validated on Transformers 4.57.1, following the SSA2 sprint-1 retrofit), then
delegates the attention itself to ``ssa2_sparse_attention``. All layers are converted in place; the backbone is
frozen and only the attached ``SSA2DBLayerModules`` stay trainable. The MVP is
prefill-only: nonempty decode caches are rejected instead of being silently
mismanaged (incremental bank updates are phase 2). Conversion is persistent —
to revert, reload the model.
"""

from __future__ import annotations

from types import MethodType

import torch
from transformers import __version__ as transformers_version
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .attention import SSA2DBLayerModules, ssa2_sparse_attention
from .config import DBConfig
from .decode import ssa2_decode_step


def _check_model(model) -> None:
    if transformers_version != "4.57.1":
        raise RuntimeError("SSA2-DB retrofit is validated for transformers==4.57.1")
    if getattr(model.config, "model_type", None) != "qwen2":
        raise TypeError("This retrofit currently supports Qwen2/Qwen2.5 only")


def _project(module, hidden_states, position_embeddings, head_dim):
    shape = (*hidden_states.shape[:-1], -1, head_dim)
    q = module.q_proj(hidden_states).view(shape).transpose(1, 2)
    k = module.k_proj(hidden_states).view(shape).transpose(1, 2)
    v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    return q, k, v


def _attention_dims(module):
    """Head geometry with fallbacks: some 4.5x builds dropped module attributes."""
    config = module.config
    num_heads = getattr(module, "num_heads", None) or config.num_attention_heads
    num_kv_heads = getattr(module, "num_key_value_heads", None) or config.num_key_value_heads
    head_dim = getattr(module, "head_dim", None) or getattr(config, "head_dim", None)
    if not head_dim:
        head_dim = config.hidden_size // num_heads
    return int(num_heads), int(num_kv_heads), int(head_dim)


def convert_qwen_to_ssa2db(model, config: DBConfig | None = None):
    """Convert every attention layer in place; freeze the backbone.

    Call after the model is loaded (weights may still be on CPU). Trainable
    parameters afterwards: exactly the ``SSA2DBLayerModules`` children.
    """
    _check_model(model)
    cfg = config or DBConfig()
    mods_list = []
    for layer in model.model.layers:
        module = layer.self_attn
        if getattr(module, "ssa2", None) is not None:
            raise RuntimeError("Model is already converted to SSA2-DB")
        if getattr(module, "sliding_window", None) is not None:
            raise ValueError("Sliding attention layers are unsupported")
        num_heads, num_kv_heads, head_dim = _attention_dims(module)
        mods = SSA2DBLayerModules(cfg, num_kv_heads, head_dim, num_heads)
        module.ssa2 = mods  # submodule: moves/moves/saves with the model
        mods_list.append(mods)
        device = module.q_proj.weight.device
        if device.type != "meta":
            # fp32 master weights: bf16 params swallow AdamW steps smaller than
            # their ULP (2e-4 << ULP(0.25)≈1e-3), which freezes training. The
            # forward casts them to the activation dtype inside the compressor.
            mods.to(device=device, dtype=torch.float32)

        def forward(this, hidden_states, position_embeddings, attention_mask=None,
                    past_key_values=None, cache_position=None, **kwargs):
            if kwargs.get("output_attentions", False):
                raise ValueError("SSA2-DB does not materialize attention matrices")
            _, _, head_dim = _attention_dims(this)
            q, k, v = _project(this, hidden_states, position_embeddings, head_dim)
            mods = this.ssa2
            if getattr(mods, "decode_state", None) is not None:
                # chunked decode extension: ingest into banks, sparse support attention
                if past_key_values is None:
                    raise ValueError("decode mode requires an active cache (call engine.prefill first)")
                k_full, v_full = past_key_values.update(
                    k, v, getattr(this, "layer_idx", 0), {})
                out = ssa2_decode_step(q, k, v, k_full, v_full, mods)
                out = out.transpose(1, 2)  # decode returns [B, Hq, Lc, D] -> [B, Lc, Hq, D] for the shared reshape
            else:
                # train() mode is allowed: the frozen backbone has no dropout,
                # and distillation needs it for gradient checkpointing.
                if past_key_values is not None and past_key_values.get_seq_length(getattr(this, "layer_idx", 0)) > 0:
                    raise NotImplementedError(
                        "SSA2-DB: extension cache detected without decode state — use DecodeEngine")
                if past_key_values is not None:
                    past_key_values.update(k, v, getattr(this, "layer_idx", 0), {})
                out = ssa2_sparse_attention(q, k, v, mods)
            # ssa2_sparse_attention returns [B, L, Hq, D] (already transposed from
            # its internal [B, Hq, L, D] out6). Reshape DIRECTLY to [B, L, Hq*D]:
            # an extra transpose here put [B, Hq, L, D] into a [B, L, Hq*D] flatten,
            # scrambling positions into every o_proj row (audit-2 window-path drill:
            # window covering the whole input still lost ~11 nats vs truncation —
            # the root cause of the Phase-2 plateau invariance).
            out = out.reshape(*hidden_states.shape[:-1], -1).contiguous()
            return this.o_proj(out), None

        module.forward = MethodType(forward, module)

    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, SSA2DBLayerModules):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
    if cfg.archive_share > 1:
        # CLA-style donor share: members of a group reuse the group-start layer's
        # bank archive (compressors + manager). The donor runs first in the
        # sequential stack, so its table is ready by the time members need it.
        for idx, mods in enumerate(mods_list):
            g_start = (idx // cfg.archive_share) * cfg.archive_share
            if g_start != idx:
                mods.archive_donor = mods_list[g_start]

    return model


def trainable_parameters(model) -> list[torch.nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def trainable_state_dict(model) -> dict[str, torch.Tensor]:
    """CPU copies of the trainable (SSA2-DB) parameters, keyed by full name."""
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def load_trainable_state_dict(model, state_dict: dict[str, torch.Tensor]) -> None:
    """Copy a ``trainable_state_dict`` back into a converted model."""
    target = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    missing = target - set(state_dict)
    if missing:
        raise KeyError(f"state_dict is missing trainable keys: {sorted(missing)[:4]}...")
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in target:
                parameter.copy_(state_dict[name].to(device=parameter.device, dtype=parameter.dtype))
