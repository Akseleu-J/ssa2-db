"""Layer-level NaN bisect for the db24 'all' stack (lnm + middle + sink).

Each combo trains SSA2DBLayerModules params (compressors / sink / router) with
AdamW for N steps against a fixed dense-attention target, and reports the first
step where KL goes non-finite plus the param that exploded. CPU, small dims.
"""
import sys, types, itertools, math, torch
import torch.nn.functional as F

SRC = sys.argv[1] if len(sys.argv) > 1 else "src"
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg

from ssa2_db.config import DBConfig
from ssa2_db.attention import SSA2DBLayerModules, ssa2_sparse_attention

torch.manual_seed(0)
L, D, hq, hkv = 512, 64, 4, 2
STEPS = 120
LR = 2e-4

q = torch.randn(1, hq, L, D)
k = torch.randn(1, hkv, L, D) * 0.5
v = torch.randn(1, hkv, L, D) * 0.5

# dense target (exact softmax attention, same GQA grouping as the module)
qg = q.view(1, hkv, hq // hkv, L, D)
scale = 1.0 / math.sqrt(D)
att = torch.softmax(torch.einsum("bhgqd,bhkd->bhgqk", qg, k) * scale, dim=-1)
target = torch.einsum("bhgqk,bhkd->bhgqd", att, v).reshape(1, L, hq, D)

COMBOS = [
    ("base", {}),
    ("lnm", {"ln_m_bias": True}),
    ("mid", {"middle_window": 128}),
    ("sink", {"attn_sink": True}),
    ("lnm+mid", {"ln_m_bias": True, "middle_window": 128}),
    ("lnm+sink", {"ln_m_bias": True, "attn_sink": True}),
    ("mid+sink", {"middle_window": 128, "attn_sink": True}),
    ("all", {"ln_m_bias": True, "middle_window": 128, "attn_sink": True}),
]

print(f"{'combo':10s} {'first nan step':>14s}  {'final KL':>10s}  sink max | worst param")
for name, flags in COMBOS:
    torch.manual_seed(0)
    cfg = DBConfig(local_window=128, query_block=64, csa_stride=4, bank_micro=8,
                   bank_min_micros=2, bank_cap_micros=8, top_banks=2,
                   ssa_block_size=16, ssa_top_blocks=2, csa_mode="softmax2", **flags)
    m = SSA2DBLayerModules(cfg, hkv, D, hq)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    first_nan, final_kl, worst = None, None, ""
    for t in range(STEPS):
        opt.zero_grad(set_to_none=True)
        out = ssa2_sparse_attention(q, k, v, m)
        loss = F.kl_div(F.log_softmax(out.reshape(1, L, hq, D).float(), dim=-1),
                        F.softmax(target, dim=-1), reduction="batchmean")
        if not torch.isfinite(loss):
            first_nan = t
            break
        loss.backward()
        gnorm = max((p.grad.norm().item() if p.grad is not None else 0.0) for p in params)
        for pn, p in m.named_parameters():
            if not torch.isfinite(p).all() and worst == "":
                worst = pn
        opt.step()
        final_kl = float(loss.detach())
        if gnorm > 1e6:
            worst = f"grad-norm {gnorm:.1e} @step {t}"
            first_nan = f"expl {t}"
            break
    sink_max = ""
    if m.sink_logit is not None:
        sink_max = f"{float(m.sink_logit.detach().abs().max()):.3f}"
    print(f"{name:10s} {str(first_nan):>14s}  {final_kl if final_kl is not None else float('nan'):>10.4f}  "
          f"{sink_max:>8s} | {worst[:60]}")
