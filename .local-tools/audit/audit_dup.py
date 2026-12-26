"""Audit check: compressed bank slots that duplicate RAW support (window / middle tier / rawsel).

A compressed slot with token_pos t summarizes raw tokens t-3..t. If those raw tokens are
also in the support (local window, middle tier, or a raw-read block), the same content is
counted twice in the softmax. Reports the share of valid compressed slots that are duplicated.
Usage: python .local-tools/audit/audit_dup.py src [L]   (L=2048 if CPU RAM is short)
"""
import sys, types, dataclasses, torch
pkg = types.ModuleType("ssa2_db"); pkg.__path__ = [sys.argv[1] + "/ssa2_db"]; sys.modules["ssa2_db"] = pkg
from ssa2_db.config import DBConfig
from ssa2_db.attention import SSA2DBLayerModules, ssa2_sparse_attention

torch.manual_seed(0)
L, D, HQ, HKV = int(sys.argv[2]) if len(sys.argv) > 2 else 4096, 32, 4, 2


def keys(seg=700):
    k = torch.randn(1, HKV, L, D) * 0.6
    dirs = torch.randn(1, HKV, L // seg + 1, D); dirs = dirs / dirs.norm(dim=-1, keepdim=True) * 3
    return k + dirs.gather(2, (torch.arange(L) // seg).view(1, 1, L, 1).expand(1, HKV, L, D))


def run(name, cfg):
    m = SSA2DBLayerModules(cfg, HKV, D, HQ).eval()
    cap = {}
    orig = m.ssa_router.forward
    def spy(*a, **kw):
        out = orig(*a, **kw); cap["valid"], cap["pos"] = out[1], out[2]; cap["scores"] = out[3] if len(out) > 3 else None
        cap["keep"] = out[4] if len(out) > 4 else None
        return out
    m.ssa_router.forward = spy
    q = torch.randn(1, HQ, L, D); k = keys(); v = torch.randn(1, HKV, L, D)
    with torch.no_grad():
        ssa2_sparse_attention(q, k, v, m)
    B, W, mw = cfg.query_block, cfg.local_window, cfg.middle_window
    nq = L // B
    pos = cap["pos"].reshape(1, HKV, nq, cfg.ssa_top_blocks, -1)
    val = cap["valid"].reshape(1, HKV, nq, cfg.ssa_top_blocks, -1)
    bstart = torch.arange(nq).view(1, 1, nq, 1, 1) * B
    raw_lo = bstart + B - W - mw                      # first raw position held by window+middle
    dup_wm = val & (pos - (cfg.csa_stride - 1) >= raw_lo)
    dup_raw = torch.zeros_like(val)
    if cfg.raw_read_blocks:                           # top-r of the SAME scores that pick the kappa blocks
        s = cap["scores"].masked_fill(~cap["keep"], -torch.inf)
        order = torch.argsort(s, dim=-1, descending=True, stable=True)[..., :cfg.ssa_top_blocks]
        top_r = s.topk(cfg.raw_read_blocks, dim=-1).indices
        in_r = (order.unsqueeze(-1) == top_r.unsqueeze(-2)).any(-1)          # [1,Hkv,NBq,kappa]
        dup_raw = val & in_r.unsqueeze(-1)
    n = val.sum().item()
    print(f"{name:26s}: valid compressed slots {n:7d} | duplicated by window/middle {dup_wm.sum().item()/n:6.1%}"
          f" | duplicated by raw-read blocks {dup_raw.sum().item()/n:6.1%}")


base = DBConfig(csa_mode="softmax2", ln_m_bias=True)
run("lnm (window only raw)", base)
run("lnm + middle 512", dataclasses.replace(base, middle_window=512))
run("lnm + rawsel2", dataclasses.replace(base, raw_read_blocks=2, routing_supervision=True))
