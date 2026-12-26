import sys, types, torch
SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db"); pkg.__path__ = [SRC + "/ssa2_db"]; sys.modules["ssa2_db"] = pkg
from ssa2_db.config import DBConfig
from ssa2_db.attention import SSA2DBLayerModules, ssa2_sparse_attention
torch.manual_seed(1)
cfg = DBConfig()  # default retrofit config, no HOLA
D, hq, hkv, L = 32, 4, 2, 4096
m = SSA2DBLayerModules(cfg, hkv, D, hq).eval()
base = torch.randn(1, hkv, 1, D); base = base / base.norm(dim=-1, keepdim=True) * 3
other = -base  # opposite topic -> cos < 0.5 -> forces a bank close
q = torch.randn(1, hq, L, D); v = torch.randn(1, hkv, L, D)
k = base + 0.3 * torch.randn(1, hkv, L, D)            # one topic: banks close only at capacity
with torch.no_grad():
    ref = ssa2_sparse_attention(q, k, v, m)
for p in (1100, 2650, 3150):
    k2 = k.clone(); k2[:, :, p:] = other + 0.3 * torch.randn(1, hkv, L - p, D)   # topic switch AFTER p
    with torch.no_grad():
        out = ssa2_sparse_attention(q, k2, v, m)
    diff = (out[:, :p] - ref[:, :p]).abs().amax(dim=(0, 2, 3))
    leaked = (diff > 1e-5).nonzero().flatten()
    msg = f"LEAK at {len(leaked)} earlier positions ({int(leaked[0])}..{int(leaked[-1])}), max|d|={float(diff.max()):.3f}" if len(leaked) else "causal"
    print(f"keys change only at positions >= {p}: {msg}")
