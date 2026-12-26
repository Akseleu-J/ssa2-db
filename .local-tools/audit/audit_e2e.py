import sys, types, re, math, dataclasses, torch
import torch.nn as nn, torch.nn.functional as F
SRC, COMPOSE = sys.argv[1], sys.argv[2]
pkg = types.ModuleType("ssa2_db"); pkg.__path__ = [SRC + "/ssa2_db"]; sys.modules["ssa2_db"] = pkg
from ssa2_db.config import DBConfig
from ssa2_db.attention import SSA2DBLayerModules, ssa2_sparse_attention
pkg.DBConfig, pkg.SSA2DBLayerModules, pkg.ssa2_sparse_attention = DBConfig, SSA2DBLayerModules, ssa2_sparse_attention
src = open(COMPOSE, encoding="utf-8").read()
MODELS = re.search(r"MODELS = r'''(.*?)'''\.strip\(\)", src, re.S).group(1)
exec(MODELS)   # the exact SmallLM / SSABlock / DenseBlock used by db06/db14/db19

V, L = 200, 511
cfg = DBConfig(local_window=32, query_block=32, csa_stride=4, bank_micro=4, bank_min_micros=2,
               bank_cap_micros=4, top_banks=2, ssa_block_size=16, ssa_top_blocks=2)

def test(name, model, ps=(100, 300, 450)):
    model.eval()
    torch.manual_seed(0)
    x = torch.randint(0, V, (2, L))
    with torch.no_grad():
        ref = model(x)
    for p in ps:
        x2 = x.clone(); x2[:, p:] = torch.randint(0, V, (2, L - p))
        with torch.no_grad():
            out = model(x2)
        diff = (out[:, :p] - ref[:, :p]).abs().amax(dim=(0, 2))
        leaked = (diff > 1e-4).nonzero().flatten()
        if len(leaked):
            print(f"{name:16s} tokens changed at >= {p}: logits changed at {len(leaked):3d} EARLIER positions "
                  f"({int(leaked[0])}..{int(leaked[-1])}), max|dlogit|={float(diff.max()):.2f}")
        else:
            print(f"{name:16s} tokens changed at >= {p}: causal")

torch.manual_seed(0)
test("DENSE control", SmallLM(V, sparse=False))
torch.manual_seed(0)
test("sparse avg", SmallLM(V, cfg=cfg, sparse=True))
torch.manual_seed(0)
test("sparse softmax2", SmallLM(V, cfg=dataclasses.replace(cfg, csa_mode="softmax2"), sparse=True))

# fixed dense block for reference: transpose before reshape
fixed = MODELS.replace("out = torch.matmul(torch.softmax(scores, dim=-1).to(v.dtype), v)\n        out = self.o_proj(out.reshape(B, L, -1))",
                       "out = torch.matmul(torch.softmax(scores, dim=-1).to(v.dtype), v)\n        out = self.o_proj(out.transpose(1, 2).reshape(B, L, -1))")
assert fixed != MODELS
ns = {}
exec("import torch, math\nimport torch.nn as nn\nimport torch.nn.functional as F\n" + fixed, ns)
torch.manual_seed(0)
test("DENSE fixed", ns["SmallLM"](V, sparse=False))
