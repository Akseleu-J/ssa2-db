"""Audit check for the Phase 1 ladder (compose_ladder.py LADDER_FUNCS): logits/targets alignment.

Runs the ladder's own functions on an ORACLE mock model: every block token is
unique, and the mock's logit at input position i puts all mass on the block
successor of input token i. Whatever the rung's input layout (sink prefix,
renumbered or true positions, longer window), a correctly aligned scorer must
report NLL ~ 0 and KL ~ 0 on every rung; a misalignment gives ~30 nats.
(The v10 rungs L2/L3 scored the prefix predictions: 30.0 / 29.8 nats here.)

Usage: python .local-tools/audit/audit_ladder.py .local-tools/kaggle/compose_ladder.py
Exit code 1 on any misaligned rung.
"""
import math
import re
import sys
import types

import torch
import torch.nn.functional as F

src = open(sys.argv[1], encoding="utf-8").read()
funcs = re.search(r"LADDER_FUNCS = r'''(.*?)'''\.strip\(\)", src, re.S).group(1)
ns = {"torch": torch, "F": F, "math": math}
exec(funcs, ns)

V, L = 20000, 4096
torch.manual_seed(0)
blk = torch.randperm(V)[:L]                      # unique tokens -> successor map is well defined
succ = torch.full((V,), 0, dtype=torch.long)
succ[blk[:-1]] = blk[1:]


class OracleLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, position_ids=None, logits_to_keep=0):
        b, n = input_ids.shape
        logits = torch.zeros(b, n, V)
        logits.scatter_(2, succ[input_ids].unsqueeze(-1), 40.0)
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return types.SimpleNamespace(logits=logits)


res = ns["eval_ladder"](OracleLM(), blk.unsqueeze(0))
bad = []
for name, r in res.items():
    ok = r["ce"] < 1e-3 and r["kl"] < 1e-3
    print(f"{name:20s}: NLL {r['ce']:8.4f} | KL {r['kl']:8.4f} | targets {r['n']} -> {'aligned' if ok else 'MISALIGNED'}")
    if not ok:
        bad.append(name)
print("uniform-guess NLL would be ln V =", round(math.log(V), 2))
if bad:
    print("FAIL: misaligned rungs:", bad)
    sys.exit(1)
print("all rungs aligned")
