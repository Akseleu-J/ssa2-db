"""Diagnose the p=3990 kv-perturbation leak at default(retrofit) config.

Q1: how often does it leak across seeds?
Q2: for a leaking seed, what couples queries 3968..3989 (block 62) to keys >=3990?
"""
import sys, types, dataclasses
import torch

SRC = sys.argv[1] if len(sys.argv) > 1 else "src"
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg

from ssa2_db.config import DBConfig
from ssa2_db.attention import SSA2DBLayerModules, ssa2_sparse_attention

L, D, hq, hkv = 4096, 32, 4, 2
P = 3990


def topic_keys(B, H, L, D, seg=1000, noise=0.6):
    k = torch.randn(B, H, L, D) * noise
    nseg = L // seg + 1
    dirs = torch.randn(B, H, nseg, D)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True) * 3.0
    idx = (torch.arange(L) // seg).view(1, 1, L, 1).expand(B, H, L, D)
    return k + dirs.gather(2, idx)


def run(seed):
    torch.manual_seed(seed)
    cfg = DBConfig()
    m = SSA2DBLayerModules(cfg, hkv, D, hq).eval()
    q = torch.randn(1, hq, L, D); k = topic_keys(1, hkv, L, D, seg=97); v = torch.randn(1, hkv, L, D)
    with torch.no_grad():
        ref = ssa2_sparse_attention(q, k, v, m)
        k2 = k.clone(); k2[:, :, P:] = topic_keys(1, hkv, L - P, D, seg=53)
        v2 = v.clone(); v2[:, :, P:] = torch.randn_like(v2[:, :, P:])
        out = ssa2_sparse_attention(q, k2, v2, m)
    diff = (out[:, :P] - ref[:, :P]).abs().amax(dim=(0, 2, 3))
    leaked = (diff > 1e-5).nonzero().flatten()
    return leaked, (q, k, v, m)


print("=== Q1: leak frequency across seeds (default retrofit, p=3990, perturb kv) ===")
leaky = []
for s in range(12):
    leaked, _ = run(s)
    tag = f"first {int(leaked[0])}..last {int(leaked[-1])} n={len(leaked)}" if len(leaked) else "causal"
    print(f"seed {s:2d}: {'LEAK ' + tag if len(leaked) else 'causal'}")
    if len(leaked):
        leaky.append(s)

if leaky:
    seed = leaky[0]
    print(f"\n=== Q2: internals for leaking seed {seed} ===")
    _, (q, k, v, m) = run(seed)
    cfg = m.cfg if hasattr(m, "cfg") else DBConfig()
    Bq = cfg.query_block
    NBq = L // Bq
    blk = 3968 // Bq  # block containing 3968..4031
    print(f"query_block={Bq}, leaking block index={blk} (covers {blk*Bq}..{blk*Bq+Bq-1})")

    # capture router outputs
    cap = {}
    orig = m.ssa_router.forward
    def spy(*a, **kw):
        out = orig(*a, **kw)
        cap["valid"], cap["pos"] = out[1], out[2]
        return out
    m.ssa_router.forward = spy
    tcap = {}
    orig_b = m.bank_router.forward
    def spy_b(x_r, table, block_start, num_select, collect=False):
        tcap["table"] = table
        return orig_b(x_r, table, block_start, num_select, collect)
    m.bank_router.forward = spy_b
    torch.manual_seed(seed)
    q = torch.randn(1, hq, L, D); k = topic_keys(1, hkv, L, D, seg=97); v = torch.randn(1, hkv, L, D)
    with torch.no_grad():
        ssa2_sparse_attention(q, k, v, m)
    t = tcap["table"]
    valid = cap["valid"].reshape(1, hkv, NBq, -1)
    pos = cap["pos"].reshape(1, hkv, NBq, -1)
    print("\nlast 4 banks per KV head (bank_start, bank_end, bank_len):")
    for h in range(hkv):
        rows = [(int(t.bank_start[0, h, b]), int(t.bank_end[0, h, b]), int(t.bank_len[0, h, b]))
                for b in range(t.bank_start.shape[2]) if t.bank_len[0, h, b] > 0]
        print(f"  head {h}: {rows[-4:]}")

    W = cfg.local_window
    s = cfg.csa_stride
    for h in range(hkv):
        v_ = valid[0, h, blk]; p_ = pos[0, h, blk]
        sel = p_[v_ & (p_ <= blk * Bq + Bq - 1)]
        # window slots for this block
        wstart = (blk + 1) * Bq - W
        # compressed slots that INTERSECT [P, L): their raw span [bank_start + i*s, +s-1]
        contam = []
        for b in range(t.bank_start.shape[2]):
            bl, be, bn = int(t.bank_start[0, h, b]), int(t.bank_end[0, h, b]), int(t.bank_len[0, h, b])
            if bn <= 0:
                continue
            if be >= P:  # bank raw span reaches into the perturbed zone
                # which slots of it intersect [P, L)?
                for i in range(bn):
                    s0 = bl + i * s
                    if s0 + s - 1 >= P:
                        contam.append((b, i, s0, s0 + s - 1))
        print(f"\n  head {h}: block {blk} — selected compressed slots with raw span intersecting [{P}, {L}): "
              f"{len(contam)} (bank, slot, span0, span1) first 8: {contam[:8]}")
        # do any of those slots' tok_pos fall <= the leaking queries (3968..3989)?
        if contam:
            tp = {int(x[2]) for x in contam}
            vis = [int(x) for x in sel.tolist() if x in tp]
            print(f"    their tok_pos values visible in block {blk}'s selection: {vis[:10]}")
