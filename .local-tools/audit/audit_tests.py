"""Audit checks for ssa2_db (CPU, synthetic tensors). Read-only w.r.t. the repo."""
import sys, types, dataclasses, traceback, math
import torch

SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg  # skip __init__ (qwen_patch pins transformers 4.57.1)

from ssa2_db.config import DBConfig
from ssa2_db.attention import SSA2DBLayerModules, ssa2_sparse_attention

torch.manual_seed(0)
FAILS = []  # every failed check lands here; the suite exits 1 if any


def fail(msg):
    FAILS.append(msg)
    print("FAIL:", msg)


def make(cfg, hq, hkv, d):
    return SSA2DBLayerModules(cfg, hkv, d, hq).eval()


def topic_keys(B, H, L, D, seg=1000, noise=0.6):
    """Keys with a slowly drifting mean direction (keeps cos>0.5 inside a topic)."""
    k = torch.randn(B, H, L, D) * noise
    nseg = L // seg + 1
    dirs = torch.randn(B, H, nseg, D)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True) * 3.0
    idx = (torch.arange(L) // seg).view(1, 1, L, 1).expand(B, H, L, D)
    return k + dirs.gather(2, idx)


# ---------------------------------------------------------------- T1: CCQ path
print("=== T1: CCQ code path (ccq=True) ===")
try:
    cfg = DBConfig(ccq=True, routing_supervision=True)
    m = make(cfg, 4, 2, 32)
    q = torch.randn(1, 4, 1024, 32); k = topic_keys(1, 2, 1024, 32); v = torch.randn(1, 2, 1024, 32)
    with torch.no_grad():
        ssa2_sparse_attention(q, k, v, m)
    print("ccq forward: OK")
except Exception as e:
    fail(f"ccq forward raises {type(e).__name__}: {str(e)[:200]}")

# einsum semantic check for the CCQ correction line (matches attention.py:168)
S = torch.randn(1, 2, 8, 8); S = S + S.transpose(-1, -2)  # symmetric like a covariance
x = torch.randn(1, 2, 3, 5, 8)
got = torch.einsum("bhde,bhgtd->bhgte", S, x)          # (q^T Sigma) — what the code computes
want = torch.einsum("bhde,bhgte->bhgtd", S, x)          # Sigma @ q
print("CCQ einsum equals Sigma@q ?", torch.allclose(got, want, atol=1e-5),
      "| equals q * colsum(Sigma) ?", torch.allclose(got, x * S.sum(2)[:, :, None, None, :], atol=1e-5))
if not torch.allclose(got, want, atol=1e-5):
    fail("CCQ einsum is not Sigma@q")

# ------------------- T1d: compressor init = exact mean pooling (audit-3 finding)
print("\n=== T1d: avg and softmax2 compressors start at EXACT mean pooling ===")
try:
    from ssa2_db.compressor import CSACompressor, SoftmaxCompressor
    torch.manual_seed(11)
    xc = torch.randn(1, 2, 64, 8)
    true_mean = xc.reshape(1, 2, 16, 4, 8).mean(3)
    for cname, comp in (("avg (CSACompressor)", CSACompressor(2, 8, 4)),
                        ("avg gated (init gate=0.5)", CSACompressor(2, 8, 4, gated=True)),
                        ("softmax2 (SoftmaxCompressor)", SoftmaxCompressor(2, 8, 4))):
        with torch.no_grad():
            dm = float((comp(xc)[0] - true_mean).abs().max())
        print(f"{cname:30s}: max|d| vs true mean pool = {dm:.2e} (must be ~0)")
        if dm > 1e-5:
            fail(f"compressor init is not mean pooling: {cname} ({dm:.3e})")
except Exception as e:
    fail(f"compressor init check raises {type(e).__name__}: {str(e)[:200]}")

# ------------------------------------------------------ T1b: ln_m_bias semantics
print("\n=== T1b: ln_m_bias (+ln(csa_stride) on compressed slots) ===")
try:
    L, D = 512, 32
    cfg0 = DBConfig(local_window=32, query_block=32, csa_stride=4, bank_micro=4, bank_min_micros=2,
                    bank_cap_micros=4, top_banks=2, ssa_block_size=16, ssa_top_blocks=2)
    m0 = make(cfg0, 4, 2, D)
    q = torch.randn(1, 4, L, D); k = topic_keys(1, 2, L, D); v = torch.randn(1, 2, L, D)
    with torch.no_grad():
        base = ssa2_sparse_attention(q, k, v, m0)
        lnm4 = ssa2_sparse_attention(q, k, v, make(dataclasses.replace(cfg0, ln_m_bias=True), 4, 2, D))
        # control: same compression (csa_stride=1), bias value ln(1)=0 -> no-op
        m1 = make(dataclasses.replace(cfg0, csa_stride=1), 4, 2, D)
        lnm1_off = ssa2_sparse_attention(q, k, v, m1)
        lnm1_on = ssa2_sparse_attention(q, k, v, make(dataclasses.replace(cfg0, csa_stride=1, ln_m_bias=True), 4, 2, D))
    changed = float((lnm4 - base).abs().max())
    stride1 = float((lnm1_on - lnm1_off).abs().max())
    print(f"ln_m_bias csa_stride=4: max|d| vs off = {changed:.4f} (must be > 0)")
    print(f"ln_m_bias csa_stride=1 on-vs-off: max|d| = {stride1:.2e} (must be ~0: ln(1)=0)")
    print("ln_m_bias semantics:", "OK" if changed > 1e-4 and stride1 < 1e-5 else "FAIL")
    if not (changed > 1e-4 and stride1 < 1e-5):
        fail("ln_m_bias semantics")
except Exception as e:
    fail(f"ln_m_bias raises {type(e).__name__}: {str(e)[:200]}")

# ------------------------------------------------- T1c: raw_read_blocks semantics
print("\n=== T1c: raw_read_blocks (top-r router-selected blocks read raw) ===")
try:
    L, D = 512, 32
    cfgA = DBConfig(local_window=32, query_block=32, csa_stride=4, bank_micro=4, bank_min_micros=2,
                    bank_cap_micros=4, top_banks=2, ssa_block_size=16, ssa_top_blocks=2)
    q = torch.randn(1, 4, L, D); k = topic_keys(1, 2, L, D); v = torch.randn(1, 2, L, D)
    with torch.no_grad():
        outA = ssa2_sparse_attention(q, k, v, make(cfgA, 4, 2, D))
        outB = ssa2_sparse_attention(q, k, v, make(dataclasses.replace(cfgA, raw_read_blocks=1), 4, 2, D))
        outC = ssa2_sparse_attention(q, k, v, make(dataclasses.replace(cfgA, raw_read_blocks=2), 4, 2, D))
    d1 = float((outB - outA).abs().max())
    d2 = float((outC - outB).abs().max())
    print(f"rawsel=1 vs off: max|d| = {d1:.4f} (must be > 0)")
    print(f"rawsel=2 vs 1:   max|d| = {d2:.4f} (must be > 0)")
    ok = d1 > 1e-4 and d2 > 1e-4 and bool(torch.isfinite(outB).all())
    print("raw_read_blocks semantics:", "OK" if ok else "FAIL")
    if not ok:
        fail("raw_read_blocks semantics")
    del q, k, v, outA, outB, outC
except Exception as e:
    fail(f"raw_read_blocks raises {type(e).__name__}: {str(e)[:200]}")

# ---------------------------------------------------------- T2: causality test
print("\n=== T2: causality (perturb inputs at positions >= p, compare outputs < p) ===")


def causality(cfg, name, L, D=32, hq=4, hkv=2, ps=(), what=("q", "kv")):
    m = make(cfg, hq, hkv, D)
    if cfg.csa_mode == "softmax2":  # move off the avg-pool init so weights are content dependent
        for comp in (m.comp_k, m.comp_v):
            with torch.no_grad():
                comp.za.normal_(0, 0.3); comp.zb.normal_(0, 0.3); comp.wb.normal_(0, 0.1)
    q = torch.randn(1, hq, L, D); k = topic_keys(1, hkv, L, D, seg=97); v = torch.randn(1, hkv, L, D)
    with torch.no_grad():
        ref = ssa2_sparse_attention(q, k, v, m)  # [B, L, Hq, D]
    for p in ps:
        for w in what:
            q2, k2, v2 = q.clone(), k.clone(), v.clone()
            if w == "q":
                q2[:, :, p:] = torch.randn_like(q2[:, :, p:])
            else:
                k2[:, :, p:] = topic_keys(1, hkv, L - p, D, seg=53)
                v2[:, :, p:] = torch.randn_like(v2[:, :, p:])
            with torch.no_grad():
                out = ssa2_sparse_attention(q2, k2, v2, m)
            diff = (out[:, :p] - ref[:, :p]).abs().amax(dim=(0, 2, 3))  # per position
            leaked = (diff > 1e-5).nonzero().flatten()
            if len(leaked):
                fail(f"{name:22s} p={p:5d} perturb {w:2s}: LEAK at {len(leaked):4d} earlier positions "
                     f"(first {int(leaked[0])}, last {int(leaked[-1])}), max|d|={float(diff.max()):.3f}")
            else:
                print(f"{name:22s} p={p:5d} perturb {w:2s}: causal (no earlier position changed)")


scratch = DBConfig(local_window=32, query_block=32, csa_stride=4, bank_micro=4, bank_min_micros=2,
                   bank_cap_micros=4, top_banks=2, ssa_block_size=16, ssa_top_blocks=2)
causality(scratch, "scratch avg", 512, ps=(200, 337, 450))
causality(dataclasses.replace(scratch, csa_mode="softmax2"), "scratch softmax2", 512, ps=(200, 337, 450))
causality(dataclasses.replace(scratch, hola_w=32), "scratch avg+hola", 512, ps=(200, 337, 450))
causality(dataclasses.replace(scratch, ln_m_bias=True), "scratch avg+lnm", 512, ps=(200, 337, 450))
causality(dataclasses.replace(scratch, ln_m_bias=True, hola_w=32), "scratch lnm+hola", 512, ps=(200, 337, 450))
causality(dataclasses.replace(scratch, middle_window=64), "scratch avg+mid", 512, ps=(200, 337, 450))
causality(dataclasses.replace(scratch, middle_window=64, hola_w=32, ln_m_bias=True),
          "scratch mid+hola+lnm", 512, ps=(200, 337, 450))
causality(dataclasses.replace(scratch, raw_read_blocks=1), "scratch avg+rawsel", 512, ps=(200, 337, 450))
causality(dataclasses.replace(scratch, raw_read_blocks=2, ln_m_bias=True, middle_window=32),
          "scratch rawsel2+mid+lnm", 512, ps=(200, 337, 450))
causality(DBConfig(), "default(retrofit) avg", 4096, ps=(1500, 3000, 3990))
causality(dataclasses.replace(DBConfig(), ln_m_bias=True), "default(retrofit) lnm", 4096, ps=(1500, 3000, 3990))
causality(dataclasses.replace(DBConfig(), middle_window=512), "default(retrofit) mid", 4096, ps=(1500, 3000, 3990))
causality(dataclasses.replace(DBConfig(), ln_m_bias=True, raw_read_blocks=1),
          "default(retrofit) rawsel1", 4096, ps=(1500, 3000, 3990))
# audit-2: sink tokens + dedup
causality(dataclasses.replace(scratch, sink_tokens=4), "scratch sink4", 512, ps=(2, 40, 200, 450))
causality(dataclasses.replace(scratch, sink_tokens=4, dedup_raw=True), "scratch sink4+dedup", 512, ps=(2, 40, 200, 450))
causality(dataclasses.replace(scratch, sink_tokens=4, dedup_raw=True, middle_window=64, raw_read_blocks=2,
                              ln_m_bias=True, csa_mode="softmax2"),
          "scratch sink+dedup+all", 512, ps=(2, 40, 200, 337, 450))
causality(dataclasses.replace(scratch, sink_tokens=4, dedup_raw=True, hola_w=32), "scratch sink+dedup+hola", 512,
          ps=(40, 200, 450))
causality(dataclasses.replace(DBConfig(), sink_tokens=4, dedup_raw=True, middle_window=512, ln_m_bias=True),
          "retrofit sink+dedup+mid", 4096, ps=(3, 1500, 3000, 3990))
causality(dataclasses.replace(DBConfig(), sink_tokens=4, dedup_raw=True, raw_read_blocks=1),
          "retrofit sink+dedup+rawsel1", 4096, ps=(1500, 3990))

# ------------------------------------------------- T3: coverage / recency hole
print("\n=== T3: what part of the past can a query read? (default retrofit config) ===")


class _Routed(Exception):
    pass


def coverage(cfg, L, D=32, hq=4, hkv=2, seg=1000):
    m = make(cfg, hq, hkv, D)
    q = torch.randn(1, hq, L, D); k = topic_keys(1, hkv, L, D, seg=seg); v = torch.randn(1, hkv, L, D)
    cap = {}
    orig = m.ssa_router.forward

    def spy(*a, **kw):
        out = orig(*a, **kw)
        cap["valid"], cap["pos"] = out[1], out[2]
        # Routing is all this probe measures: abort before the support gather +
        # scores matmul (GB-scale at L=16K on CPU — see F9 ln_m bias tensors).
        raise _Routed

    m.ssa_router.forward = spy
    orig_b = m.bank_router.forward

    def spy_b(x_r, table, block_start, num_select, collect=False):
        cap["table"] = table
        return orig_b(x_r, table, block_start, num_select, collect)

    m.bank_router.forward = spy_b
    try:
        with torch.no_grad():
            ssa2_sparse_attention(q, k, v, m)
    except _Routed:
        pass
    t = cap["table"]
    nb = (t.bank_len > 0).sum(-1).float()
    print(f"L={L}: banks per KV head {nb.flatten().tolist()}, mean bank len (compressed) "
          f"{float(t.bank_len[t.bank_len > 0].mean()):.0f}")
    block, W, s = cfg.query_block, cfg.local_window, cfg.csa_stride
    nq = L // block
    valid = cap["valid"].reshape(1, hkv, nq, -1)
    pos = cap["pos"].reshape(1, hkv, nq, -1)
    holes, cov, hole_first = [], [], []
    for h in range(hkv):
        for b in range(nq):
            qpos = b * block + block - 1          # last query of the block (best case: sees most)
            covered = torch.zeros(L, dtype=torch.bool)
            wstart = max(0, (b + 1) * block - W)
            covered[wstart:qpos + 1] = True
            if cfg.middle_window:  # middle tier adds raw coverage right before the window
                mstart = max(0, wstart - cfg.middle_window)
                covered[mstart:wstart] = True
            pv = pos[0, h, b][valid[0, h, b] & (pos[0, h, b] <= qpos)]
            for off in range(s):
                covered[(pv - off).clamp(min=0)] = True
            if wstart == 0:
                continue
            # contiguous uncovered run immediately before the local window
            before = covered[:wstart].flip(0)
            run = int((~before).long().cumprod(0).sum())
            holes.append(run)
            cov.append(float(covered[:qpos + 1].float().mean()))
    holes = torch.tensor(holes, dtype=torch.float)
    print(f"   recency hole right before the window (raw tokens): mean {holes.mean():.0f}, "
          f"median {holes.median():.0f}, max {holes.max():.0f}, share of query blocks with hole>0: "
          f"{(holes > 0).float().mean():.2f}")
    print(f"   fraction of the past covered by the support: mean {sum(cov)/len(cov):.2f}")


coverage(DBConfig(), 4096)
coverage(DBConfig(), 16384)
coverage(dataclasses.replace(DBConfig(), middle_window=512), 4096)
coverage(dataclasses.replace(DBConfig(), middle_window=512), 16384)

# --------------------------------------- T4: bank-boundary causality (F0.5)
# Seed 8 is the historically leaking draw: the bank containing the p=3990
# closing chunk used keys beyond the boundary, flipping eligibility for query
# block 62 (positions 3968..3989 changed). Pinned seed makes the test stable
# against RNG-stream shifts elsewhere in the suite.
print("\n=== T4: bank-boundary causality at the closing chunk (seed 8, p=3990) ===")
torch.manual_seed(8)
causality(DBConfig(), "seed8(retrofit)", 4096, ps=(3990,))
# same check one token earlier: perturb strictly inside the closing chunk
torch.manual_seed(8)
causality(DBConfig(), "seed8(retrofit)", 4096, ps=(3985,))


# ----------------------------------------------- T5: sink_tokens semantics
print("\n=== T5: sink_tokens (raw first tokens at true positions) ===")
try:
    L, D = 512, 32
    q = torch.randn(1, 4, L, D); k = topic_keys(1, 2, L, D); v = torch.randn(1, 2, L, D)
    torch.manual_seed(5)
    m_off = make(scratch, 4, 2, D)
    m_on = make(dataclasses.replace(scratch, sink_tokens=4), 4, 2, D)
    m_on.load_state_dict(m_off.state_dict())
    with torch.no_grad():
        o_off = ssa2_sparse_attention(q, k, v, m_off)
        o_on = ssa2_sparse_attention(q, k, v, m_on)
    blk = scratch.query_block
    d_first = float((o_on[:, :blk] - o_off[:, :blk]).abs().max())   # window covers 0..3 -> sink masked
    d_rest = float((o_on[:, blk:] - o_off[:, blk:]).abs().max())
    print(f"sink4: block 0 max|d| = {d_first:.2e} (must be 0: window holds tokens 0..3), later blocks {d_rest:.4f} (> 0)")
    if not (d_first < 1e-6 and d_rest > 1e-4):
        fail("sink_tokens semantics")
except Exception as e:
    fail(f"sink_tokens raises {type(e).__name__}: {str(e)[:200]}")


# ---------------------------------- T6: dedup_raw — no token counted twice
print("\n=== T6: dedup_raw — multiplicity of raw positions in the support ===")


def multiplicity(cfg, L, D=32, hq=4, hkv=2, seed=6):
    torch.manual_seed(seed)
    m = make(dataclasses.replace(cfg, collect_stats=True), hq, hkv, D)
    q = torch.randn(1, hq, L, D); k = topic_keys(1, hkv, L, D, seg=97); v = torch.randn(1, hkv, L, D)
    with torch.no_grad():
        ssa2_sparse_attention(q, k, v, m)
    sup = m.last_support
    pos, val, comp, st = sup["positions"], sup["valid"], sup["is_comp"], sup["csa_stride"]
    offs = torch.arange(st).view(1, 1, 1, 1, -1)
    idx = pos.unsqueeze(-1) - offs                                  # raw tokens each entry covers
    use = val.unsqueeze(-1) & (comp.unsqueeze(-1) | (offs == 0)) & (idx >= 0)
    padded = -(-L // cfg.query_block) * cfg.query_block
    counts = torch.zeros(*pos.shape[:3], padded)
    counts.scatter_add_(-1, idx.clamp(0, padded - 1).flatten(-2), use.float().flatten(-2))
    return int(counts.max())


dedup_cases = [
    ("scratch sink+mid+lnm", dataclasses.replace(scratch, sink_tokens=4, middle_window=64, ln_m_bias=True), 512),
    ("scratch sink+mid+rawsel2", dataclasses.replace(scratch, sink_tokens=4, middle_window=64, raw_read_blocks=2,
                                                     csa_mode="softmax2"), 512),
    ("retrofit sink+mid", dataclasses.replace(DBConfig(), sink_tokens=4, middle_window=512), 4096),
    ("retrofit sink+rawsel1", dataclasses.replace(DBConfig(), sink_tokens=4, raw_read_blocks=1), 2048),
]
for name, cfg_d, L in dedup_cases:
    try:
        before = multiplicity(cfg_d, L)
        after = multiplicity(dataclasses.replace(cfg_d, dedup_raw=True), L)
        print(f"{name:26s}: max multiplicity without dedup {before}, with dedup {after} (must be 1)")
        if after != 1:
            fail(f"dedup_raw leaves duplicates: {name} -> {after}")
    except Exception as e:
        fail(f"dedup {name} raises {type(e).__name__}: {str(e)[:200]}")


# --------------------------- T7: attn_sink — stable softmax, finite gradients
print("\n=== T7: attn_sink — closed form and finite gradients at overflow ===")
try:
    L, D = 256, 32
    torch.manual_seed(7)
    m = make(dataclasses.replace(scratch, attn_sink=True), 4, 2, D)
    q = torch.randn(1, 4, L, D); k = topic_keys(1, 2, L, D); v = torch.randn(1, 2, L, D)
    m_ref = make(scratch, 4, 2, D); m_ref.load_state_dict(m.state_dict(), strict=False)
    with torch.no_grad():
        m.sink_logit.fill_(-60.0)                   # exp(sink) ~ 0 -> must equal the no-sink softmax
        same = float((ssa2_sparse_attention(q, k, v, m) - ssa2_sparse_attention(q, k, v, m_ref)).abs().max())
    print(f"sink=-60 vs no sink: max|d| = {same:.2e} (must be ~0)")
    m.sink_logit.data.fill_(200.0)                 # exp(200 - max) overflows in the old manual form
    qg, kg, vg = (t.clone().requires_grad_(True) for t in (q, k, v))
    out = ssa2_sparse_attention(qg, kg, vg, m)
    out.square().sum().backward()
    grads = [qg.grad, kg.grad, vg.grad, m.sink_logit.grad]
    finite = all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
    print(f"sink=+200 forward finite: {bool(torch.isfinite(out).all())}, all gradients finite: {finite}")
    if not (same < 1e-5 and finite and bool(torch.isfinite(out).all())):
        fail("attn_sink numerics")
except Exception as e:
    fail(f"attn_sink raises {type(e).__name__}: {str(e)[:200]}")


# ------------------------- T8: decode step == prefill for the raw support parts
print("\n=== T8: decode raw support (window+middle+sink, dedup, lnm) matches prefill ===")
try:
    from ssa2_db.decode import DecodeLayerState, ssa2_decode_step

    def window_only(mods):
        orig = mods.ssa_router.forward

        def fwd(*a, **kw):
            out = orig(*a, **kw)
            return (out[0], torch.zeros_like(out[1])) + tuple(out[2:])
        mods.ssa_router.forward = fwd

    cfg_dec = dataclasses.replace(scratch, sink_tokens=4, middle_window=64, ln_m_bias=True, dedup_raw=True)
    D, L0, Lc = 32, 480, scratch.query_block
    torch.manual_seed(8)
    m = make(cfg_dec, 4, 2, D)
    q = torch.randn(1, 4, L0 + Lc, D); k = topic_keys(1, 2, L0 + Lc, D); v = torch.randn(1, 2, L0 + Lc, D)
    with torch.no_grad():
        k_csa, _ = m.comp_k(k[:, :, :L0]); v_csa, _ = m.comp_v(v[:, :, :L0])
        table = m.bank_manager.ingest(k_csa, v_csa, -(-L0 // cfg_dec.csa_stride))
        m.decode_state = DecodeLayerState(table, cfg_dec, table.num_banks + 8)
        full_dec = ssa2_decode_step(q[:, :, L0:], k[:, :, L0:], v[:, :, L0:], k, v, m)  # full support runs
        window_only(m)
        m.decode_state = DecodeLayerState(table, cfg_dec, table.num_banks + 8)
        dec = ssa2_decode_step(q[:, :, L0:], k[:, :, L0:], v[:, :, L0:], k, v, m)       # [B,Hq,Lc,D]
        m.decode_state = None
        pre = ssa2_sparse_attention(q, k, v, m)[:, L0:].transpose(1, 2)                  # [B,Hq,Lc,D]
    d = float((dec.float() - pre.float()).abs().max())
    print(f"decode vs prefill (raw parts only): max|d| = {d:.2e} (must be ~0); full decode finite: "
          f"{bool(torch.isfinite(full_dec).all())}")
    if not (d < 1e-4 and bool(torch.isfinite(full_dec).all())):
        fail("decode raw support differs from prefill")
except Exception as e:
    fail(f"decode raises {type(e).__name__}: {str(e)[:200]}")


# ------------- T9: full window coverage => SSA2-DB must equal dense attention
print("\n=== T9: L <= local_window -> the support is the whole past -> must equal dense ===")


def dense_ref(q, k, v):
    g = q.shape[1] // k.shape[1]
    ke, ve = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    sc = q @ ke.transpose(-1, -2) / math.sqrt(q.shape[-1])
    L_ = q.shape[2]
    sc = sc.masked_fill(~torch.tril(torch.ones(L_, L_, dtype=torch.bool)), -torch.inf)
    return (sc.softmax(-1) @ ve).transpose(1, 2)


torch.manual_seed(9)
q9, k9, v9 = torch.randn(1, 4, 128, 16), torch.randn(1, 2, 128, 16), torch.randn(1, 2, 128, 16)
ref9 = dense_ref(q9, k9, v9)
for name, cfg9, must_match in [
    ("strict (default)", DBConfig(), True),
    ("strict softmax2+lnm", DBConfig(csa_mode="softmax2", ln_m_bias=True), True),
    ("strict sink4+mid+dedup", DBConfig(sink_tokens=4, middle_window=512, dedup_raw=True), True),
    ("strict rawsel1+dedup", DBConfig(raw_read_blocks=1, dedup_raw=True), True),
    ("legacy select (strict_select=False)", DBConfig(strict_select=False), False),
]:
    with torch.no_grad():
        d9 = float((ssa2_sparse_attention(q9, k9, v9, make(cfg9, 4, 2, 16)) - ref9).abs().max())
    print(f"{name:36s}: max|d| vs dense = {d9:.2e} ({'must be ~0' if must_match else 'documents the legacy bug: > 0'})")
    if must_match and d9 > 1e-5:
        fail(f"full-coverage equivalence broken: {name} ({d9:.3e})")


print("\n=== SUMMARY ===")
if FAILS:
    print(f"{len(FAILS)} check(s) FAILED:")
    for f_ in FAILS:
        print("  -", f_)
    sys.exit(1)
print("all checks passed")
