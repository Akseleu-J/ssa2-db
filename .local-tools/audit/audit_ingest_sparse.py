"""Independent check of the db52 quality path: dense prefix -> ingest -> snapshot -> SPARSE tail + decoding (E-060).

T7 (audit_tree_select.py) checked this path only with every block selected. Here the sparse arms are compared
with a reference that shares no code with real_store.py: its own Qwen2 forward (float64, weights read from the
state dict, own RoPE, own RMSNorm / MLP) over the whole sequence. Prefix tokens attend densely; every tail or
generated token t of every query head attends, one at a time, to
  near  = {j <= t : j > t - W or j < S}                                       exact keys / values
  far   = tokens of the top K blocks b with b*BLK + BLK - 1 <= t - W, b < NB  exact or reconstructed keys / values
  NB    = full blocks before the chunk that holds t; score = q.mean / sqrt(D) + sum q^2 var / (2 D), loops over blocks.
Tree arms: beam search over nodes whose statistics are computed from the tokens under the node.

I1  dense arm of the reference == HF (the reference itself is right)
I2  each db52 arm, run in the db52 order from shared snapshots == reference (last tail logits, greedy tokens)
I3  the arms really differ from dense and from each other (the comparison can see the selection)
I2  also covers the two-stage selection (PREREG_DB53): first stage on pre-RoPE (rec) or post-RoPE (rot) summaries,
    second stage by exact mass; then I5: cand = K gives the flat arm, cand and K >= NB give every full block
I4  broken references (position off by one on selected blocks, another head's selection, summaries of post-RoPE
    keys, K - 1 blocks) are all told apart from the store
Usage: python .local-tools/audit/audit_ingest_sparse.py src      (exit 1 on failure)
"""
import copy
import math
import sys
import types

import torch

SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg
from ssa2_db.latent_store import LatentBasis  # noqa: E402
from ssa2_db.real_store import RealStore, convert_qwen_to_real_store, dense_prefill_ingest, store_run  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"{name:86s} {'OK' if cond else 'FAIL'} {detail}", flush=True)
    if not cond:
        FAILS.append(name)


torch.manual_seed(3)
NL, NKV, G, HD = 3, 2, 3, 16
HQ, KVD = NKV * G, NKV * HD
cfg = Qwen2Config(vocab_size=256, hidden_size=HQ * HD, intermediate_size=128, num_hidden_layers=NL,
                  num_attention_heads=HQ, num_key_value_heads=NKV, max_position_embeddings=4096,
                  tie_word_embeddings=False)
teacher = Qwen2ForCausalLM(cfg).eval()
with torch.no_grad():                       # sharper attention than at init: selection then matters for the logits
    for lay in teacher.model.layers:
        lay.self_attn.q_proj.weight *= 12
        lay.self_attn.k_proj.weight *= 12
        lay.self_attn.v_proj.weight *= 6
        lay.self_attn.o_proj.weight *= 6
real = convert_qwen_to_real_store(copy.deepcopy(teacher)).eval()
W, S, BLK, K, F_, M_, CHUNK, TAIL, GEN = 32, 4, 16, 4, 4, 2, 32, 64, 6
L = 533                                     # prefix 469: not a multiple of the block or of the ingest chunk
P = L - TAIL
ids = torch.randint(0, 256, (1, L))

# ---------------------------------------------------------------- reference model
sd = {k: v.double() for k, v in teacher.state_dict().items()}
theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
inv = theta ** (-torch.arange(0, HD, 2, dtype=torch.float64) / HD)


def lin(name, x):
    b = sd.get(name + ".bias")
    return x @ sd[name + ".weight"].T + (0 if b is None else b)


def rms(name, x):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + cfg.rms_norm_eps) * sd[name + ".weight"]


def rope(x, pos):
    """x [..., D] at integer positions pos (broadcast over the leading shape)."""
    ang = pos.double().unsqueeze(-1) * inv
    a, b = x[..., : HD // 2], x[..., HD // 2:]
    return torch.cat([a * ang.cos() - b * ang.sin(), b * ang.cos() + a * ang.sin()], -1)


def node_score(q, keys, a, b):
    x = keys[a:b]
    mu = x.mean(0)
    var = ((x - mu) ** 2).mean(0)
    return float((q * mu).sum() / math.sqrt(HD) + (q * q * var).sum() / (2 * HD))


def top(cands, scores, m):
    return [c for _, c in sorted(zip(scores, cands), key=lambda z: -z[0])[:m]]


CAND = 9


def choose(q, skeys, t, NB, tree, k_sel):
    """Blocks selected for one query vector (pre-RoPE), summary keys skeys [T, D] pre-RoPE."""
    def ok(lvl, j):
        return j * F_ ** lvl * BLK + BLK - 1 <= t - W

    def sc(lvl, j):
        w = F_ ** lvl * BLK
        return node_score(q, skeys, j * w, (j + 1) * w)

    if not tree or NB <= F_ * M_:
        c = [b for b in range(NB) if ok(0, b)]
        return top(c, [sc(0, b) for b in c], k_sel)
    sizes = [NB]
    while sizes[-1] // F_ >= 1:
        sizes.append(sizes[-1] // F_)
    lvl = next(i for i in range(1, len(sizes)) if sizes[i] <= F_ * M_)
    c = [j for j in range(sizes[lvl]) if ok(lvl, j)]
    while True:
        keep = top(c, [sc(lvl, j) for j in c], k_sel if lvl == 0 else M_)
        if lvl == 0:
            return keep
        c = [j * F_ + i for j in keep for i in range(F_)] + list(range(sizes[lvl] * F_, sizes[lvl - 1]))
        lvl -= 1
        c = [j for j in c if ok(lvl, j)]


def ref_logits(tokens, chunk_start, arm, basis=None, broken=None, frozen=None):
    """Last-token logits of the reference. chunk_start[t]: committed tokens when t is processed (None: dense).
    frozen: hidden rows of earlier tokens are recomputed identically, so the whole sequence is simply rerun."""
    sparse, tree, latent = arm
    T = len(tokens)
    h = sd["model.embed_tokens.weight"][torch.tensor(tokens)]
    pos = torch.arange(T)
    # latent: the codes need every layer's keys / values of a token, all of which exist once its chunk is done;
    # processing layer by layer is enough because far keys are always from finished chunks: run chunk by chunk.
    ks, vs = [[] for _ in range(NL)], [[] for _ in range(NL)]
    recK = recV = None
    bounds = sorted({c for c in chunk_start if c is not None} | {T}) if sparse else [T]
    starts = [0] + [b for b in bounds if b < T]
    starts = sorted(set(starts))
    last = None
    for si, s0 in enumerate(starts):
        s1 = starts[si + 1] if si + 1 < len(starts) else T
        x = h[s0:s1]
        for l in range(NL):
            pre = f"model.layers.{l}."
            y = rms(pre + "input_layernorm", x)
            q = lin(pre + "self_attn.q_proj", y).view(-1, HQ, HD)
            ks[l].append(lin(pre + "self_attn.k_proj", y).view(-1, NKV, HD))
            vs[l].append(lin(pre + "self_attn.v_proj", y).view(-1, NKV, HD))
            kx, vx = torch.cat(ks[l]), torch.cat(vs[l])
            out = torch.zeros(s1 - s0, HQ, HD, dtype=torch.float64)
            dense = not sparse or chunk_start[s0] is None
            for hd_ in range(HQ):
                kv = hd_ // G
                qr = rope(q[:, hd_], pos[s0:s1])
                kr = rope(kx[:, kv], pos[:s1])
                if dense:
                    lg = qr @ kr.T / math.sqrt(HD)
                    lg = lg.masked_fill(pos[:s1].view(1, -1) > pos[s0:s1].view(-1, 1), -torch.inf)
                    out[:, hd_] = torch.softmax(lg, -1) @ vx[:, kv]
                    continue
                c0 = chunk_start[s0]
                NB = c0 // BLK
                fk = recK[l][:, kv] if latent and latent != "v" and c0 else kx[:c0, kv]
                fv = recV[l][:, kv] if latent and latent != "k" and c0 else vx[:c0, kv]
                skeys = rope(fk, pos[:c0]) if broken == "post_rope_summary" else fk
                for i in range(s1 - s0):
                    t = s0 + i
                    qsel = q[i, (hd_ + 1) % G + kv * G] if broken == "other_head" else q[i, hd_]
                    if str(tree).startswith("two"):
                        if tree == "two-rot":                       # post-RoPE keys and query in the first stage
                            cb = choose(qr[i], rope(fk, pos[:c0]), t, NB, False, CAND)
                        else:
                            cb = choose(qsel, skeys, t, NB, False, CAND)
                        mass = []
                        for b in cb:
                            jj = [j for j in range(b * BLK, b * BLK + BLK) if S <= j <= t - W]
                            mass.append(float(torch.logsumexp(rope(fk[jj], torch.tensor(jj)) @ qr[i] / math.sqrt(HD), 0)))
                        bl = top(cb, mass, K)
                    elif tree == "rot":                             # flat, post-RoPE summaries
                        bl = choose(qr[i], rope(fk, pos[:c0]), t, NB, False, K)
                    else:
                        bl = choose(qsel, skeys, t, NB, tree, K - 1 if broken == "k_minus_1" else K)
                    near = [j for j in range(t + 1) if j > t - W or j < S]
                    far = [j for b in bl for j in range(b * BLK, b * BLK + BLK) if S <= j <= t - W]
                    shift = 1 if broken == "pos_off_by_one" else 0
                    kk, vv = kr[near], vx[near, kv]
                    if far:
                        kk = torch.cat([kk, rope(fk[far], torch.tensor(far) + shift)])
                        vv = torch.cat([vv, fv[far]])
                    out[i, hd_] = torch.softmax(kk @ qr[i] / math.sqrt(HD), 0) @ vv
            x = x + lin(pre + "self_attn.o_proj", out.reshape(s1 - s0, -1))
            z = rms(pre + "post_attention_layernorm", x)
            x = x + lin(pre + "mlp.down_proj",
                        torch.nn.functional.silu(lin(pre + "mlp.gate_proj", z)) * lin(pre + "mlp.up_proj", z))
        if latent:                                    # codes of this chunk, reconstruction for later chunks
            rk = torch.cat([torch.cat(ks[l])[:s1].reshape(s1, KVD) for l in range(NL)], 1)
            rv = torch.cat([torch.cat(vs[l])[:s1].reshape(s1, KVD) for l in range(NL)], 1)
            a = basis.reconstruct("k", rk).double()
            b = basis.reconstruct("v", rv).double()
            recK = [a[:, l * KVD:(l + 1) * KVD].view(-1, NKV, HD) for l in range(NL)]
            recV = [b[:, l * KVD:(l + 1) * KVD].view(-1, NKV, HD) for l in range(NL)]
        last = lin("lm_head", rms("model.norm", x[-1:]))[0]
    return last


def ref_run(arm, basis=None, gen=GEN, broken=None, seq=None):
    """seq: the full path - every token of seq passes the sparse store in chunks (no dense prefix)."""
    toks = ids[0].tolist() if seq is None else list(seq)
    cs = [None] * P + [P + (i // CHUNK) * CHUNK for i in range(TAIL)] if seq is None else [(i // CHUNK) * CHUNK for i in range(len(toks))]
    first = last = ref_logits(toks, cs, arm, basis, broken)
    out = []
    for _ in range(gen):
        out.append(int(last.argmax()))
        cs.append(len(toks))
        toks.append(out[-1])
        if len(out) < gen:
            last = ref_logits(toks, cs, arm, basis, broken)
    return out, first


# ---------------------------------------------------------------- store, exactly as the db52 RUN cell
cap_, hs = {}, []
for l, lay in enumerate(teacher.model.layers):
    for nm in "kv":
        hs.append(getattr(lay.self_attn, nm + "_proj").register_forward_hook(
            lambda m, a, o, nm=nm, l=l: cap_.__setitem__((nm, l), o[0].double())))
with torch.no_grad():
    teacher(input_ids=torch.randint(0, 256, (1, 600)))
for x_ in hs:
    x_.remove()
cal = {t: torch.cat([cap_[(t, l)] for l in range(NL)], 1) for t in "kv"}
basis = LatentBasis.fit({t: cal[t].sum(0) for t in "kv"}, {t: cal[t].T @ cal[t] for t in "kv"}, 600, NL, KVD, n=3, width=8)


def store(mode, keep=()):
    return RealStore(NL, NKV, HD, HQ, mode, basis if mode == "latent" else None, ("rec", "lat", "rot") if mode == "latent" else ("raw", "rot"),
                     W, S, BLK, K, capacity=L + GEN + 64, dtype=torch.float32, rotary=real.model.rotary_emb,
                     tree=True, fanout=F_, beam=M_, cand=CAND, keep_exact=keep)


ARMS = {"ssa2-flat": ("latent", "ssa", "rec"), "ssa2-tree": ("latent", "tree", "rec"),
        "raw-flat": ("exact", "ssa", "raw"), "raw-tree": ("exact", "tree", "raw"),
        "lat-flat": ("latent", "ssa", "lat"), "exact-all": ("exact", "all", "raw"),
        "two-rec": ("latent", "two", "rec"), "two-rot": ("latent", "two", "rot"), "two-raw": ("exact", "two", "raw"),
        "two-rawrot": ("exact", "two", "rot")}
lat_st, ex_st = store("latent"), store("exact")
# a previous prompt leaves its payload behind, as in the kernel loop
dense_prefill_ingest(teacher, torch.randint(0, 256, (1, P + 20)), [lat_st, ex_st], 100)
lat_st.reset()
ex_st.reset()
dense_prefill_ingest(teacher, ids[:, :P], [lat_st, ex_st], 100)
snaps = {"latent": lat_st.snapshot(), "exact": ex_st.snapshot()}
got = {}
for arm, (mode, sel, summ) in ARMS.items():
    st = lat_st if mode == "latent" else ex_st
    st.restore(snaps[mode])
    st.select, st.summary, st.track_recall = sel, summ, sel == "tree"
    real.rstore = st
    got[arm] = store_run(real, ids[:, P:], CHUNK, GEN)
for arm, keep in (("two-rot-konly", ("v",)), ("two-rot-vonly", ("k",)), ("two-rot-none", ("k", "v"))):   # keep_exact (db55)
    st = store("latent", keep)
    dense_prefill_ingest(teacher, ids[:, :P], [st], 100)
    st.select, st.summary = "two", "rot"
    real.rstore = st
    got[arm] = store_run(real, ids[:, P:], CHUNK, GEN)

with torch.no_grad():
    hf = teacher(input_ids=ids).logits[0, -1].double()
    hft = teacher.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=GEN, min_new_tokens=GEN, do_sample=False, pad_token_id=0)[0, L:].tolist()
dt, dl = ref_run((False, False, False))
rng = float(hf.max() - hf.min())
check("I1 reference (dense) == HF", float((dl - hf).abs().max()) < 1e-3 and dt == hft, f"max|d| {float((dl - hf).abs().max()):.1e}, logit range {rng:.1f}, tokens {dt} / {hft}, prompt has id 0: {bool((ids == 0).any())}")

REF = {"ssa2-flat": (True, False, True), "ssa2-tree": (True, True, True), "raw-flat": (True, False, False),
       "raw-tree": (True, True, False), "exact-all": (False, False, False),
       "two-rec": (True, "two-rec", True), "two-rot": (True, "two-rot", True), "two-raw": (True, "two-rec", False),
       "two-rawrot": (True, "two-rot", False), "two-rot-konly": (True, "two-rot", "k"), "two-rot-vonly": (True, "two-rot", "v"),
       "two-rot-none": (True, "two-rot", False)}
if "--keep" in sys.argv:
    REF = {a: s_ for a, s_ in REF.items() if a in ("two-rot-konly", "two-rot-vonly", "two-rot-none", "raw-flat")}
if "--two" in sys.argv:                     # only the new arms (the rest passed in E-061)
    REF = {a: s_ for a, s_ in REF.items() if a.startswith("two") or a == "raw-flat"}
refs = {}
for arm, spec in REF.items():
    rt, rl = refs[arm] = ref_run(spec, basis)
    d = float((rl - got[arm][1].double()).abs().max())
    check(f"I2 {arm}: store == independent reference", d < 2e-3 and rt == got[arm][0], f"max|d| {d:.1e}, tokens {got[arm][0]} / {rt}")
dd = {a: float((got[a][1].double() - hf).abs().max()) for a in ("ssa2-flat", "ssa2-tree", "raw-flat", "raw-tree")}
check("I3 sparse arms differ from dense", min(dd.values()) > 0.05, str({a: round(x, 2) for a, x in dd.items()}))
d = {a: float((got[a + "-flat"][1] - got[a + "-tree"][1]).abs().max()) for a in ("ssa2", "raw")}
check("I3 flat and tree arms differ", min(d.values()) > 0.02, str({a: round(x, 2) for a, x in d.items()}))
d = {a: float((got[a][1] - got["ssa2-flat" if a in ("two-rec", "two-rot") else "raw-flat"][1]).abs().max())
     for a in ("two-rec", "two-rot", "two-raw", "two-rawrot")}
d["rec vs rot"] = float((got["two-rec"][1] - got["two-rot"][1]).abs().max())
check("I3 two-stage arms differ from flat and from each other", min(d.values()) > 0.02, str({a: round(x, 2) for a, x in d.items()}))


def arm_logits(st, snap, sel, summ, K_, cand):
    old = st.K, st.cand
    st.restore(snap)
    st.select, st.summary, st.K, st.cand = sel, summ, K_, cand
    real.rstore = st
    lg = store_run(real, ids[:, P:], CHUNK, 0)[1]
    st.K, st.cand = old
    return lg


for mode, st, summ in (("latent", lat_st, "rec"), ("latent", lat_st, "rot"), ("exact", ex_st, "rot")):
    a, b = arm_logits(st, snaps[mode], "two", summ, K, K), arm_logits(st, snaps[mode], "ssa", summ, K, K)
    check(f"I5 {mode} {summ}: cand = K equals the flat selection", float((a - b).abs().max()) < 1e-5)
    a, b = arm_logits(st, snaps[mode], "two", summ, 999, 999), arm_logits(st, snaps[mode], "ssa", "rot", 999, 999)
    check(f"I5 {mode} {summ}: cand, K >= NB equals reading every full block", float((a - b).abs().max()) < 1e-5)
# I6 the full path: the whole prompt through the store in chunks, flat selection on post-RoPE summaries (db56)
sq = ids[0, :293].tolist()
for name, st, spec in (("ssa2-rot full path", lat_st, (True, "rot", True)), ("raw-rot full path", ex_st, (True, "rot", False))):
    st.reset()
    st.select, st.summary, st.K = "ssa", "rot", K
    real.rstore = st
    g_, l_ = store_run(real, torch.tensor([sq]), CHUNK, 3)
    r_, rl_ = ref_run(spec, basis, gen=3, seq=sq)
    d = float((rl_ - l_.double()).abs().max())
    check(f"I6 {name}: store == independent reference", d < 2e-3 and r_ == g_, f"max|d| {d:.1e}, tokens {g_} / {r_}")
for br in ("pos_off_by_one", "other_head", "post_rope_summary", "k_minus_1"):
    _, bl = ref_run(REF["raw-flat"], None, gen=0, broken=br)
    d = float((bl - got["raw-flat"][1].double()).abs().max())
    check(f"I4 broken reference '{br}' is told apart", d > 2e-2, f"max|d| {d:.2f}")
print("FAILED: " + "; ".join(FAILS) if FAILS else "ALL OK")
sys.exit(bool(FAILS))
