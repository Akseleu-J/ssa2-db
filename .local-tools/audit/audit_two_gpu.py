"""Checks for RealStore on a model spread over two GPUs (roadmap E6b, research/PLAN_SCALE.md §3, variant 1).

The layers sit on two cards (accelerate device_map, as from_pretrained(device_map=...) does for Qwen2.5-7B on 2 x T4);
the store stays on one device. Each patched attention sends q / k / v of its chunk to the store's device and takes the
output back (real_store.convert_qwen_to_real_store); dense_prefill_ingest gathers the k_proj / v_proj rows of all layers
on the store's device. Tiny random Qwen2, float32.

G1  (CPU) patched model, exact store, select all == HF dense (last prefill logits, greedy tokens): the transfers
    change nothing on one device
G2  (CPU) dense_prefill_ingest + a decoding step == store_run on the same ids (logits of the next step; select all,
    so that the prefill through the store is the dense one)
G3  (2 GPUs) layers 0-1 on cuda:0, 2-3 on cuda:1; store on cuda:0, then on cuda:1; exact-all, ssa (rot, sum8) and
    a code store: logits == the same model on one card (max abs diff < 1e-4), same greedy tokens
G4  (2 GPUs) dense_prefill_ingest on the split model: store payload == payload from the one-card model
G5  (2 GPUs) after a run the store's tensors are all on the store's device (nothing left on the other card)
G6  (2 GPUs) the kernels' way to get the patched model: real = convert(deepcopy(teacher, memo of its parameters)) on a dispatched
    teacher shares every weight (same storage), leaves the teacher's attention unpatched, and gives the logits of G3
G3-G7 print SKIP without two CUDA devices; the db62 kernel runs this file first on 2 x T4 and stops on a FAIL.
Usage: python .local-tools/audit/audit_two_gpu.py src      (exit 1 on failure)
"""
import copy
import sys
import types

import torch

SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg
from ssa2_db.real_store import (RealStore, convert_qwen_to_real_store, dense_prefill_ingest,  # noqa: E402
                                store_forward, store_run)

FAILS = []


def check(name, cond, detail=""):
    print(f"{name:74s} {'OK' if cond else 'FAIL'} {detail}")
    if not cond:
        FAILS.append(name)


torch.manual_seed(0)
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

cm = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)
teacher = Qwen2ForCausalLM(cm).eval()
HD, NKV, HQ, NL = 16, 2, 4, 4
W, S, BLK, K = 32, 4, 16, 4
P, GEN = 200, 6
ids = torch.randint(0, 512, (1, P))


def new_store(model, mode, summaries=("rot",), select="ssa", dev="cpu", sum8=False, code=None, cap=1024):
    st = RealStore(NL, NKV, HD, HQ, mode, None, summaries=summaries, window=W, sink=S, block=BLK, n_select=K,
                   capacity=cap, device=dev, dtype=torch.float32, rotary=model.model.rotary_emb, sum8=sum8, code=code)
    st.select = select
    return st


def run(model, st, ids_, gen_=GEN):
    model.rstore = st
    st.reset()
    toks, first = store_run(model, ids_.to(next(model.parameters()).device), W, gen_)
    return toks, first.cpu()


# ---------------------------------------------------------------- G1, G2: one device
real = convert_qwen_to_real_store(copy.deepcopy(teacher)).eval()
with torch.no_grad():
    dense = teacher(input_ids=ids).logits[0, -1]
    g_ids, dt = ids, []
    for _ in range(GEN):
        nxt = int(teacher(input_ids=g_ids).logits[0, -1].argmax())
        dt.append(nxt)
        g_ids = torch.cat([g_ids, torch.tensor([[nxt]])], 1)
toks, first = run(real, new_store(real, "exact", ("rot",), "all"), ids)
check("G1 exact store, select all == HF dense (prefill logits)", (first - dense).abs().max() < 1e-4,
      f"max {float((first - dense).abs().max()):.2e}")
check("G1 greedy tokens == HF dense", toks == dt, f"{toks} vs {dt}")

st_a = new_store(real, "exact", ("rot",), "all")
run(real, st_a, ids, 0)
real.rstore = st_a
la = store_forward(real, torch.tensor([[7]]))
st_b = new_store(real, "exact", ("rot",), "all")
dense_prefill_ingest(teacher, ids, [st_b], chunk=64)
real.rstore = st_b
lb = store_forward(real, torch.tensor([[7]]))
check("G2 dense_prefill_ingest + step == store_run + step", (la - lb).abs().max() < 1e-4,
      f"max {float((la - lb).abs().max()):.2e}")

# ---------------------------------------------------------------- G3-G5: two GPUs
import os  # noqa: E402

FAKE = os.environ.get("AUDIT_FAKE_TWO") == "1"        # dry run of G3-G5 with both "cards" = cpu (checks the audit's code)
C0, C1 = ("cpu", "cpu") if FAKE else ("cuda:0", "cuda:1")
if torch.cuda.device_count() < 2 and not FAKE:
    for g in ("G3", "G4", "G5", "G6", "G7"):
        print(f"{g + ' two-GPU checks':74s} SKIP (needs 2 CUDA devices, found {torch.cuda.device_count()})")
else:
    from accelerate import dispatch_model

    from ssa2_db.code_store import LinearCode, PackedCode  # noqa: E402

    d0, d1 = ("cpu", "cpu") if FAKE else (0, 1)
    dmap = {"model.embed_tokens": d0, "model.rotary_emb": d0, "model.layers.0": d0, "model.layers.1": d0,
            "model.layers.2": d1, "model.layers.3": d1, "model.norm": d1, "lm_head": d1}
    one = convert_qwen_to_real_store(copy.deepcopy(teacher).to(C0)).eval()
    two = convert_qwen_to_real_store(dispatch_model(copy.deepcopy(teacher), device_map=dmap)).eval()
    one_d = copy.deepcopy(teacher).to(C0).eval()
    two_d = dispatch_model(copy.deepcopy(teacher), device_map=dmap).eval()
    lay_dev = {str(next(layer.parameters()).device) for layer in two.model.layers}
    check("G3 layers really on two cards", FAKE or lay_dev == {"cuda:0", "cuda:1"}, str(sorted(lay_dev)))

    from ssa2_db.transform_code import step_table  # noqa: E402

    cap_rows = {}
    hs = [layer.self_attn.k_proj.register_forward_hook(lambda m_, i_, o_, l=l: cap_rows.__setitem__(("k", l), o_[0]))
          for l, layer in enumerate(teacher.model.layers)]
    hs += [layer.self_attn.v_proj.register_forward_hook(lambda m_, i_, o_, l=l: cap_rows.__setitem__(("v", l), o_[0]))
           for l, layer in enumerate(teacher.model.layers)]
    with torch.no_grad():
        teacher(input_ids=ids)
    for h in hs:
        h.remove()
    steps, _ = step_table(torch.randn(100_000))
    DK = NL * NKV * HD
    sides = {}
    for t in "kv":
        x = torch.cat([cap_rows[(t, l)] for l in range(NL)], 1).double()
        sides[t] = (x.mean(0), None, None, x.std(0).clamp_min(1e-6), torch.full((DK,), 8, dtype=torch.long))
    LC = LinearCode("raw", NL, NKV * HD, sides, steps)

    def code_for(dev):
        return PackedCode(LC, 1024, device=dev, dtype=torch.float32)

    def place(x):
        return x.to(C0)

    for sdev in (C0, C1):
        arms = [("exact-all", dict(mode="exact", summaries=("rot",), select="all")),
                ("ssa rot sum8", dict(mode="exact", summaries=("rot",), select="ssa", sum8=True))]
        c1, c2 = code_for(C0), code_for(sdev)
        arms.append(("code store", dict(mode="code", summaries=("rot",), select="ssa", sum8=True)))
        for name, kw in arms:
            kw1 = dict(kw, code=c1) if kw["mode"] == "code" else kw
            kw2 = dict(kw, code=c2) if kw["mode"] == "code" else kw
            t1, f1 = run(one, new_store(one, dev=C0, **kw1), ids)
            st2 = new_store(two, dev=sdev, **kw2)
            t2, f2 = run(two, st2, ids)
            d = float((f1 - f2).abs().max())
            check(f"G3 {name}, store on {sdev}: logits == one card", d < 1e-4, f"max {d:.2e}")
            check(f"G3 {name}, store on {sdev}: tokens == one card", t1 == t2, f"{t2} vs {t1}")
            devs = {str(v.device) for v in vars(st2).values() if torch.is_tensor(v)}
            devs |= {str(x.device) for x in st2.nk + st2.nv}
            check(f"G5 {name}, store on {sdev}: store tensors on its device only", devs == {sdev}, str(sorted(devs)))
        s1 = new_store(one, "exact", ("rot",), "ssa", dev=C0)
        s2 = new_store(two, "exact", ("rot",), "ssa", dev=sdev)
        dense_prefill_ingest(one_d, place(ids), [s1], chunk=64)       # unpatched models (HF attention, own cache)
        dense_prefill_ingest(two_d, place(ids), [s2], chunk=64)
        dk = float((s1.xk[:P].cpu() - s2.xk[:P].cpu()).abs().max())
        dr = float((s1.rmean[:, :, :P // BLK].cpu() - s2.rmean[:, :, :P // BLK].cpu()).abs().max())
        check(f"G4 dense_prefill_ingest, store on {sdev}: payload == one card", dk < 1e-4 and dr < 1e-4,
              f"keys {dk:.2e}, summaries {dr:.2e}")

if torch.cuda.device_count() >= 2 or FAKE:
    tch = dispatch_model(copy.deepcopy(teacher), device_map=dmap).eval()
    rl = convert_qwen_to_real_store(copy.deepcopy(tch, {id(p_): p_ for p_ in tch.parameters()})).eval()
    shared = all(a.data_ptr() == b.data_ptr() for a, b in zip(tch.parameters(), rl.parameters()))
    with torch.no_grad():
        d_t = float((tch(input_ids=place(ids)).logits[0, -1].float().cpu() - dense.float()).abs().max())
    tg, fg = run(rl, new_store(rl, "exact", ("rot",), "all", dev=C0), ids)
    d_r = float((fg - dense).abs().max())
    check("G6 deepcopy of the dispatched teacher: weights shared, teacher unpatched, store logits == dense", shared and d_t < 1e-4
          and d_r < 1e-4 and tg == dt, f"teacher {d_t:.1e}, store {d_r:.1e}")
if torch.cuda.device_count() >= 2 or FAKE:
    # G7: rotary_emb on the SECOND card (and lm_head on the first, db62 v6), as accelerate placed it for Qwen2.5-7B in db62 v3 (the G3-G6 map keeps it on
    # the first card, which hid the bug): the latent-fit loss (Consts / collect / val_loss) and the store == one card.
    from ssa2_db.latent_store import LatentBasis  # noqa: E402
    from ssa2_db.latent_train import Consts, LinearMaps, collect, val_loss  # noqa: E402

    dmap7 = dict(dmap, **{"model.rotary_emb": d1, "lm_head": d0})    # db62 v6: lm_head on the first card too (ERR-019)
    t7 = dispatch_model(copy.deepcopy(teacher), device_map=dmap7).eval()
    o7 = copy.deepcopy(teacher).to(C0).eval()
    check("G7 rotary_emb really on the second card", FAKE or str(t7.model.rotary_emb.inv_freq.device) == C1,
          str(t7.model.rotary_emb.inv_freq.device))
    KVD7, w7 = NKV * HD, NKV * HD // 2
    g7 = torch.Generator().manual_seed(7)
    E7 = {t: [torch.randn(NL * KVD7, NL * w7, generator=g7)] for t in "kv"}
    D7 = {t: [torch.linalg.pinv(E7[t][0])] for t in "kv"}
    M7 = {t: torch.randn(NL * KVD7, generator=g7) * 0.1 for t in "kv"}
    blocks7 = ids[:, :128].repeat(2, 1)
    loss7 = []
    for m7 in (o7, t7):
        c7 = Consts(m7, 128, W, S)
        v7 = collect(m7, blocks7, 16, 64, 1)[0]
        b7 = LatentBasis.from_maps(NL, KVD7, NL, w7, M7, E7, D7, c7.dev)
        with torch.no_grad():
            loss7.append(val_loss(LinearMaps(b7).to(c7.dev), c7, v7))
    dl7 = abs(loss7[0] - loss7[1])
    check("G7 latent-fit val_loss, rotary on card 2 == one card", dl7 < 1e-4 * max(1.0, abs(loss7[0])),
          f"{loss7[1]:.6f} vs {loss7[0]:.6f}")
    r7 = convert_qwen_to_real_store(copy.deepcopy(t7, {id(p_): p_ for p_ in t7.parameters()})).eval()
    for sdev in (C0, C1):
        tg7, fg7 = run(r7, new_store(r7, "exact", ("rot",), "ssa", dev=sdev), ids)
        to7, fo7 = run(one, new_store(one, "exact", ("rot",), "ssa", dev=C0), ids)
        d7 = float((fg7.cpu() - fo7.cpu()).abs().max())
        check(f"G7 store on {sdev}, rotary on card 2: logits/tokens == one card", d7 < 1e-4 and tg7 == to7, f"max {d7:.2e}")
print("FAILS:", FAILS if FAILS else "none")
sys.exit(1 if FAILS else 0)
