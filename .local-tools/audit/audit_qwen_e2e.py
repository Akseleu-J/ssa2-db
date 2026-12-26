"""End-to-end regression through the Qwen wrapper (qwen_patch), CPU, tiny random Qwen2.

Why this exists: audit_tests.py T9 compares ssa2_sparse_attention() with dense
attention directly, so it never exercised qwen_patch's reshape into o_proj. The
double-transpose bug (commit 6723a0a: out.transpose(1, 2) applied to an already
[B, L, Hq, D] tensor) lived exactly there and scrambled positions in every
retrofit number until db27's window-path drill found it.

Checks (each must hold exactly, up to float noise):
  A. local window covers the whole input and compressed slots are masked
     -> student logits == frozen teacher logits
  B. default config, L <= local_window (no eligible banks)
     -> student logits == teacher logits
  C. chunked decode path: logits of prefill(first part) + extend(chunks) match
     the logits of a single prefill over the same tokens where the support is
     the full past (window covers everything) — decode must use the same layout

Usage: python .local-tools/audit/audit_qwen_e2e.py src      (exit 1 on failure)
"""
import copy
import dataclasses
import sys
import types

import torch

SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg
import ssa2_db.qwen_patch as qp  # noqa: E402
from ssa2_db.config import DBConfig  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

qp.transformers_version = "4.57.1"   # local only: the retrofit pins 4.57.1, this box has another version

FAILS = []
V = 512


def tiny_teacher(seed=0):
    torch.manual_seed(seed)
    cfg_m = Qwen2Config(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)
    return Qwen2ForCausalLM(cfg_m).eval()


def window_only(student):
    for layer in student.model.layers:
        mods = layer.self_attn.ssa2
        orig = mods.ssa_router.forward

        def fwd(*a, _orig=orig, **kw):
            out = _orig(*a, **kw)
            return (out[0], torch.zeros_like(out[1])) + tuple(out[2:])
        mods.ssa_router.forward = fwd


def compare(name, s, t, tol=1e-4):
    d = float((s.float() - t.float()).abs().max())
    agr = float((s.argmax(-1) == t.argmax(-1)).float().mean())
    ok = d < tol and agr == 1.0
    print(f"{name:58s}: max|d logits| {d:.2e} | argmax agreement {agr:.4f} -> {'OK' if ok else 'FAIL'}")
    if not ok:
        FAILS.append(name)


teacher = tiny_teacher()
with torch.no_grad():
    x192 = torch.randint(0, V, (1, 192))
    t192 = teacher(input_ids=x192).logits
    x128 = x192[:, :128]
    t128 = teacher(input_ids=x128).logits

# A. window == whole input, compressed support masked
cfgA = DBConfig(local_window=192, query_block=64, csa_stride=4, bank_micro=8, bank_min_micros=2,
                bank_cap_micros=4, top_banks=2, ssa_block_size=16, ssa_top_blocks=2)
stA = qp.convert_qwen_to_ssa2db(copy.deepcopy(teacher), cfgA).eval()
window_only(stA)
with torch.no_grad():
    compare("A. window covers input, banks masked == teacher", stA(input_ids=x192).logits, t192)

# B. default config, nothing eligible yet (L <= window)
stB = qp.convert_qwen_to_ssa2db(copy.deepcopy(teacher), DBConfig()).eval()
with torch.no_grad():
    compare("B. default config, L=128 <= window == teacher", stB(input_ids=x128).logits, t128)

# B2. same with the corrected-path flags
cfgB2 = DBConfig(csa_mode="softmax2", sink_tokens=4, dedup_raw=True, ln_m_bias=True, middle_window=64)
stB2 = qp.convert_qwen_to_ssa2db(copy.deepcopy(teacher), cfgB2).eval()
with torch.no_grad():
    compare("B2. softmax2+sink4+dedup+lnm+mid, L=128 == teacher", stB2(input_ids=x128).logits, t128)

# C. decode: prefill 128 tokens, extend with one 64-token chunk, banks masked, window covers all
try:
    from ssa2_db.decode import DecodeEngine
    cfgC = dataclasses.replace(cfgA, local_window=192, routing_supervision=True)
    stC = qp.convert_qwen_to_ssa2db(copy.deepcopy(teacher), cfgC).eval()
    window_only(stC)
    eng = DecodeEngine(stC)
    with torch.no_grad():
        eng.prefill(x192[:, :128])
        dec = eng.extend(x192[:, 128:192])
    compare("C. decode extend (window covers all) == teacher tail", dec, t192[:, 128:192])
except Exception as e:  # report, do not hide
    FAILS.append(f"C. decode raised {type(e).__name__}: {str(e)[:160]}")
    print("C. decode path RAISED:", type(e).__name__, str(e)[:200])

if FAILS:
    print("\nFAILED:", FAILS)
    sys.exit(1)
print("\nall end-to-end checks passed")
