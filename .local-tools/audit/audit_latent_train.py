"""Checks for src/ssa2_db/latent_train.py (SSA2 stage E2, db50). CPU, tiny random Qwen2 in float32.

T1  general maps: from_maps(U/s, U^T s) == PCA basis; LinearMaps(PCA).to_basis() == PCA
T2  metric PCA with M_l = I / s_l^2 gives the PCA projector
T3  metric PCA at full width reconstructs exactly
T4  rope_matrices: R_d x == rope(x, d); logit rope(q,p1).rope(k,p2) == q^T R_d^T k for d = p1 - p2 (relative)
T5  layer_outputs (teacher) == the model's own o_proj output at the sampled positions (hook)
T6  seq_loss: 0 at full rank, > 0 at low rank; a shifted latent changes the loss (far rows come from the latent)
T7  gradients of the layer-by-layer accumulation == autograd of the plain summed loss
T8  train_maps: held-out loss of the result <= start; full-rank metric latent through run_chunked == dense
Usage: python .local-tools/audit/audit_latent_train.py src      (exit 1 on failure)
"""
import sys
import types

import torch

SRC = sys.argv[1]
pkg = types.ModuleType("ssa2_db")
pkg.__path__ = [SRC + "/ssa2_db"]
sys.modules["ssa2_db"] = pkg
from ssa2_db.latent_store import Arm, LatentBasis, _rope, convert_qwen_to_ssa2, run_chunked  # noqa: E402
from ssa2_db.latent_train import (Consts, LinearMaps, collect, fit_metric, key_metric, layer_outputs,  # noqa: E402
                                  rope_matrices, seq_loss, train_maps, val_loss, value_metric)

FAILS = []


def check(name, cond, detail=""):
    print(f"{name:78s} {'OK' if cond else 'FAIL'} {detail}")
    if not cond:
        FAILS.append(name)


torch.manual_seed(0)
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

cm = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)
model = Qwen2ForCausalLM(cm).eval()
for p in model.parameters():
    p.requires_grad_(False)
HD, NL, HKV = 16, 4, 2
KVD = HKV * HD
DK = NL * KVD
T, W, S = 384, 32, 4

blocks = torch.randint(0, 512, (5, T), generator=torch.Generator().manual_seed(1))
qq = torch.zeros(NL, 4, HD, HD, dtype=torch.float64)
gram = {t: torch.zeros(DK, DK, dtype=torch.float64) for t in "kv"}
s1 = {t: torch.zeros(DK, dtype=torch.float64) for t in "kv"}
data, ntok = collect(model, blocks, n_q=48, q_lo=2 * W, seed=0, qq=qq, gram=gram, s1=s1)
train, val = data[:4], data[4:]
check("collect: shapes", data[0].k.shape == (T, DK) and data[0].q.shape == (48, NL * 4 * HD) and ntok == 5 * T,
      f"{tuple(data[0].k.shape)} {tuple(data[0].q.shape)}")

# ---- T1
pca = LatentBasis.fit(s1, gram, ntok, NL, KVD, n=NL, width=4)
X = data[0].k.float()
gen = LatentBasis.from_maps(NL, KVD, NL, 4, pca.mu, {t: [pca.U[t][0] / pca.sv[t][:, None]] for t in "kv"},
                            {t: [pca.U[t][0].T * pca.sv[t][None, :]] for t in "kv"})
d1 = float((gen.reconstruct("k", X) - pca.reconstruct("k", X)).abs().max())
d2 = float((LinearMaps(pca).to_basis().reconstruct("v", data[0].v.float()) - pca.reconstruct("v", data[0].v.float())).abs().max())
check("T1 from_maps(PCA) == PCA; LinearMaps(PCA).to_basis() == PCA", d1 < 1e-4 and d2 < 1e-4, f"{d1:.1e} {d2:.1e}")

# ---- T2
m_ = {t: s1[t] / ntok for t in "kv"}
iso = {}
for t in "kv":
    C = gram[t] / ntok - torch.outer(m_[t], m_[t])
    iso[t] = [torch.eye(KVD, dtype=torch.float64) / float(torch.diagonal(C)[l * KVD:(l + 1) * KVD].mean()) for l in range(NL)]
mb = fit_metric(s1, gram, ntok, iso, NL, KVD, [4, KVD])
d = max(float((mb[4].reconstruct(t, data[0].__dict__[t].float()) - pca.reconstruct(t, data[0].__dict__[t].float())).abs().max())
        for t in "kv")
check("T2 metric PCA with isotropic per-layer metric == PCA", d < 1e-3, f"max|d| {d:.1e}")

# ---- T3
d = max(float((mb[KVD].reconstruct(t, data[0].__dict__[t].float()) - data[0].__dict__[t].float()).abs().max()) for t in "kv")
check("T3 metric PCA at full width reconstructs exactly", d < 1e-3, f"max|d| {d:.1e}")

# ---- T4
dists = torch.tensor([0, 1, 7, 100])
R = rope_matrices(model, dists)
x = torch.randn(3, HD, dtype=torch.float64)
cos, sin = model.model.rotary_emb(torch.zeros(1, 1, HD), dists.view(1, -1))
d = max(float((x @ R[i].T - _rope(x, cos[0, i].double(), sin[0, i].double())).abs().max()) for i in range(4))
q_, k_ = torch.randn(HD, dtype=torch.float64), torch.randn(HD, dtype=torch.float64)
c2, s2 = model.model.rotary_emb(torch.zeros(1, 1, HD), torch.tensor([[150, 50]]))
lp = float(_rope(q_, c2[0, 0].double(), s2[0, 0].double()) @ _rope(k_, c2[0, 1].double(), s2[0, 1].double()))
R100 = rope_matrices(model, torch.tensor([100]))[0]
lr = float(q_ @ R100.T @ k_)               # k at distance 100 behind q: q^T R_{-100} k, R_{-d} = R_d^T
check("T4 rope_matrices == rope; relative logit q^T R_d^T k", d < 1e-5 and abs(lp - lr) < 1e-4, f"{d:.1e} {abs(lp - lr):.1e}")
km = key_metric(model, qq, ntok, W, 4096)
vm = value_metric(model)
sym = max(float((m - m.T).abs().max()) for m in km + vm)
psd = min(float(torch.linalg.eigvalsh(m).min()) for m in km + vm)
check("T4 key / value metrics symmetric PSD, block diagonal per KV head",
      sym < 1e-9 and psd > -1e-9 and float(km[0][:HD, HD:].abs().max()) == 0.0, f"sym {sym:.1e} min eig {psd:.1e}")

# ---- T5
c = Consts(model, T, W, S)
cap = {}
hs = [layer.self_attn.o_proj.register_forward_hook(lambda m__, i_, o_, l=l: cap.__setitem__(l, o_[0]))
      for l, layer in enumerate(model.model.layers)]
with torch.no_grad():
    model.model(input_ids=blocks[4][None], use_cache=False)
for h in hs:
    h.remove()
d5 = 0.0
for l in range(NL):
    sl, sq = slice(l * KVD, (l + 1) * KVD), slice(l * 4 * HD, (l + 1) * 4 * HD)
    y = layer_outputs(c, l, val[0].k[:, sl], val[0].v[:, sl], val[0].q[:, sq], val[0].pos)
    d5 = max(d5, float((y - cap[l][val[0].pos].float()).abs().max() / cap[l].float().abs().max()))
check("T5 layer_outputs == model o_proj output (teacher, all layers)", d5 < 1e-4, f"max rel {d5:.1e}")

# ---- T6
full = LinearMaps(mb[KVD])
low = LinearMaps(mb[4])
lf, ll = val_loss(full, c, val), val_loss(low, c, val)
check("T6 seq_loss: ~0 at full rank, > 0 at low rank", lf < 1e-6 and ll > 1e-3, f"full {lf:.1e} low {ll:.3f}")


class Shift(torch.nn.Module):            # latent = exact + 1: every far row differs from the exact row
    def forward(self, t, X):
        return X.float() + 1.0


ls_ = val_loss(Shift(), c, val)
check("T6 the latent replaces far rows (shifted latent -> loss > 0)", ls_ > 1e-4, f"{ls_:.3f}")

# ---- T7
maps = LinearMaps(mb[4])
sel = torch.arange(16)
maps.zero_grad()
seq_loss(maps, c, train[0], sel, train=True)
g_acc = {n: p.grad.clone() for n, p in maps.named_parameters()}
maps.zero_grad()
K, V = train[0].k.float(), train[0].v.float()
Kh, Vh = maps("k", K), maps("v", V)
tot = 0
for l in range(NL):
    sl, sq = slice(l * KVD, (l + 1) * KVD), slice(l * 4 * HD, (l + 1) * 4 * HD)
    y = layer_outputs(c, l, K[:, sl], V[:, sl], train[0].q[sel][:, sq], train[0].pos[sel])
    yh = layer_outputs(c, l, K[:, sl], V[:, sl], train[0].q[sel][:, sq], train[0].pos[sel], Kh[:, sl], Vh[:, sl])
    tot = tot + ((yh - y) ** 2).sum() / (y ** 2).sum() / NL
tot.backward()
d = max(float((g_acc[n] - p.grad).abs().max() / (p.grad.abs().max() + 1e-30)) for n, p in maps.named_parameters())
check("T7 layer-by-layer gradient == plain autograd", d < 1e-4, f"max rel {d:.1e}")

# ---- T8
m8, rec = train_maps(mb[4], c, train, val, steps=40, lr_grid=(1e-3, 1e-2), sweep_steps=5, n_q=16, eval_every=10,
                     time_cap_s=600, log=lambda *a: None)
check("T8 train_maps: held-out loss <= start and improves", rec["val_best"] <= rec["val_init"] and rec["val_best"] < 0.99 * rec["val_init"],
      f"{rec['val_init']:.4f} -> {rec['val_best']:.4f} (lr {rec['lr']}, best step {rec['best_step']})")
b8 = m8.to_basis()
d = float((b8.reconstruct("k", K) - m8("k", K)).abs().max())
check("T8 to_basis reconstruct == maps", d < 1e-4, f"{d:.1e}")
st = convert_qwen_to_ssa2(Qwen2ForCausalLM(cm).eval(), Arm("dense", "all", "raw", W, S, 16, 4))
st.load_state_dict(model.state_dict())
ids = blocks[4][None, :256]
_, ld = run_chunked(st, ids, None, 32, return_logits=True)
from ssa2_db.latent_store import set_arm  # noqa: E402
set_arm(st, Arm("lat", "all", "latent", W, S, 16, 4))
_, lfull = run_chunked(st, ids, mb[KVD], 32, return_logits=True)
_, llow = run_chunked(st, ids, b8, 32, return_logits=True)
d, dl = float((lfull - ld).abs().max()), float((llow - ld).abs().max())
check("T8 full-rank metric latent through run_chunked == dense; trained low rank differs", d < 1e-3 and dl > 1e-4, f"{d:.1e} {dl:.1e}")

print("FAILS:", FAILS if FAILS else "none")
sys.exit(1 if FAILS else 0)
