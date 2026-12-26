"""SSA2 step 2 (roadmap stage E2, research/PREREG_DB50.md): linear maps of the cross-layer latent fitted to the
attention they feed, on a frozen model.

db49 (E-055) showed that a PCA latent without training loses most needles even with full reading (lat-full16):
PCA keeps the energy of K and V, not what attention needs from them. Two fits, both linear x^ = mu + ((x - mu) E) D
with one latent for all layers of a group (here all 28):

1. metric PCA (closed form): minimize sum_l (x_l - x^_l)^T M_l (x_l - x^_l) with
   keys:   M_l = 1/2 Q + 1/2 E_d[R_d Q R_d^T],  Q = sum of E[q q^T] / D over the query heads of each KV head
           (the pre-RoPE part is the SSA selection geometry, the RoPE-averaged part the read logit at distance d,
           d log-uniform over the far range [window, max_dist]);
   values: M_l = sum of W_o,h^T W_o,h over the query heads of each KV head (the error as it reaches o_proj).
   Each layer's metric is scaled to tr(M_l C_l) = 1 (equal weight per layer, as the per-layer scale of PCA).
   Optimum: S = blockdiag(M_l^1/2), U = top eigenvectors of S C S, E = S U, D = U^T S^-1.
2. layer-local distillation (Adam): starting from the better of PCA and metric PCA on held-out text, minimize the
   relative error of every layer's attention output (after o_proj) when every far key / value (outside
   window + sink) is read from the latent; teacher-forced queries, keys and values of the frozen model.

Nothing here touches the model weights.
"""

from __future__ import annotations

import math
import time

import torch
from torch import Tensor, nn

from .latent_store import LatentBasis, _rope


# ---------------------------------------------------------------- data from the frozen model


class LayerData:
    """Teacher tensors of one sequence: pre-RoPE keys and values of every position [T, NL*KVD] (fp16, CPU) and
    pre-RoPE queries [P, NL*Hq*D] at P sampled positions."""

    def __init__(self, k: Tensor, v: Tensor, q: Tensor, pos: Tensor):
        self.k, self.v, self.q, self.pos = k, v, q, pos


@torch.no_grad()
def add_gram(X: Tensor, gram: Tensor, s1: Tensor):
    """gram += X^T X, s1 += sum X (float64). The product is taken in float32 around the block mean: key channels of
    layer 0 have means near 300 and a tiny variance, which a plain float32 X^T X rounds away (db57b, E-069)."""
    Xf = X.float()
    m = Xf.mean(0)
    Xf = Xf - m
    G, s, m = (Xf.T @ Xf).double().to(gram.device), Xf.sum(0).double().to(gram.device), m.double().to(gram.device)
    h = s + m * (len(X) / 2)
    gram.add_(G).addr_(m, h).addr_(h, m)
    s1 += (s + m * len(X)).to(s1.device)


@torch.no_grad()
def collect(model, blocks: Tensor, n_q: int, q_lo: int, seed: int, qq: Tensor | None = None,
            gram: dict | None = None, s1: dict | None = None) -> tuple[list, int]:
    """Run the frozen model on each block [N, T]; keep keys / values of all positions and queries at n_q positions
    in [q_lo, T). Optionally accumulate per-head E[q q^T] sums qq [NL, Hq, D, D] (float64) and the K / V Gram and
    sums (float64) used by the closed-form fits. Returns (list of LayerData, tokens seen)."""
    layers = model.model.layers
    NL = len(layers)
    a0 = layers[0].self_attn
    D = a0.head_dim
    cap = {}
    hs = []
    dev = next(model.parameters()).device                     # layers may sit on several GPUs: gather on the first one
    for l, layer in enumerate(layers):
        for nm in ("q", "k", "v"):
            mod = getattr(layer.self_attn, f"{nm}_proj")
            hs.append(mod.register_forward_hook(lambda m_, i_, o_, nm=nm, l=l: cap.__setitem__((nm, l), o_[0].to(dev))))
    g = torch.Generator().manual_seed(seed)
    out, ntok = [], 0
    try:
        for b in blocks:
            cap.clear()
            model.model(input_ids=b[None].to(dev), use_cache=False)
            T = b.shape[0]
            pos = torch.randperm(T - q_lo, generator=g)[:n_q].sort().values + q_lo
            K = torch.cat([cap[("k", l)] for l in range(NL)], 1)
            V = torch.cat([cap[("v", l)] for l in range(NL)], 1)
            Q = torch.cat([cap[("q", l)][pos.to(dev)] for l in range(NL)], 1)
            if qq is not None:
                for l in range(NL):
                    ql = cap[("q", l)].float().view(T, -1, D)
                    qq[l] += torch.einsum("thd,the->hde", ql, ql).double().to(qq.device)
            if gram is not None:
                for t, X in (("k", K), ("v", V)):
                    add_gram(X, gram[t], s1[t])
            out.append(LayerData(K.half().cpu(), V.half().cpu(), Q.half().cpu(), pos))
            ntok += T
    finally:
        for h in hs:
            h.remove()
        cap.clear()
    return out, ntok


# ---------------------------------------------------------------- closed-form fits


def rope_matrices(model, dists: Tensor) -> Tensor:
    """R_d [len(dists), D, D] with rope(x, d) = R_d x (the model's own rotary embedding)."""
    a0 = model.model.layers[0].self_attn
    D = a0.head_dim
    dev = next(model.parameters()).device
    dummy = torch.zeros(1, 1, D, device=dev, dtype=torch.float32)
    cos, sin = model.model.rotary_emb(dummy, dists.view(1, -1).to(dev))
    cos, sin = cos[0].float().cpu().double(), sin[0].float().cpu().double()          # [n, D]
    eye = torch.eye(D, dtype=torch.float64)
    # row j of _rope(I) = R e_j = column j of R
    return torch.stack([_rope(eye, c, s).T for c, s in zip(cos, sin)])


def key_metric(model, qq: Tensor, ntok: int, window: int, max_dist: int, n_dist: int = 256) -> list:
    """Per layer [KVD, KVD] (float64): 1/2 Q + 1/2 E_d[R_d Q R_d^T] per KV head (block diagonal)."""
    a0 = model.model.layers[0].self_attn
    D = a0.head_dim
    Hq = qq.shape[1]
    Hkv = model.config.num_key_value_heads
    G = Hq // Hkv
    d = torch.exp(torch.linspace(math.log(window), math.log(max_dist), n_dist)).round().long()
    R = rope_matrices(model, d)                                                        # [n, D, D]
    out = []
    for l in range(qq.shape[0]):
        blocks = []
        for j in range(Hkv):
            Q = qq[l, j * G:(j + 1) * G].sum(0).cpu() / (ntok * D)
            Qr = torch.einsum("nab,bc,ndc->ad", R, Q, R) / len(d)
            blocks.append(0.5 * Q + 0.5 * Qr)
        out.append(torch.block_diag(*blocks))
    return out


def value_metric(model) -> list:
    """Per layer [KVD, KVD] (float64): sum over the query heads of each KV head of W_o,h^T W_o,h."""
    out = []
    for layer in model.model.layers:
        a = layer.self_attn
        D = a.head_dim
        Wo = a.o_proj.weight.detach().double().cpu()                                    # [hidden, Hq*D]
        Hq = Wo.shape[1] // D
        Hkv = model.config.num_key_value_heads
        G = Hq // Hkv
        blocks = []
        for j in range(Hkv):
            Wj = Wo[:, j * G * D:(j + 1) * G * D].view(-1, G, D)
            blocks.append(torch.einsum("xgd,xge->de", Wj, Wj))
        out.append(torch.block_diag(*blocks))
    return out


def _sym_pow(M: Tensor, p: float, ridge: float) -> Tensor:
    ev, V = torch.linalg.eigh(M)
    ev = ev.clamp_min(ridge * ev.clamp_min(0).mean())
    return (V * ev.pow(p)) @ V.T


def fit_metric(s1: dict, gram: dict, ntok: int, metric: dict, n_layers: int, kvd: int, widths: list,
               ridge: float = 1e-4, device=None) -> dict:
    """Closed-form metric PCA, one latent for all layers (n = n_layers), for every width in `widths` (one
    eigendecomposition). metric[t]: list of per-layer [KVD, KVD]. Returns {width: LatentBasis}."""
    mu, enc, dec = {}, {w: {} for w in widths}, {w: {} for w in widths}
    for t in "kv":
        m = s1[t] / ntok
        C = gram[t] / ntok - torch.outer(m, m)
        Sb, Sib = [], []
        for l in range(n_layers):
            sl = slice(l * kvd, (l + 1) * kvd)
            Ml = metric[t][l].double()
            Ml = Ml / float((Ml * C[sl, sl]).sum())                      # tr(M_l C_l) = 1 (both symmetric)
            Sb.append(_sym_pow(Ml, 0.5, ridge))
            Sib.append(_sym_pow(Ml, -0.5, ridge))
        S, Si = torch.block_diag(*Sb), torch.block_diag(*Sib)
        _, U = torch.linalg.eigh(S @ C @ S)
        U = U.flip(1)
        mu[t] = m
        for w in widths:
            Ur = U[:, :n_layers * w]
            enc[w][t], dec[w][t] = [S @ Ur], [Ur.T @ Si]
        del S, Si, U, C
    return {w: LatentBasis.from_maps(n_layers, kvd, n_layers, w, mu, enc[w], dec[w], device) for w in widths}


# ---------------------------------------------------------------- trainable maps and the layer-local loss


class LinearMaps(nn.Module):
    """x^ = mu + ((x - mu) E) D for K and V rows [T, NL*KVD]; one group (n = NL)."""

    def __init__(self, basis: LatentBasis):
        super().__init__()
        assert basis.n == basis.NL, "one latent for all layers"
        self.NL, self.KVD, self.width = basis.NL, basis.KVD, basis.width
        for t in "kv":
            s = basis.sv[t].float()
            U = basis.U[t][0].float()
            Dm = U.T if basis.dec is None else basis.dec[t][0].float()
            self.register_buffer(f"mu_{t}", basis.mu[t].float().clone())
            setattr(self, f"enc_{t}", nn.Parameter((U / s[:, None]).clone()))              # normalization folded in
            setattr(self, f"dec_{t}", nn.Parameter((Dm * s[None, :]).clone()))

    def forward(self, t: str, X: Tensor) -> Tensor:
        mu = getattr(self, f"mu_{t}")
        return mu + ((X.float() - mu) @ getattr(self, f"enc_{t}")) @ getattr(self, f"dec_{t}")

    def to_basis(self, device=None) -> LatentBasis:
        g = lambda nm: getattr(self, nm).detach()
        return LatentBasis.from_maps(self.NL, self.KVD, self.NL, self.width, {t: g(f"mu_{t}") for t in "kv"},
                                     {t: [g(f"enc_{t}")] for t in "kv"}, {t: [g(f"dec_{t}")] for t in "kv"}, device)


class Consts:
    """Per-model constants of the loss: rotary cos / sin of positions 0..T-1, o_proj weights, shapes."""

    def __init__(self, model, T: int, window: int, sink: int):
        a0 = model.model.layers[0].self_attn
        self.D = a0.head_dim
        self.Hkv = model.config.num_key_value_heads
        self.Hq = model.config.num_attention_heads
        self.NL = len(model.model.layers)
        self.KVD = self.Hkv * self.D
        self.W, self.S = window, sink
        dev = next(model.parameters()).device
        dummy = torch.zeros(1, 1, self.D, device=dev, dtype=torch.float32)
        cos, sin = model.model.rotary_emb(dummy, torch.arange(T, device=dev).view(1, -1))
        self.cos, self.sin = cos[0].float().to(dev), sin[0].float().to(dev)                           # [T, D]
        self.Wo = [layer.self_attn.o_proj.weight.detach().float().to(dev) for layer in model.model.layers]   # one device
        self.dev = dev


def layer_outputs(c: Consts, l: int, k: Tensor, v: Tensor, q: Tensor, pos: Tensor, kh: Tensor | None = None,
                  vh: Tensor | None = None) -> Tensor:
    """o_proj output (no bias) of layer l at the query positions [P, hidden]. k, v, kh, vh: pre-RoPE rows of the
    layer [T, KVD]; q: [P, Hq*D]. With kh / vh, keys / values of far tokens (outside window + sink) come from them."""
    T, P, D, Hkv, G = k.shape[0], q.shape[0], c.D, c.Hkv, c.Hq // c.Hkv
    cos, sin = c.cos[:T], c.sin[:T]
    kk = _rope(k.float().view(T, Hkv, D).transpose(0, 1), cos, sin)                        # [Hkv, T, D]
    pi = pos.to(cos.device)
    qq = _rope(q.float().view(P, c.Hq, D).transpose(0, 1), cos[pi], sin[pi]).view(Hkv, G, P, D)
    tpos = torch.arange(T, device=k.device).view(1, -1)
    p_ = pos.to(k.device).view(-1, 1)
    causal = tpos <= p_
    near = (tpos > p_ - c.W) | (tpos < c.S)
    far = causal & ~near                                                                     # [P, T]
    lg = torch.einsum("hgpd,htd->hgpt", qq, kk) / math.sqrt(D)
    if kh is not None:
        kkh = _rope(kh.float().view(T, Hkv, D).transpose(0, 1), cos, sin)
        lh = torch.einsum("hgpd,htd->hgpt", qq, kkh) / math.sqrt(D)
        lg = torch.where(far, lh, lg)
    lg = lg.masked_fill(~causal, -torch.inf)
    w = torch.softmax(lg, -1)
    vv = v.float().view(T, Hkv, D).transpose(0, 1)
    if vh is not None:
        vvh = vh.float().view(T, Hkv, D).transpose(0, 1)
        o = torch.einsum("hgpt,htd->hgpd", w.masked_fill(far, 0.0), vv) + torch.einsum("hgpt,htd->hgpd", w * far, vvh)
    else:
        o = torch.einsum("hgpt,htd->hgpd", w, vv)
    o = o.reshape(c.Hq, P, D).transpose(0, 1).reshape(P, c.Hq * D)
    return o @ c.Wo[l].T


def seq_loss(maps, c: Consts, d: LayerData, sel: Tensor | None = None, train: bool = False) -> float:
    """Mean over layers of ||y_latent - y||^2 / ||y||^2 at the query positions (sel: subset of them).
    With train=True, accumulates gradients into maps (layer by layer, the reconstruction once)."""
    K = d.k.to(c.dev).float()
    V = d.v.to(c.dev).float()
    q, pos = (d.q, d.pos) if sel is None else (d.q[sel], d.pos[sel])
    q = q.to(c.dev)
    if train:
        Kh_g, Vh_g = maps("k", K), maps("v", V)
        Kh, Vh = Kh_g.detach().requires_grad_(), Vh_g.detach().requires_grad_()
    else:
        with torch.no_grad():
            Kh, Vh = maps("k", K), maps("v", V)
    tot = 0.0
    for l in range(c.NL):
        sl = slice(l * c.KVD, (l + 1) * c.KVD)
        sq = slice(l * c.Hq * c.D, (l + 1) * c.Hq * c.D)
        with torch.no_grad():
            y = layer_outputs(c, l, K[:, sl], V[:, sl], q[:, sq], pos)
        with torch.set_grad_enabled(train):
            yh = layer_outputs(c, l, K[:, sl], V[:, sl], q[:, sq], pos, Kh[:, sl], Vh[:, sl])
            loss = ((yh - y) ** 2).sum() / (y ** 2).sum() / c.NL
        if train:
            loss.backward()
        tot += float(loss.detach())
    if train:
        torch.autograd.backward([Kh_g, Vh_g], [Kh.grad, Vh.grad])
    return tot


def val_loss(maps, c: Consts, val: list) -> float:
    return float(sum(seq_loss(maps, c, d) for d in val) / len(val))


def train_maps(init: LatentBasis, c: Consts, train: list, val: list, steps: int, lr_grid: tuple, sweep_steps: int,
               n_q: int, eval_every: int, time_cap_s: float, seed: int = 0, log=print) -> tuple[LinearMaps, dict]:
    """Adam on the layer-local loss. A short sweep picks the learning rate (relative to each tensor's RMS) by
    held-out loss; the full run keeps the best held-out state, the start included. Returns (maps, log)."""
    t0 = time.time()
    maps0 = LinearMaps(init).to(c.dev)
    state0 = {k: v.clone() for k, v in maps0.state_dict().items()}
    rec = {"val_init": val_loss(maps0, c, val), "sweep": {}, "curve": []}

    def run(lr_rel, n_steps, track):
        maps = LinearMaps(init).to(c.dev)
        maps.load_state_dict(state0)
        params = [p for n_, p in maps.named_parameters()]
        groups = [{"params": [p], "lr": lr_rel * float(p.detach().pow(2).mean().sqrt())} for p in params]
        for g_ in groups:
            g_["lr0"] = g_["lr"]
        opt = torch.optim.Adam(groups)
        gen = torch.Generator().manual_seed(seed)
        best = (rec["val_init"], {k: v.clone() for k, v in maps.state_dict().items()}, 0)
        for s in range(1, n_steps + 1):
            for g_ in opt.param_groups:
                g_["lr"] = g_["lr0"] * 0.5 * (1 + math.cos(math.pi * (s - 1) / n_steps)) * min(1.0, s / 20)
            d = train[int(torch.randint(len(train), (1,), generator=gen))]
            sel = torch.randperm(len(d.pos), generator=gen)[:n_q]
            opt.zero_grad(set_to_none=True)
            seq_loss(maps, c, d, sel, train=True)
            opt.step()
            last = s == n_steps or time.time() - t0 > time_cap_s
            if track and (s % eval_every == 0 or last):
                vl = val_loss(maps, c, val)
                rec["curve"].append((s, vl, time.time() - t0))
                log(f"  step {s}: val {vl:.4f} ({time.time() - t0:.0f}s)")
                if vl < best[0]:
                    best = (vl, {k: v.clone() for k, v in maps.state_dict().items()}, s)
            if last:
                break
        return maps, best, s

    for lr in lr_grid:
        m_, _, _ = run(lr, sweep_steps, False)
        rec["sweep"][lr] = val_loss(m_, c, val)
        log(f"  lr {lr}: val after {sweep_steps} steps {rec['sweep'][lr]:.4f}")
        del m_
    lr = min(rec["sweep"], key=rec["sweep"].get)
    maps, best, done = run(lr, steps, True)
    maps.load_state_dict(best[1])
    rec.update(lr=lr, steps_done=done, best_step=best[2], val_best=best[0], sec=time.time() - t0)
    return maps, rec
