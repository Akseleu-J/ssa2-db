"""SSA2 step 1: block-sparse attention that reads far tokens from a cross-layer latent K/V store.

Far tokens (outside the exact window and sink) are represented by one latent per token shared by a
group of n consecutive layers (PCA basis of normalized pre-RoPE keys / values, research/PREREG_DB48.md).
Selection and reading follow SSA (jonsmirl/ssa): per-query top blocks by a summary score, exact softmax
over [window | sink | selected blocks]. Selected blocks are read from the reconstruction of the latent.

Quality simulation, not a memory system: the exact cache is still kept (HF DynamicCache) for the window,
the sink and the raw arms; latent arms never read an exact key or value outside window + sink (audited by
poisoning the exact far cache). Outputs equal those of a store that decompresses only selected blocks.

Chunked prefill: the prompt passes through the model in chunks of at most `window` tokens. A chunk's
latent is written after it has passed all layers, so every far token (distance >= window) is already in
the store. Decoding is the same with chunks of one token.

Arms (Arm.select x Arm.source):
  all     + raw     dense attention
  all     + latent  exact window + sink, every other key / value from the latent (full decompression)
  unique  + raw     UNIQUE score (q.mean + 0.5 ||q|| ||std||) on post-RoPE keys, per-query top blocks (E-053)
  ssa     + raw     SSA second-cumulant score on pre-RoPE keys (SSA routes on pre-RoPE geometry)
  ssa     + latent  SSA2: the same score on the pre-RoPE latent reconstruction, selected blocks from the latent

Block summary of an SSA2 arm (Arm.summary, research/PREREG_DB50B.md):
  rec    SSA score on the reconstruction in key coordinates (block mean / per-dim variance of x^, db49-db50)
  lat    SSA score in latent coordinates: one code z per token for all layers of a group; per block the mean and
         per-coordinate variance of z (shared by every layer and head); the query is mapped to q~ = D_lh (s * q), and
         score = q~.mean / sqrt(D) + sum_j q~_j^2 var_j / (2D)   (q.mu_lh is the same for every block: dropped)
  quest  upper bound of q~.z over the block from per-coordinate max / min of z (Quest in latent coordinates)
  raw    diagnostic only: the raw SSA score on exact pre-RoPE keys, blocks still read from the latent
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


# ---------------------------------------------------------------- latent basis


class LatentBasis:
    """Per-layer normalization (mean vector, one scale) + one PCA basis per group of n consecutive layers."""

    def __init__(self, n_layers: int, kvd: int, n: int, width: int, mu: dict, sv: dict, basis: dict, dec: dict | None = None):
        assert n_layers % n == 0, (n_layers, n)
        self.NL, self.KVD, self.n, self.width = n_layers, kvd, n, width
        self.mu, self.sv, self.U = mu, sv, basis          # t in "kv": [NL*KVD], [NL*KVD], list of [n*KVD, n*width]
        self.dec = dec                                    # None: orthonormal PCA (decoder = U^T); else list of [n*width, n*KVD]

    @classmethod
    def from_maps(cls, n_layers: int, kvd: int, n: int, width: int, mu: dict, enc: dict, dec: dict, device=None):
        """A general linear latent (encoder != decoder, e.g. trained, research/PREREG_DB50.md): x^ = mu + ((x - mu) E) D."""
        sv = {t: torch.ones_like(mu[t]).float().to(device) for t in "kv"}
        return cls(n_layers, kvd, n, width, {t: mu[t].float().to(device) for t in "kv"}, sv,
                   {t: [e.float().contiguous().to(device) for e in enc[t]] for t in "kv"},
                   {t: [d.float().contiguous().to(device) for d in dec[t]] for t in "kv"})

    @classmethod
    def fit(cls, s1: dict, gram: dict, ntok: int, n_layers: int, kvd: int, n: int, width: int, device=None):
        """s1[t]: sum of rows [NL*KVD] (float64), gram[t]: X^T X [NL*KVD, NL*KVD] (float64), t in "kv"."""
        mu, sv, U = {}, {}, {}
        r = n * width
        for t in "kv":
            m = s1[t] / ntok
            C = gram[t] / ntok - torch.outer(m, m)
            s_l = torch.stack([torch.sqrt(torch.diagonal(C)[l * kvd:(l + 1) * kvd].mean()) for l in range(n_layers)])
            s = s_l.repeat_interleave(kvd)
            Cn = C / torch.outer(s, s)
            mu[t], sv[t], U[t] = m.float().to(device), s.float().to(device), []
            for g in range(n_layers // n):
                sl = slice(g * n * kvd, (g + 1) * n * kvd)
                _, vec = torch.linalg.eigh(Cn[sl, sl])
                U[t].append(vec.flip(1)[:, :r].float().contiguous().to(device))
        return cls(n_layers, kvd, n, width, mu, sv, U)

    def narrowed(self, width: int) -> "LatentBasis":
        """The same basis truncated to a smaller width per layer (PCA bases are nested)."""
        assert width <= self.width and self.dec is None, "only orthonormal PCA bases are nested"
        r = self.n * width
        return LatentBasis(self.NL, self.KVD, self.n, width, self.mu, self.sv,
                           {t: [u[:, :r] for u in self.U[t]] for t in "kv"})

    def reconstruct(self, t: str, X: Tensor) -> Tensor:
        """X [T, NL*KVD] raw rows -> reconstruction through the rank n*width latent of each group."""
        Xn = (X.float() - self.mu[t]) / self.sv[t]
        out = torch.empty_like(Xn)
        w = self.n * self.KVD
        for g, U in enumerate(self.U[t]):
            sl = slice(g * w, (g + 1) * w)
            out[:, sl] = (Xn[:, sl] @ U) @ (U.T if self.dec is None else self.dec[t][g])
        return out * self.sv[t] + self.mu[t]

    def encode(self, t: str, X: Tensor) -> Tensor:
        """X [T, NL*KVD] raw rows -> codes [T, groups * n*width] (normalized, centered rows times the encoder)."""
        Xn = (X.float() - self.mu[t]) / self.sv[t]
        w = self.n * self.KVD
        return torch.cat([Xn[:, g * w:(g + 1) * w] @ U for g, U in enumerate(self.U[t])], dim=1)

    def decoder(self, t: str, g: int) -> Tensor:
        """[n*width, n*KVD] decoder of group g (U^T for an orthonormal basis)."""
        return self.U[t][g].T if self.dec is None else self.dec[t][g]

    def q_tilde(self, layer: int, q: Tensor) -> tuple[int, Tensor]:
        """Pre-RoPE queries q [B,Hkv,G,n,D] of `layer` -> (group, q~ [B,Hkv,G,n,r]) with q.x^_lh = q~.z + q.mu_lh."""
        g, o = divmod(layer, self.n)
        Hkv, D = q.shape[1], q.shape[-1]
        Dl = self.decoder("k", g)[:, o * self.KVD:(o + 1) * self.KVD]                       # [r, Hkv*D]
        sv = self.sv["k"][layer * self.KVD:(layer + 1) * self.KVD].view(Hkv, 1, D)
        Dl = (Dl.view(-1, Hkv, D).permute(1, 0, 2) * sv)                                     # [Hkv, r, D]
        return g, torch.einsum("bhgtd,hrd->bhgtr", q.float(), Dl)

    def energy(self, t: str, X: Tensor) -> float:
        """Fraction of the normalized, centered energy of rows X kept by the latent."""
        Xn = (X.float() - self.mu[t]) / self.sv[t]
        R = (self.reconstruct(t, X) - self.mu[t]) / self.sv[t]
        return 1.0 - float(((Xn - R) ** 2).sum() / (Xn ** 2).sum())


# ---------------------------------------------------------------- scorers


def block_mean_std(k: Tensor, block: int) -> tuple[Tensor, Tensor]:
    B, H, L, D = k.shape
    kb = k.float().view(B, H, L // block, block, D)
    return kb.mean(3), kb.std(3, unbiased=False).norm(dim=-1)


def block_mean_var(k: Tensor, block: int) -> tuple[Tensor, Tensor]:
    B, H, L, D = k.shape
    kb = k.float().view(B, H, L // block, block, D)
    return kb.mean(3), kb.var(3, unbiased=False)


def latent_block_stats(z: Tensor, block: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Codes z [B,L,r] (L a multiple of block) -> per block mean, variance, max, min [B,NB,r]."""
    B, L, r = z.shape
    zb = z.float().view(B, L // block, block, r)
    return zb.mean(2), zb.var(2, unbiased=False), zb.amax(2), zb.amin(2)


def lat_scores(qt: Tensor, mean: Tensor, var: Tensor, D: int) -> Tensor:
    """SSA second-cumulant score in latent coordinates: qt [B,Hkv,G,n,r], mean / var [B,NB,r] -> [B,Hkv*G,n,NB]."""
    sc = torch.einsum("bhgtr,bnr->bhgtn", qt, mean) / math.sqrt(D) + torch.einsum("bhgtr,bnr->bhgtn", qt * qt, var) / (2 * D)
    return sc.flatten(1, 2)


def quest_scores(qt: Tensor, zmax: Tensor, zmin: Tensor, D: int) -> Tensor:
    """max over the block box of qt.z: sum_j max(qt_j zmax_j, qt_j zmin_j) = qt.(M+m)/2 + |qt|.(M-m)/2 (logit units)."""
    sc = torch.einsum("bhgtr,bnr->bhgtn", qt, (zmax + zmin) / 2) + torch.einsum("bhgtr,bnr->bhgtn", qt.abs(), (zmax - zmin) / 2)
    return (sc / math.sqrt(D)).flatten(1, 2)


def unique_scores(x: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """UNIQUE (per head): x [B,Hkv,G,n,D], mean [B,Hkv,NB,D], std [B,Hkv,NB] -> [B,Hkv*G,n,NB]."""
    sc = torch.einsum("bhgtd,bhnd->bhgtn", x, mean) + 0.5 * x.norm(dim=-1, keepdim=True) * std[:, :, None, None]
    return sc.flatten(1, 2)


def ssa_scores(x: Tensor, mean: Tensor, var: Tensor) -> Tensor:
    """SSA Eq. 4.2 in logit units: block log-sum-exp of l = q.k / sqrt(D) to second order,
    mean(l) + var(l) / 2 with the diagonal covariance: q.mu / sqrt(D) + sum_d q_d^2 sigma_d^2 / (2 D)."""
    D = x.shape[-1]
    sc = torch.einsum("bhgtd,bhnd->bhgtn", x, mean) / math.sqrt(D) + torch.einsum("bhgtd,bhnd->bhgtn", x * x, var) / (2 * D)
    return sc.flatten(1, 2)


# ---------------------------------------------------------------- arms and attention


@dataclass(frozen=True)
class Arm:
    name: str
    select: str                  # "all" | "unique" | "ssa"
    source: str                  # "raw" | "latent"
    window: int = 128
    sink: int = 4
    block: int = 16
    n_select: int = 32
    summary: str = "rec"         # ssa + latent: "rec" | "lat" | "quest" | "raw" (module docstring)

    def __post_init__(self):
        assert self.select in ("all", "unique", "ssa") and self.source in ("raw", "latent"), self
        assert self.summary in ("rec", "lat", "quest", "raw"), self


def _rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class StoreState:
    """Extra per-layer state carried next to the HF cache: pre-RoPE exact keys, the latent reconstruction
    (pre- and post-RoPE keys, values) of committed tokens, and the pending (uncommitted) chunk."""

    def __init__(self, n_layers: int):
        self.kpre = [None] * n_layers            # exact pre-RoPE keys [B,Hkv,L,D] (raw SSA arm scores on these)
        self.krec_pre = [None] * n_layers
        self.krec = [None] * n_layers
        self.vrec = [None] * n_layers
        self.pending = [None] * n_layers         # (k_pre, v) of the current chunk
        self.z = None                            # key codes of committed tokens [B,L,groups*r] (lat / quest summaries)
        self.zstats = None                       # (committed, {group: block stats}) cache
        self.basis = None                        # the latent basis of the store (q~ for lat / quest summaries)
        self.pe = None                           # (cos, sin) of the current chunk
        self.committed = 0                       # tokens in the latent store
        self.poison_exact_far = False            # audit: NaN-out exact far keys (latent arms must not read them)


def _cat(a, b):
    return b if a is None else torch.cat([a, b], dim=2)


def _cat1(a, b):
    return b if a is None else torch.cat([a, b], dim=1)


def block_scores(arm: Arm, state: StoreState, layer: int, q: Tensor, qpre: Tensor, k: Tensor, kpre: Tensor, NB: int) -> Tensor:
    """Selection scores [B,Hq,n,NB] of the first NB blocks for an arm with select in ("unique", "ssa")."""
    B, Hq, n, D = q.shape
    Hkv = k.shape[1]
    G, BLK = Hq // Hkv, arm.block
    if arm.select == "unique":
        kk = state.krec[layer] if arm.source == "latent" else k
        mean, std = block_mean_std(kk[:, :, : NB * BLK], BLK)
        return unique_scores(q.float().view(B, Hkv, G, n, D), mean, std)
    summary = arm.summary if arm.source == "latent" else "raw"
    if summary in ("rec", "raw"):
        kk = state.krec_pre[layer] if summary == "rec" else kpre
        mean, var = block_mean_var(kk[:, :, : NB * BLK], BLK)
        return ssa_scores(qpre.float().view(B, Hkv, G, n, D), mean, var)
    basis = state.basis
    g, qt = basis.q_tilde(layer, qpre.view(B, Hkv, G, n, D))
    if state.zstats is None or state.zstats[0] != (state.committed, NB):
        r = basis.n * basis.width
        st = {gg: latent_block_stats(state.z[:, : NB * BLK, gg * r:(gg + 1) * r], BLK) for gg in range(len(basis.U["k"]))}
        state.zstats = ((state.committed, NB), st)
    mean, var, mx, mn = state.zstats[1][g]
    return lat_scores(qt, mean, var, D) if summary == "lat" else quest_scores(qt, mx, mn, D)


def commit(state: StoreState, basis: LatentBasis | None):
    """After a chunk passed every layer: write its latent (reconstruction) to the store."""
    pend = state.pending
    if pend[0] is None:
        return
    B, Hkv, n, D = pend[0][0].shape
    if basis is not None:
        rows = {t: torch.cat([p[i].transpose(1, 2).reshape(B * n, Hkv * D) for p in pend], dim=1) for i, t in enumerate("kv")}
        rec = {t: basis.reconstruct(t, rows[t]) for t in "kv"}
        state.z = _cat1(state.z, basis.encode("k", rows["k"]).view(B, n, -1))
        state.basis = basis
        cos, sin = (x.unsqueeze(1).float() for x in state.pe)
        for l in range(len(pend)):
            sl = slice(l * Hkv * D, (l + 1) * Hkv * D)
            kp = rec["k"][:, sl].view(B, n, Hkv, D).transpose(1, 2)
            vp = rec["v"][:, sl].view(B, n, Hkv, D).transpose(1, 2)
            dt = pend[l][1].dtype
            state.krec_pre[l] = _cat(state.krec_pre[l], kp.to(dt))
            state.krec[l] = _cat(state.krec[l], _rope(kp, cos, sin).to(dt))
            state.vrec[l] = _cat(state.vrec[l], vp.to(dt))
    state.committed += n
    state.pending = [None] * len(pend)


def ssa2_attend(q: Tensor, qpre: Tensor, k: Tensor, v: Tensor, kpre: Tensor, state: StoreState, layer: int,
                arm: Arm, pos0: int) -> Tensor:
    """Queries at pos0..pos0+n-1 (q post-RoPE, qpre pre-RoPE, [B,Hq,n,D]) against the cache k/v [B,Hkv,Lk,D]
    (exact, post-RoPE, incl. the chunk). -> [B,n,Hq,D]."""
    B, Hq, n, D = q.shape
    Hkv, Lk = k.shape[1], k.shape[2]
    G, W, S, BLK = Hq // Hkv, arm.window, arm.sink, arm.block
    dev = q.device
    t = torch.arange(pos0, pos0 + n, device=dev).view(-1, 1)
    kpos = torch.arange(Lk, device=dev).view(1, -1)
    causal = kpos <= t
    near = causal & ((kpos > t - W) | (kpos < S))                               # exact zone [n,Lk]
    far_all = causal & ~near
    Lc = state.committed if arm.source == "latent" else Lk
    if arm.source == "latent":
        assert not bool((far_all[:, Lc:]).any()), "a far token is not in the latent store yet (chunk > window?)"
    if state.poison_exact_far and arm.source == "latent" and arm.summary != "raw" and pos0 - W + 1 > S:
        # audit: exact pre-RoPE far keys replaced by garbage too (selection of a latent arm must not read them)
        g_ = torch.Generator(device="cpu").manual_seed(1000 + layer)
        kpre = kpre.clone()
        kpre[:, :, S:pos0 - W + 1] = 100.0 * torch.randn(kpre[:, :, S:pos0 - W + 1].shape, generator=g_).to(dev, kpre.dtype)
    if arm.select == "all":
        far = far_all.view(1, 1, n, Lk).expand(B, Hq, n, Lk)
    else:
        NB = min(Lc, Lk) // BLK
        far = torch.zeros(B, Hq, n, Lk, dtype=torch.bool, device=dev)
        if NB > 0 and arm.n_select > 0:
            with torch.no_grad():
                sc = block_scores(arm, state, layer, q, qpre, k, kpre, NB)
                blk_end = torch.arange(NB, device=dev) * BLK + BLK - 1
                elig = blk_end.view(1, -1) < (t - W + 1)
                sc = sc.masked_fill(~elig.view(1, 1, n, NB), -torch.inf)
                top = sc.topk(min(arm.n_select, NB), dim=-1)
                ch = torch.zeros(sc.shape, dtype=torch.bool, device=dev).scatter_(-1, top.indices, torch.isfinite(top.values))
                far[..., : NB * BLK] = ch.repeat_interleave(BLK, dim=-1)
            far = far & far_all.view(1, 1, n, Lk)
    keep = near.view(1, 1, n, Lk) | far
    qg = q.float().view(B, Hkv, G, n, D)
    kx, vx = k.float(), v.float()
    if state.poison_exact_far and arm.source == "latent":
        # audit: exact keys / values of tokens that are far for every query of the chunk replaced by garbage;
        # a latent arm must give bit-identical output (it reads them from the store only)
        hi = pos0 - W + 1
        if hi > S:
            g = torch.Generator(device="cpu").manual_seed(layer)
            kx, vx = kx.clone(), vx.clone()
            kx[:, :, S:hi] = 100.0 * torch.randn(kx[:, :, S:hi].shape, generator=g).to(dev)
            vx[:, :, S:hi] = 100.0 * torch.randn(vx[:, :, S:hi].shape, generator=g).to(dev)
    lg = torch.einsum("bhgnd,bhkd->bhgnk", qg, kx) / math.sqrt(D)
    farv = far.view(B, Hkv, G, n, Lk)
    latent = arm.source == "latent" and Lc > 0
    if latent:
        lr = torch.einsum("bhgnd,bhkd->bhgnk", qg, state.krec[layer].float()) / math.sqrt(D)
        lg[..., :Lc] = torch.where(farv[..., :Lc], lr, lg[..., :Lc])
    lg = lg.masked_fill(~keep.view(B, Hkv, G, n, Lk), -torch.inf)
    w = torch.softmax(lg, dim=-1)
    if latent:
        wf = w[..., :Lc] * farv[..., :Lc]
        wn = w.masked_fill(farv, 0.0)
        out = torch.einsum("bhgnk,bhkd->bhgnd", wn, vx) + torch.einsum("bhgnk,bhkd->bhgnd", wf, state.vrec[layer].float())
    else:
        out = torch.einsum("bhgnk,bhkd->bhgnd", w, vx)
    return out.reshape(B, Hq, n, D).to(q.dtype).transpose(1, 2).contiguous()


# ---------------------------------------------------------------- Qwen2 patch and chunked generation


def convert_qwen_to_ssa2(model, arm: Arm):
    """Patch every Qwen2 attention to ssa2_attend. Needs a DynamicCache carrying `.ssa2` (StoreState)."""
    from types import MethodType
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.ssa2_arm = arm

        def forward(this, hidden_states, position_embeddings, attention_mask=None,
                    past_key_values=None, cache_position=None, **kwargs):
            if past_key_values is None:
                past_key_values = kwargs.get("past_key_value")
            st = getattr(past_key_values, "ssa2", None)
            assert st is not None, "ssa2 attention needs a cache with .ssa2 = StoreState(...)"
            shape = (*hidden_states.shape[:-1], -1, this.head_dim)
            qpre = this.q_proj(hidden_states).view(shape).transpose(1, 2)
            kpre = this.k_proj(hidden_states).view(shape).transpose(1, 2)
            v = this.v_proj(hidden_states).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(qpre, kpre, *position_embeddings)
            l = this.layer_idx
            pos0 = past_key_values.get_seq_length(l)
            k_all, v_all = past_key_values.update(k, v, l, {"cache_position": cache_position})
            st.kpre[l] = _cat(st.kpre[l], kpre)
            st.pending[l] = (kpre, v)
            st.pe = position_embeddings
            out = ssa2_attend(q, qpre, k_all, v_all, st.kpre[l], st, l, this.ssa2_arm, pos0)
            return this.o_proj(out.reshape(*hidden_states.shape[:-1], -1)), None

        attn.forward = MethodType(forward, attn)
    model.config.use_cache = True
    return model


def set_arm(model, arm: Arm):
    for layer in model.model.layers:
        layer.self_attn.ssa2_arm = arm


@torch.no_grad()
def run_chunked(model, ids: Tensor, basis: LatentBasis | None, chunk: int, tokens_to_generate: int = 0,
                eos: int | None = None, poison: bool = False, return_logits: bool = False):
    """Chunked prefill (chunks <= window) + greedy decoding through the patched model.
    Returns (generated token ids, last prefill logits [B,V] if return_logits)."""
    from transformers import DynamicCache

    arm = model.model.layers[0].self_attn.ssa2_arm
    assert chunk <= arm.window, "chunk must not exceed the exact window"
    cache = DynamicCache()
    cache.ssa2 = StoreState(len(model.model.layers))
    cache.ssa2.poison_exact_far = poison
    use_basis = basis if arm.source == "latent" else None
    L = ids.shape[1]
    out = None
    for s in range(0, L, chunk):
        out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
        commit(cache.ssa2, use_basis)
    last = out.logits[:, -1].float()
    toks = []
    nxt = last.argmax(-1, keepdim=True)
    for _ in range(tokens_to_generate):
        t_ = int(nxt[0])
        toks.append(t_)
        if eos is not None and t_ == eos:
            break
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        commit(cache.ssa2, use_basis)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    del cache
    return toks, (last if return_logits else None)
