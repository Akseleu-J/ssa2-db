"""YaRN context-extension math (Peng et al., arXiv:2309.00071) — P3 readiness.

Extends a donor rope (trained on window L) to a target window R = r * L by
per-dimension frequency rescaling with an NTK-by-parts ramp, plus the YaRN
attention-temperature sharpening:

    lam_d   = 2*pi / theta_d                      # wavelength of dim d
    w_d     = clamp((L/lam_d - alpha) / (beta - alpha), 0, 1)   # "cycles in L"
    h_d     = (1 - w_d)/r + w_d                   # 1/r for low-freq, 1 for high-freq
    theta'_d= h_d * theta_d
    t       = 0.1*ln(r) + 1                       # logits scaled by 1/t

High-frequency dimensions (short wavelength, many cycles inside L) keep their
original scale to preserve local token resolution; low-frequency dimensions
(coarse position) are interpolated by 1/r. alpha=1, beta=32 are the paper
defaults; both are exposed for sweeps.
"""

from __future__ import annotations

import math

import torch


def yarn_rescale(base_theta: float, head_dim: int, donor_len: int, target_len: int,
                 alpha: float = 1.0, beta: float = 32.0) -> tuple[torch.Tensor, float]:
    """Return (rescaled per-dim frequencies [hd/2], attention temperature t).

    The rescaled frequencies drop into any standard rope_cos_sin builder:
    freqs = outer(pos, yarn_freqs) replaces outer(pos, base_freqs), and the
    support-attention logits are divided by t.
    """
    if target_len <= donor_len:
        raise ValueError("target_len must exceed donor_len (r > 1)")
    r = target_len / donor_len
    inv_freq = base_theta ** (-torch.arange(0, head_dim, 2).float() / head_dim)  # theta_d
    lam = 2.0 * math.pi / inv_freq                                              # wavelength
    w = ((donor_len / lam - alpha) / (beta - alpha)).clamp(0.0, 1.0)             # cycles in L
    h = (1.0 - w) / r + w
    t = 0.1 * math.log(r) + 1.0
    return h * inv_freq, t
