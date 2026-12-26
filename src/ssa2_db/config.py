"""Configuration for the SSA2-DB MVP (dynamic information-saturated banks).

Sizes are in compressed tokens unless stated otherwise; one compressed token
covers ``csa_stride`` raw tokens. Every field is validated strictly at
construction (positive integers, structural invariants, finite scalars).
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DBConfig:
    # --- local window (raw tokens) ---
    local_window: int = 128          # W: exact local context per query block
    query_block: int = 64            # Bq: queries sharing one routing decision
    # --- CSA compressor ---
    csa_stride: int = 4              # raw tokens per compressed token
    # --- dynamic banks (saturation lifecycle) ---
    bank_micro: int = 32             # compressed tokens per micro-chunk (128 raw)
    bank_min_micros: int = 2         # similarity closing needs at least this much
    bank_cap_micros: int = 16        # hard cap: 512 compressed = 2048 raw tokens
    sat_sim_threshold: float = 0.5   # close when cos(chunk, centroid) < threshold
    # --- two-level routing ---
    top_banks: int = 4               # level 1: banks per query block
    ssa_block_size: int = 128        # BC: compressed tokens per selectable block
    ssa_top_blocks: int = 4          # kappa: blocks per query block
    beta: float = 2.0                # second-cumulant weight; fixed in the MVP
    bank_score: str = "centroid"     # level-1 ranking: "centroid" | "triadic" | "indexer" | "seer" | "quest"
    bank_close: str = "cos"          # bank closure signal: "cos" | "info_var" (GDN3 B1 state-variation proxy)
    info_var_threshold: float = 0.5  # close when RMS-variation of the bank centroid exceeds this
    hola_w: int = 0                  # HOLA stock: extra raw-KV support slots for top-w surprising tokens (0=off)
    ccq: bool = False                # CCQ query correction before level-1 scoring (GDN3 C1, math backend)
    csa_gate: bool = False           # per-token importance gate inside CSA windows
    csa_mode: str = "avg"            # "avg" (stride pooling) | "softmax2" (V4 CSA two-sided overlapped, Eqs 9-12)
    archive_share: int = 1           # every k layers share one bank archive (CLA-style donor share; 1 = off)
    ln_m_bias: bool = False          # +ln(csa_stride) bias on compressed slots (F9: correct 4x underweighting)
    attn_sink: bool = False          # learnable attention-sink logit in the support softmax (V4 Eq 27)
    middle_window: int = 0           # raw middle tier: contiguous raw block right before the window (0 = off; Phase 2, audit F4 recency hole)
    raw_read_blocks: int = 0         # top-r router-selected ssa blocks also read as RAW K/V ("compress for routing, read raw"; 0 = off). On top of their compressed slots unless dedup_raw=True, which makes it a replacement
    sink_tokens: int = 0             # raw K/V of absolute positions 0..S-1 pinned into every query block's support at TRUE positions (the frozen model's own attention sink, StreamingLLM); masked where the window/middle tier already hold them (0 = off)
    strict_select: bool = True       # read only router-KEPT level-2 blocks (False = legacy: argsort padding with non-kept blocks was read too; audit-2)
    dedup_raw: bool = False          # no token counted twice: drop compressed slots whose raw tokens are also in the raw support (window, middle, sink, raw-read blocks) and raw-read/HOLA tokens already held raw elsewhere
    # --- numerics ---
    collect_stats: bool = False      # per-call bank stats; forces a device sync
    routing_supervision: bool = False  # stash gradful routing scores for the teacher-probe loss
    route_loss_type: str = "soft_ce"   # "soft_ce" | "hard_bce" | "mse" (SeerAttention canon)
    route_pl_weight: float = 0.0       # Plackett-Luce listwise term weight (MLI; 0 = off)
    attention_backend: str = "math"    # "math" (torch reference) | "triton" (fused kernel)

    def __post_init__(self) -> None:
        ints = ("local_window", "query_block", "csa_stride", "bank_micro",
                "bank_min_micros", "bank_cap_micros", "top_banks",
                "ssa_block_size", "ssa_top_blocks")
        for name in ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.local_window < self.query_block:
            raise ValueError("local_window must cover query_block")
        if self.bank_capacity % self.ssa_block_size:
            raise ValueError("bank capacity must be a multiple of ssa_block_size")
        if self.top_banks * (self.bank_capacity // self.ssa_block_size) < self.ssa_top_blocks:
            raise ValueError("ssa_top_blocks exceeds the block budget of selected banks")
        if isinstance(self.sat_sim_threshold, bool) or not isinstance(self.sat_sim_threshold, (int, float)) \
                or not 0.0 < float(self.sat_sim_threshold) <= 1.0:
            raise ValueError("sat_sim_threshold must lie in (0, 1]")
        if isinstance(self.beta, bool) or not isinstance(self.beta, (int, float)) \
                or not math.isfinite(float(self.beta)) or float(self.beta) < 0:
            raise ValueError("beta must be a finite nonnegative number")
        if self.route_loss_type not in ("soft_ce", "hard_bce", "mse"):
            raise ValueError("route_loss_type must be 'soft_ce', 'hard_bce' or 'mse'")
        if isinstance(self.route_pl_weight, bool) or not isinstance(self.route_pl_weight, (int, float))                 or not math.isfinite(float(self.route_pl_weight)) or float(self.route_pl_weight) < 0:
            raise ValueError("route_pl_weight must be a finite nonnegative number")
        if self.attention_backend not in ("math", "triton"):
            raise ValueError("attention_backend must be 'math' or 'triton'")
        if self.bank_score not in ("centroid", "triadic", "indexer", "seer", "quest"):
            raise ValueError("bank_score must be 'centroid', 'triadic', 'indexer', 'seer' or 'quest'")
        if self.bank_close not in ("cos", "info_var"):
            raise ValueError("bank_close must be 'cos' or 'info_var'")
        if isinstance(self.info_var_threshold, bool) or not isinstance(self.info_var_threshold, (int, float))                 or not math.isfinite(float(self.info_var_threshold)) or float(self.info_var_threshold) <= 0:
            raise ValueError("info_var_threshold must be a finite positive number")
        if isinstance(self.hola_w, bool) or not isinstance(self.hola_w, int) or self.hola_w < 0:
            raise ValueError("hola_w must be a nonnegative integer")
        if not isinstance(self.ccq, bool):
            raise ValueError("ccq must be a boolean")
        if isinstance(self.archive_share, bool) or not isinstance(self.archive_share, int) or self.archive_share <= 0:
            raise ValueError("archive_share must be a positive integer")
        if not isinstance(self.ln_m_bias, bool):
            raise ValueError("ln_m_bias must be a boolean")
        if isinstance(self.middle_window, bool) or not isinstance(self.middle_window, int) or self.middle_window < 0:
            raise ValueError("middle_window must be a nonnegative integer")
        if isinstance(self.raw_read_blocks, bool) or not isinstance(self.raw_read_blocks, int) or self.raw_read_blocks < 0:
            raise ValueError("raw_read_blocks must be a nonnegative integer")
        if isinstance(self.sink_tokens, bool) or not isinstance(self.sink_tokens, int) or self.sink_tokens < 0:
            raise ValueError("sink_tokens must be a nonnegative integer")
        if not isinstance(self.strict_select, bool):
            raise ValueError("strict_select must be a boolean")
        if not isinstance(self.dedup_raw, bool):
            raise ValueError("dedup_raw must be a boolean")
        if self.csa_mode not in ("avg", "softmax2"):
            raise ValueError("csa_mode must be 'avg' or 'softmax2'")
        if not isinstance(self.csa_gate, bool):
            raise ValueError("csa_gate must be a boolean")

    @property
    def bank_capacity(self) -> int:
        return self.bank_cap_micros * self.bank_micro

    @property
    def min_bank_size(self) -> int:
        return self.bank_min_micros * self.bank_micro

def full_preset() -> DBConfig:
    """Полная архитектура SSA2-DB: все подтверждённые и помечанные методы.

    Включено (подтверждено экспериментами):
    - csa_mode=softmax2 : V4 двусторонняя перекрывающаяся компрессия (-20%..-22%, db14/db19)
    - hola_w=32         : сток точных raw-KV токенов (-1.1%, db15-v4)
    - attn_sink         : attention-sink (V4 Eq 27, init 0 — db14 показал самоубийственность -20)
    - ccq               : коррекция запроса ковариацией архива (GDN3 C1, identity при init)
    - soft_ce + PL      : supervision массой учителя + listwise-член (MLI канон)

    Опции-флаги (реализованы, выбор конфигурацией):
    - bank_score: centroid | triadic | indexer | seer | quest
    - bank_close: cos | info_var
    - route_loss_type: soft_ce | hard_bce | mse

    Экспериментальный блок:
    - archive_share=2   : донор-шаринг архивов (CLA-style; Jaccard селекций 0.769)

    Вне пресета (математическое ядро специфицировано, код не включён):
    - bank hierarchy (binary-carry promotion, B2 кита) — текущие закрытые банки
      эквивалентны одному уровню; включение после валидации.
    """
    return DBConfig(
        local_window=128, query_block=64, csa_stride=4,
        bank_micro=32, bank_min_micros=2, bank_cap_micros=16,
        sat_sim_threshold=0.5,
        top_banks=4, ssa_block_size=128, ssa_top_blocks=4, beta=2.0,
        bank_score="centroid", bank_close="cos", info_var_threshold=0.5,
        csa_mode="softmax2", csa_gate=False,
        archive_share=2, hola_w=32, ccq=True, attn_sink=True,
        routing_supervision=True, route_loss_type="soft_ce", route_pl_weight=0.5,
        collect_stats=False, attention_backend="math",
    )
