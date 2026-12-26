"""SSA2-DB MVP: subquadratic sparse attention with dynamic information-saturated banks.

Local window + 4:1 CSA compression + saturation-closed banks + two-level
routing (bank centroids, then second-cumulant block scoring), exact softmax on
the selected support. Prefill-only in this MVP; see docs/SSA2-DB_MVP.md.
"""

from .config import DBConfig, full_preset
from .compressor import CSACompressor, SoftmaxCompressor
from .banks import BankTable, DynamicBankManager
from .yarn import yarn_rescale
from .routers import BankRouter, IndexerBankRouter, QuestBoundRouter, SeerBankRouter, SSARouter, TriadicBankRouter
from .attention import SSA2DBLayerModules, ssa2_sparse_attention
from .decode import DecodeEngine, DecodeLayerState, ssa2_decode_step
from .probe import TeacherRoutingProbe, bank_overlap, routing_ce_loss
from .qwen_patch import (
    convert_qwen_to_ssa2db,
    load_trainable_state_dict,
    trainable_parameters,
    trainable_state_dict,
)

__all__ = [
    "DBConfig",
    "full_preset",
    "CSACompressor",
    "SoftmaxCompressor",
    "BankTable",
    "DynamicBankManager",
    "BankRouter",
    "IndexerBankRouter",
    "QuestBoundRouter",
    "SeerBankRouter",
    "yarn_rescale",
    "TriadicBankRouter",
    "SSARouter",
    "SSA2DBLayerModules",
    "ssa2_sparse_attention",
    "DecodeEngine",
    "DecodeLayerState",
    "ssa2_decode_step",
    "TeacherRoutingProbe",
    "routing_ce_loss",
    "bank_overlap",
    "convert_qwen_to_ssa2db",
    "load_trainable_state_dict",
    "trainable_parameters",
    "trainable_state_dict",
]
