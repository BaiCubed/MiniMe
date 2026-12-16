"""`minime.relabel`: C2 Hindsight Personalization Relabeling & C4 Explicit Fact Slot Store."""

from minime.relabel.fact_slots import (
    MAX_DEFAULT_SLOT_TOKENS,
    FactSlot,
    FactSlotStore,
    build_fact_store_from_relabeled_episodes,
    select_c4_top_k_on_val,
)
from minime.relabel.hindsight import (
    HindsightRelabelRunner,
    RawUserEpisode,
    RelabeledEpisode,
    SlotLeakageVerifier,
    VLLMTeacherClient,
)
from minime.relabel.prompts import (
    CROSS_EPISODE_PRINCIPLE_PROMPT,
    FACT_SLOT_EXTRACTION_PROMPT,
    SLOT_LEAKAGE_VERIFICATION_PROMPT,
    VAGUE_AND_EXPLICIT_RELABEL_SYSTEM_PROMPT,
    VAGUE_AND_EXPLICIT_RELABEL_USER_TEMPLATE,
)

__all__ = [
    "CROSS_EPISODE_PRINCIPLE_PROMPT",
    "FACT_SLOT_EXTRACTION_PROMPT",
    "FactSlot",
    "FactSlotStore",
    "HindsightRelabelRunner",
    "MAX_DEFAULT_SLOT_TOKENS",
    "RawUserEpisode",
    "RelabeledEpisode",
    "SLOT_LEAKAGE_VERIFICATION_PROMPT",
    "SlotLeakageVerifier",
    "VAGUE_AND_EXPLICIT_RELABEL_SYSTEM_PROMPT",
    "VAGUE_AND_EXPLICIT_RELABEL_USER_TEMPLATE",
    "VLLMTeacherClient",
    "build_fact_store_from_relabeled_episodes",
    "select_c4_top_k_on_val",
]
