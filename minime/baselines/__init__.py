"""`minime.baselines`: Unified Registry of All Gate & Main Personalized GUI Baselines."""

from __future__ import annotations

from typing import Any

from minime.agent.base import BasePersonalizedGUIAgent
from minime.agent.minime_agent import MiniMeAgent
from minime.baselines.context_agents import (
    FullHistoryAgent,
    HIMAgent,
    HistoricalEpisodeRecord,
    LLMProfileAgent,
    RAGAgent,
    ZeroMemAgent,
)
from minime.baselines.parametric_agents import (
    MergedLoRAAgent,
    MergedLoRARAGAgent,
    TAPPerPrefixAgent,
    distill_tap_per_user_prefix,
)
from minime.baselines.stage3_published import (
    AWMAgent,
    FingerTipOrigAgent,
    FingerTipOrigTrainer,
    IFRAgent,
    IFRQueryRewriterTrainer,
    InquireMobileBaseline,
    LPMAgent,
    LPMSoftPromptBackend,
    LPMTrainer,
    MobileAgentEAgent,
    PUBLISHED_BASELINE_SPECS,
    TIPOAgent,
    TIPODPOConfig,
    TIPOTrainer,
    VeriOSBaseline,
    build_tipo_persona_summary,
    build_user_latent_memory_bank,
    verify_baseline_reproduction_floor,
)

BASELINE_REGISTRY: dict[str, type[BasePersonalizedGUIAgent]] = {
    "zeromem": ZeroMemAgent,
    "full_history": FullHistoryAgent,
    "rag": RAGAgent,
    "llm_profile": LLMProfileAgent,
    "him_agent": HIMAgent,
    "merged_lora": MergedLoRAAgent,
    "merged_lora_rag": MergedLoRARAGAgent,
    "tap_per_prefix": TAPPerPrefixAgent,
    "fingertip_orig": FingerTipOrigAgent,
    "tipo": TIPOAgent,
    "mobile_agent_e": MobileAgentEAgent,
    "awm": AWMAgent,
    "ifr_agent": IFRAgent,
    "lpm": LPMAgent,
    "minime": MiniMeAgent,
}


def build_baseline_agent(name: str, **kwargs: Any) -> BasePersonalizedGUIAgent:
    """Instantiate any registered baseline or `MiniMeAgent` by canonical key."""
    key = name.strip().lower().replace("-", "_").replace("+", "_")
    if key not in BASELINE_REGISTRY:
        raise KeyError(
            f"Unknown agent {name!r} (normalized={key!r}); valid choices: {sorted(BASELINE_REGISTRY.keys())}"
        )
    return BASELINE_REGISTRY[key](**kwargs)


__all__ = [
    "AWMAgent",
    "BASELINE_REGISTRY",
    "FingerTipOrigAgent",
    "FingerTipOrigTrainer",
    "FullHistoryAgent",
    "HIMAgent",
    "HistoricalEpisodeRecord",
    "IFRAgent",
    "IFRQueryRewriterTrainer",
    "InquireMobileBaseline",
    "LLMProfileAgent",
    "LPMAgent",
    "LPMSoftPromptBackend",
    "LPMTrainer",
    "MergedLoRAAgent",
    "MergedLoRARAGAgent",
    "MobileAgentEAgent",
    "PUBLISHED_BASELINE_SPECS",
    "RAGAgent",
    "TAPPerPrefixAgent",
    "TIPOAgent",
    "TIPODPOConfig",
    "TIPOTrainer",
    "VeriOSBaseline",
    "ZeroMemAgent",
    "build_baseline_agent",
    "build_tipo_persona_summary",
    "build_user_latent_memory_bank",
    "distill_tap_per_user_prefix",
    "verify_baseline_reproduction_floor",
]
