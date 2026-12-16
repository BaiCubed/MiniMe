"""Parametric & Hybrid Personalized GUI Baselines sharing `BasePersonalizedGUIAgent`.

Includes:
  - `MergedLoRAAgent`: Global/Merged C1 Task LoRA (`FingerTip Global LoRA` / `Merged LoRA` control).
  - `MergedLoRARAGAgent`: **CRITICAL WEEK-3 STOP-LOSS GATE COMPARATOR!** Combines C1 Merged Task LoRA
    with top-k RAG episode evidence on the identical 4B backbone.
  - `TAPPerPrefixAgent`: Shared C1 Task LoRA + ultra-compact per-user prefix (`TAP-PER` / `LPM`-style
    ~0.1-0.2 MB/user storage ablation for Table 4 & Section 6).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import time
from typing import Any, Sequence

from minime.agent.base import (
    AgentObservation,
    BasePersonalizedGUIAgent,
    PolicyBackend,
    PolicyRequest,
    estimate_text_tokens,
)
from minime.baselines.context_agents import HistoricalEpisodeRecord, RAGAgent, _format_base_prompt


class MergedLoRAAgent(BasePersonalizedGUIAgent):
    """Global C1 Shared LoRA baseline (`FingerTip Global LoRA` / `Merged LoRA` without per-user weights)."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        shared_adapter_id: str | None = "c1_shared_lora",
        constrained_decoding: bool = True,
        max_history_actions: int = 2,
    ) -> None:
        super().__init__(
            agent_name="MergedLoRA",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=0.0,
        )
        self.shared_adapter_id = shared_adapter_id
        self.max_history_actions = max_history_actions

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        hist = self._resolve_step_history(obs)
        prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section="",
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        return PolicyRequest(
            prompt=prompt,
            image=obs.image,
            screenshot_path=obs.screenshot_path,
            lora_adapter_id=self.shared_adapter_id,
            allow_ask_user=True,
            metadata={"memory_tokens": 0},
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class MergedLoRARAGAgent(RAGAgent):
    """Critical Week-3 Gate Comparator: `C1 Merged Task LoRA + Top-k RAG`."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        user_histories: dict[str, list[HistoricalEpisodeRecord]] | None = None,
        shared_adapter_id: str | None = "c1_shared_lora",
        top_k: int = 5,
        retrieval_mode: str = "bm25",
        embedding_model_name: str | None = None,
        constrained_decoding: bool = True,
        max_history_actions: int = 2,
    ) -> None:
        super().__init__(
            backbone_name=backbone_name,
            backend=backend,
            user_histories=user_histories,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
            embedding_model_name=embedding_model_name,
            lora_adapter_id=shared_adapter_id,
            agent_name="MergedLoRA+RAG",
            per_user_storage_mb=2.5,
            constrained_decoding=constrained_decoding,
            max_history_actions=max_history_actions,
        )


class TAPPerPrefixAgent(BasePersonalizedGUIAgent):
    """`TAP-PER` / `LPM`-style Storage Ablation: Shared C1 LoRA + Compact Per-User Prefix."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        shared_adapter_id: str | None = "c1_shared_lora",
        num_prefix_tokens: int = 32,
        hidden_size: int = 2560,
        user_prefixes: dict[str, str] | None = None,
        constrained_decoding: bool = True,
        max_history_actions: int = 2,
    ) -> None:
        storage_mb = round((num_prefix_tokens * hidden_size * 2) / (1024.0 * 1024.0), 4)
        super().__init__(
            agent_name="TAP-PER-Prefix",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=storage_mb,
        )
        self.shared_adapter_id = shared_adapter_id
        self.num_prefix_tokens = num_prefix_tokens
        self.hidden_size = hidden_size
        self.user_prefixes: dict[str, str] = dict(user_prefixes or {})
        self.max_history_actions = max_history_actions
        self._soft_prefix_tensors: dict[str, Any] = {}

    def register_user_prefix(self, user_id: str, distilled_prefix_text: str, soft_tensor: Any = None) -> None:
        self.user_prefixes[user_id] = distilled_prefix_text
        if soft_tensor is not None:
            self._soft_prefix_tensors[user_id] = soft_tensor

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        prefix_str = self.user_prefixes.get(obs.user_id, f"<user_prefix:{obs.user_id}>")
        mem_block = f"User Habit Prefix ({self.num_prefix_tokens} tokens): {prefix_str}"
        prefix_tokens = max(self.num_prefix_tokens, estimate_text_tokens(prefix_str))
        hist = self._resolve_step_history(obs)
        prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section=mem_block,
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        return PolicyRequest(
            prompt=prompt,
            image=obs.image,
            screenshot_path=obs.screenshot_path,
            lora_adapter_id=self.shared_adapter_id,
            allow_ask_user=True,
            metadata={
                "prefix_tokens": prefix_tokens,
                "per_user_storage_mb": self.per_user_storage_mb,
            },
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


def distill_tap_per_user_prefix(
    user_id: str,
    train_hist_episodes: Sequence[Any],
    num_prefix_tokens: int = 32,
    hidden_size: int = 2560,
    forbidden_episode_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Distill a strict `train_hist`-only compact user habit prefix (`<= num_prefix_tokens` tokens)
    for `TAPPerPrefixAgent` (`S3.3` / `S4.1` Row 4 storage-bottleneck baseline).
    """
    uid_str = str(user_id)
    forbidden = forbidden_episode_ids or set()
    app_counter: Counter[str] = Counter()
    cat_app_counter: dict[str, Counter[str]] = defaultdict(Counter)
    principles: list[str] = []

    for ep in train_hist_episodes:
        if isinstance(ep, dict):
            ep_uid = str(ep.get("user_id", uid_str))
            ep_id = str(ep.get("episode_id", ""))
            app = str(ep.get("app_name") or ep.get("app") or "").strip()
            cat = str(ep.get("preference_category") or ep.get("scenario") or "").strip()
            prins = list(ep.get("principle_statements") or [])
        else:
            ep_uid = str(getattr(ep, "user_id", uid_str))
            ep_id = str(getattr(ep, "episode_id", ""))
            app = str(getattr(ep, "app_name", "") or getattr(ep, "app", "")).strip()
            cat = str(getattr(ep, "preference_category", "") or getattr(ep, "scenario", "") or "").strip()
            prins = list(getattr(ep, "principle_statements", []) or [])

        if ep_uid != uid_str:
            continue
        if ep_id in forbidden:
            raise ValueError(
                f"CRITICAL TAP-PER LEAKAGE: Episode {ep_id!r} for user {uid_str!r} is in forbidden (val/test) split!"
            )
        if app:
            app_counter[app] += 1
            if cat:
                cat_app_counter[cat][app] += 1
        for p in prins:
            ps = str(p).strip()
            if ps and ps not in principles:
                principles.append(ps)

    top_apps = [a for a, _ in app_counter.most_common(5)]
    cat_pairs = [
        f"{cat}->{cnt.most_common(1)[0][0]}"
        for cat, cnt in sorted(cat_app_counter.items(), key=lambda kv: -sum(kv[1].values()))[:4]
        if cnt
    ]
    chunks: list[str] = []
    if top_apps:
        chunks.append("Apps=" + ",".join(top_apps))
    if cat_pairs:
        chunks.append("Prefs=" + ";".join(cat_pairs))
    if principles:
        chunks.append(principles[0])

    candidate = " | ".join(chunks).strip() or f"User {uid_str} default habit"
    while candidate and estimate_text_tokens(candidate) > num_prefix_tokens:
        candidate = candidate[:-2].rstrip(" |;,")
    if not candidate:
        candidate = top_apps[0][:8] if top_apps else f"U{uid_str}"

    tok_len = estimate_text_tokens(candidate)
    storage_mb = round((num_prefix_tokens * hidden_size * 2) / (1024.0 * 1024.0), 4)
    return {
        "user_id": uid_str,
        "prefix_text": candidate,
        "prefix_tokens_actual": tok_len,
        "num_prefix_tokens_budget": num_prefix_tokens,
        "soft_prefix_storage_mb": storage_mb,
    }
