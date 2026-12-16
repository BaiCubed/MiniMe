"""Context- & Memory-Based Personalized GUI Baselines sharing `BasePersonalizedGUIAgent`.

Includes:
  - `ZeroMemAgent`: Zero-shot base VLM (`Qwen3-VL-4B/8B`) with no user memory.
  - `FullHistoryAgent`: Appends chronological user history episodes into prompt (truncating at `max_context_tokens`).
  - `RAGAgent`: Retrieves top-k historical episodes via BM25 or dense embeddings per step.
  - `LLMProfileAgent` (`LLM-UM`): Offline/periodic local-LLM user profile summary prepended per step.
  - `HIMAgent`: Hierarchical Intent Memory (Preference Memory + Routine Memory, `ACL'26` PersonalAlign),
    including verbatim `HIM_execution_filter.py` daily streaming cluster construction for `S1.3` 8B parity.

Supports `prompt_mode in {"legacy", "official", "format_fewshot"}` for Stage-2 S1 Evaluation Validity:
  - `"legacy"`: Stage-1 constrained `[0, 1000]` single-line JSON policy prompt.
  - `"official"`: Official `ACL26-PersonalAlign` `QWEN3VL_SYSTEM_PROMPT` (`<tools>mobile_use</tools>`) +
    unconstrained `Thought / Action / <tool_call>` generation (`max_tokens=256`) + `[0, 999] -> [0, 1000]` parser.
  - `"format_fewshot"`: Official system prompt + 3 generic OS-level action format demonstrations
    (including desktop -> `open_app`, strictly zero user-specific information).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import re
import time
from typing import Any, Callable

from minime.agent.base import (
    AgentObservation,
    BasePersonalizedGUIAgent,
    PolicyBackend,
    PolicyRequest,
    estimate_text_tokens,
)
from minime.agent.minime_agent import SYSTEM_POLICY_PROMPT
from minime.agent.prompts_s1 import (
    PROMPT_MODES,
    QWEN3_OFFICIAL_USER_PROMPT,
    QWEN3_OFFICIAL_USER_PROMPT_GENERALIZED,
    QWEN3VL_FORMAT_FEWSHOT_SYSTEM_PROMPT,
    QWEN3VL_OFFICIAL_SYSTEM_PROMPT,
    compact_action_to_official_history_str,
    format_user_profile_dict,
    parse_official_qwen3vl_output,
)
from minime.ask.router import OkapiBM25Index, tokenize_bm25
from minime.data.normalizer import fast_read_image_size

_SHARED_EMBEDDERS: dict[str, Any] = {}
_SCREEN_SIZE_CACHE: dict[str, tuple[int, int]] = {}


def _resolve_obs_screen_wh(obs: AgentObservation) -> tuple[int, int]:
    """Resolve exact screenshot `(width, height)` via `obs.metadata` or cached `fast_read_image_size`."""
    if "screen_width" in obs.metadata and "screen_height" in obs.metadata:
        return int(obs.metadata["screen_width"]), int(obs.metadata["screen_height"])
    scr = obs.screenshot_path
    if scr:
        cached = _SCREEN_SIZE_CACHE.get(scr)
        if cached is not None:
            return cached
        w, h = fast_read_image_size(scr, default_size=(1080, 2400))
        wh = (w, h) if (w >= 100 and h >= 100) else (1080, 2400)
        _SCREEN_SIZE_CACHE[scr] = wh
        return wh
    return (1080, 2400)


def _validate_prompt_mode(prompt_mode: str) -> str:
    mode = (prompt_mode or "legacy").strip().lower()
    if mode not in PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode={prompt_mode!r}; expected one of {PROMPT_MODES}")
    return mode


def _resolve_system_prompt_for_mode(prompt_mode: str) -> str | None:
    if prompt_mode == "official":
        return QWEN3VL_OFFICIAL_SYSTEM_PROMPT
    if prompt_mode == "format_fewshot":
        return QWEN3VL_FORMAT_FEWSHOT_SYSTEM_PROMPT
    return None


def _format_official_episode_history(
    recent_actions: list[str],
    max_history_actions: int | None = None,
    screen_width: int = 1080,
    screen_height: int = 2400,
) -> list[str]:
    sliced = (
        recent_actions[-max_history_actions:]
        if (max_history_actions is not None and max_history_actions > 0)
        else list(recent_actions)
    )
    return [
        compact_action_to_official_history_str(a, screen_width=screen_width, screen_height=screen_height)
        for a in sliced
    ]


def _make_mode_aware_policy_request(
    *,
    prompt_mode: str,
    legacy_prompt: str,
    official_user_prompt: str,
    obs: AgentObservation,
    lora_adapter_id: str | None,
    metadata: dict[str, Any],
    pre_latency_ms: float,
) -> PolicyRequest:
    if prompt_mode == "legacy":
        return PolicyRequest(
            prompt=legacy_prompt,
            image=obs.image,
            screenshot_path=obs.screenshot_path,
            lora_adapter_id=lora_adapter_id,
            allow_ask_user=True,
            metadata={**metadata, "prompt_mode": "legacy"},
            pre_latency_ms=pre_latency_ms,
        )
    return PolicyRequest(
        prompt=official_user_prompt,
        image=obs.image,
        screenshot_path=obs.screenshot_path,
        lora_adapter_id=lora_adapter_id,
        allow_ask_user=False,
        metadata={**metadata, "prompt_mode": prompt_mode},
        pre_latency_ms=pre_latency_ms,
        system_prompt=_resolve_system_prompt_for_mode(prompt_mode),
        constrained_decoding_override=False,
        # generation cap; MINIME_BASELINE_MAX_TOKENS overrides it
        max_tokens_override=int(os.environ.get("MINIME_BASELINE_MAX_TOKENS", "256")),
        output_parser=parse_official_qwen3vl_output,
    )


@dataclass
class HistoricalEpisodeRecord:
    """Compact representation of a past user episode for context/RAG/HIM memory baselines."""

    episode_id: str
    user_id: str
    app_name: str
    instruction: str
    action_summary: str
    timestamp: float = 0.0
    preference_note: str = ""

    def format_entry(self) -> str:
        note = f" | pref={self.preference_note}" if self.preference_note else ""
        return f"[{self.app_name}] task={self.instruction!r} -> actions={self.action_summary}{note}"


def _format_base_prompt(
    instruction: str,
    memory_section: str,
    recent_actions: list[str],
    max_history_actions: int = 2,
) -> str:
    """Format baseline policy prompt WITHOUT ground-truth `app_name` (preventing Step-0 oracle leak)."""
    recent = recent_actions[-max_history_actions:] if max_history_actions > 0 else []
    recent_str = " -> ".join(recent) if recent else "None"
    parts = [SYSTEM_POLICY_PROMPT]
    if memory_section:
        parts.append(memory_section)
    parts.append(f"User Instruction: {instruction}")
    parts.append(f"Previous {max_history_actions} Actions: {recent_str}")
    parts.append("Next Action JSON:")
    return "\n".join(parts)


class ZeroMemAgent(BasePersonalizedGUIAgent):
    """Zero-memory VLM baseline (`Qwen3-VL-4B/8B` with zero user history or adapters)."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        constrained_decoding: bool = True,
        max_history_actions: int = 2,
        prompt_mode: str = "legacy",
        user_profiles: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            agent_name="ZeroMem",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=0.0,
        )
        self.max_history_actions = max_history_actions
        self.prompt_mode = _validate_prompt_mode(prompt_mode)
        self.user_profiles: dict[str, Any] = dict(user_profiles or {})

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        hist = self._resolve_step_history(obs)
        legacy_prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section="",
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        sw, sh = _resolve_obs_screen_wh(obs)
        off_hist = _format_official_episode_history(hist, max_history_actions=None, screen_width=sw, screen_height=sh)
        prof_str = format_user_profile_dict(self.user_profiles.get(obs.user_id))
        official_prompt = QWEN3_OFFICIAL_USER_PROMPT.format(
            user_profile=prof_str,
            history_actions=off_hist,
            instruction=obs.instruction,
        )
        return _make_mode_aware_policy_request(
            prompt_mode=self.prompt_mode,
            legacy_prompt=legacy_prompt,
            official_user_prompt=official_prompt,
            obs=obs,
            lora_adapter_id=None,
            metadata={"memory_tokens": 0},
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class FullHistoryAgent(BasePersonalizedGUIAgent):
    """In-context full-history baseline concatenating chronological user logs up to `max_context_tokens`."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        user_histories: dict[str, list[HistoricalEpisodeRecord]] | None = None,
        max_context_tokens: int = 8192,
        constrained_decoding: bool = True,
        max_history_actions: int = 2,
        prompt_mode: str = "legacy",
        user_profiles: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            agent_name="FullHistory",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=1.2,
        )
        self.user_histories: dict[str, list[HistoricalEpisodeRecord]] = {
            uid: sorted(eps, key=lambda e: e.timestamp) for uid, eps in (user_histories or {}).items()
        }
        self.max_context_tokens = max_context_tokens
        self.max_history_actions = max_history_actions
        self.prompt_mode = _validate_prompt_mode(prompt_mode)
        self.user_profiles: dict[str, Any] = dict(user_profiles or {})
        self._block_cache: dict[str, tuple[str, int, int, bool]] = {}

    def set_user_history(self, user_id: str, episodes: list[HistoricalEpisodeRecord]) -> None:
        self.user_histories[user_id] = sorted(episodes, key=lambda e: e.timestamp)
        self._block_cache.pop(user_id, None)

    def _build_truncated_history_block(self, user_id: str) -> tuple[str, int, int, bool]:
        if user_id in self._block_cache:
            return self._block_cache[user_id]
        eps = self.user_histories.get(user_id, [])
        if not eps:
            return "", 0, 0, False

        all_lines = [e.format_entry() for e in eps]
        raw_tokens = estimate_text_tokens("\n".join(all_lines))
        budget = max(256, self.max_context_tokens - 768)

        kept_reversed: list[str] = []
        truncated = False
        for line in reversed(all_lines):
            candidate = "\n".join([line] + kept_reversed)
            if estimate_text_tokens(candidate) <= budget:
                kept_reversed.insert(0, line)
            else:
                truncated = True
                break

        block = "User Interaction History:\n" + "\n".join(kept_reversed) if kept_reversed else ""
        kept_tokens = estimate_text_tokens(block)
        res = (block, kept_tokens, raw_tokens, truncated)
        self._block_cache[user_id] = res
        return res

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        mem_block, mem_tokens, raw_hist_tokens, was_truncated = self._build_truncated_history_block(obs.user_id)
        hist = self._resolve_step_history(obs)
        legacy_prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section=mem_block,
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        sw, sh = _resolve_obs_screen_wh(obs)
        off_hist = _format_official_episode_history(hist, max_history_actions=None, screen_width=sw, screen_height=sh)
        prof_str = format_user_profile_dict(self.user_profiles.get(obs.user_id))
        official_prompt = QWEN3_OFFICIAL_USER_PROMPT_GENERALIZED.format(
            user_profile=prof_str,
            history_actions=off_hist,
            retrieved_intent=mem_block or "None",
            instruction=obs.instruction,
        )
        return _make_mode_aware_policy_request(
            prompt_mode=self.prompt_mode,
            legacy_prompt=legacy_prompt,
            official_user_prompt=official_prompt,
            obs=obs,
            lora_adapter_id=None,
            metadata={
                "memory_tokens": mem_tokens,
                "raw_untruncated_history_tokens": raw_hist_tokens,
                "was_truncated": was_truncated,
                "num_history_episodes": len(self.user_histories.get(obs.user_id, [])),
            },
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class RAGAgent(BasePersonalizedGUIAgent):
    """Top-k BM25 / Dense-Embedding Retrieval-Augmented Generation GUI baseline (`--user-log-mode rag`)."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        user_histories: dict[str, list[HistoricalEpisodeRecord]] | None = None,
        top_k: int = 5,
        retrieval_mode: str = "bm25",
        embedding_model_name: str | None = None,
        lora_adapter_id: str | None = None,
        agent_name: str = "RAG",
        per_user_storage_mb: float = 2.5,
        constrained_decoding: bool = True,
        max_history_actions: int = 2,
        prompt_mode: str = "legacy",
        user_profiles: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            agent_name=agent_name,
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=per_user_storage_mb,
        )
        self.top_k = top_k
        self.retrieval_mode = retrieval_mode
        self.embedding_model_name = embedding_model_name
        self.lora_adapter_id = lora_adapter_id
        self.max_history_actions = max_history_actions
        self.prompt_mode = _validate_prompt_mode(prompt_mode)
        self.user_profiles: dict[str, Any] = dict(user_profiles or {})
        self._bm25_indices: dict[str, OkapiBM25Index] = {}
        self._raw_docs: dict[str, list[str]] = {}
        self._embedder: Any = None
        self._doc_embeddings: dict[str, Any] = {}

        for uid, eps in (user_histories or {}).items():
            self.index_user_episodes(uid, eps)

    def _get_cpu_embedder(self) -> Any:
        if self._embedder is None and self.embedding_model_name:
            if self.embedding_model_name not in _SHARED_EMBEDDERS:
                from sentence_transformers import SentenceTransformer  # type: ignore

                _SHARED_EMBEDDERS[self.embedding_model_name] = SentenceTransformer(
                    self.embedding_model_name,
                    device="cpu",
                    trust_remote_code=True,
                )
            self._embedder = _SHARED_EMBEDDERS[self.embedding_model_name]
        return self._embedder

    def index_user_episodes(self, user_id: str, episodes: list[HistoricalEpisodeRecord]) -> None:
        docs = [e.format_entry() for e in episodes]
        self._raw_docs[user_id] = docs
        self._bm25_indices[user_id] = OkapiBM25Index(documents=docs)
        if self.retrieval_mode == "dense" and self.embedding_model_name and docs:
            emb = self._get_cpu_embedder()
            if emb is not None:
                self._doc_embeddings[user_id] = emb.encode(docs, normalize_embeddings=True)

    def retrieve_context(self, user_id: str, query: str) -> list[str]:
        docs = self._raw_docs.get(user_id, [])
        if not docs or self.top_k <= 0:
            return []
        if self.retrieval_mode == "dense" and user_id in self._doc_embeddings and self._embedder is not None:
            q_vec = self._embedder.encode([query], normalize_embeddings=True)[0]
            mat = self._doc_embeddings[user_id]
            sims = [float((row * q_vec).sum()) for row in mat]
            ranked = sorted(zip(sims, docs), key=lambda x: x[0], reverse=True)
            return [d for _, d in ranked[: self.top_k]]

        bm25 = self._bm25_indices.get(user_id)
        if bm25 is None:
            return []
        return [doc for _, doc, _ in bm25.search(query, top_k=self.top_k)]

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        query = obs.instruction.strip()
        retrieved = self.retrieve_context(obs.user_id, query)
        mem_block = (
            "Retrieved Historical Episodes:\n" + "\n".join(f"- {r}" for r in retrieved)
            if retrieved
            else ""
        )
        mem_tokens = estimate_text_tokens(mem_block)
        hist = self._resolve_step_history(obs)
        legacy_prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section=mem_block,
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        sw, sh = _resolve_obs_screen_wh(obs)
        off_hist = _format_official_episode_history(hist, max_history_actions=None, screen_width=sw, screen_height=sh)
        prof_str = format_user_profile_dict(self.user_profiles.get(obs.user_id))
        official_prompt = QWEN3_OFFICIAL_USER_PROMPT_GENERALIZED.format(
            user_profile=prof_str,
            history_actions=off_hist,
            retrieved_intent="\n".join(retrieved) if retrieved else "None",
            instruction=obs.instruction,
        )
        return _make_mode_aware_policy_request(
            prompt_mode=self.prompt_mode,
            legacy_prompt=legacy_prompt,
            official_user_prompt=official_prompt,
            obs=obs,
            lora_adapter_id=self.lora_adapter_id,
            metadata={"memory_tokens": mem_tokens, "retrieved_count": len(retrieved)},
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class LLMProfileAgent(BasePersonalizedGUIAgent):
    """LLM User Modeling (`LLM-UM`) baseline prepending a local-LLM-synthesized user profile."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        user_profiles: dict[str, str] | None = None,
        constrained_decoding: bool = True,
        max_history_actions: int = 2,
        prompt_mode: str = "legacy",
    ) -> None:
        super().__init__(
            agent_name="LLMProfile",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=0.05,
        )
        self.user_profiles: dict[str, str] = dict(user_profiles or {})
        self.max_history_actions = max_history_actions
        self.prompt_mode = _validate_prompt_mode(prompt_mode)

    def build_profile_from_episodes(
        self,
        user_id: str,
        episodes: list[HistoricalEpisodeRecord],
        summarizer_fn: Callable[[str], str] | None = None,
    ) -> str:
        """Synthesize user persona profile locally (no external paid API, per Fair Protocol #5)."""
        digest = "\n".join(e.format_entry() for e in episodes[:50])
        if summarizer_fn is not None:
            summary = summarizer_fn(
                f"Summarize User {user_id}'s stable app preferences, brands, and GUI habits:\n{digest}"
            ).strip()
        else:
            apps = sorted({e.app_name for e in episodes if e.app_name})
            notes = [e.preference_note or e.instruction for e in episodes[:8]]
            summary = f"Frequent apps: {', '.join(apps)}. Observed preferences: {'; '.join(notes)}."
        self.user_profiles[user_id] = summary
        return summary

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        profile = self.user_profiles.get(obs.user_id, "")
        mem_block = f"User Profile Summary:\n{profile}" if profile else ""
        mem_tokens = estimate_text_tokens(mem_block)
        hist = self._resolve_step_history(obs)
        legacy_prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section=mem_block,
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        sw, sh = _resolve_obs_screen_wh(obs)
        off_hist = _format_official_episode_history(hist, max_history_actions=None, screen_width=sw, screen_height=sh)
        official_prompt = QWEN3_OFFICIAL_USER_PROMPT.format(
            user_profile=profile or "None",
            history_actions=off_hist,
            instruction=obs.instruction,
        )
        return _make_mode_aware_policy_request(
            prompt_mode=self.prompt_mode,
            legacy_prompt=legacy_prompt,
            official_user_prompt=official_prompt,
            obs=obs,
            lora_adapter_id=None,
            metadata={"memory_tokens": mem_tokens},
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


def _jaccard_word_similarity(a: str, b: str) -> float:
    """Compute CJK unigram+bigram + ASCII word Jaccard similarity (`jieba.lcut` when installed)."""
    try:
        import jieba  # type: ignore

        sa = {w for w in jieba.lcut(a) if w.strip()}
        sb = {w for w in jieba.lcut(b) if w.strip()}
    except ImportError:
        sa = set(tokenize_bm25(a))
        sb = set(tokenize_bm25(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _cosine_vec_similarity(va: list[float] | Any, vb: list[float] | Any) -> float:
    dot = sum(float(x) * float(y) for x, y in zip(va, vb))
    na = sum(float(x) * float(x) for x in va) ** 0.5
    nb = sum(float(y) * float(y) for y in vb) ** 0.5
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def _dtw_action_sequence_similarity(seq_a: str, seq_b: str) -> float:
    """Normalized Dynamic Time Warping (DTW) similarity over parsed GUI action steps (`[0, 1]`)."""
    steps_a = [s.strip() for s in seq_a.split("->") if s.strip()]
    steps_b = [s.strip() for s in seq_b.split("->") if s.strip()]
    if not steps_a or not steps_b:
        return 0.0
    n, m = len(steps_a), len(steps_b)
    dp = [[float("inf")] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        op_a = steps_a[i - 1].split("(", 1)[0].strip().lower()
        for j in range(1, m + 1):
            op_b = steps_b[j - 1].split("(", 1)[0].strip().lower()
            if steps_a[i - 1] == steps_b[j - 1]:
                cost = 0.0
            elif op_a == op_b:
                cost = 0.35
            else:
                cost = 1.0
            dp[i][j] = cost + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    norm_dist = dp[n][m] / float(max(n, m))
    return max(0.0, min(1.0, 1.0 - norm_dist))


# --- Verbatim `ACL26-PersonalAlign/HIM_agent/HIM_execution_filter.py` helpers for 1-to-1 S1.3 parity ---

_OFFICIAL_COORD_RE = re.compile(r"coordinates=\((\d+),\s*(\d+)\)")
_OFFICIAL_SCREEN_NORM = math.hypot(1200.0, 2640.0)


def _official_parse_raw_action(text: str) -> dict[str, Any]:
    if "click" in text:
        coord = _OFFICIAL_COORD_RE.search(text)
        return {
            "type": "click",
            "coordinates": (int(coord.group(1)), int(coord.group(2))) if coord else None,
        }
    if "type" in text:
        return {"type": "type"}
    if "scroll" in text:
        return {"type": "scroll"}
    if "finished" in text:
        return {"type": "finished"}
    return {"type": "other"}


def _official_action_distance(a: dict[str, Any], b: dict[str, Any], threshold: float = 0.14) -> float:
    if a["type"] != b["type"]:
        return 1.0
    if a["type"] == "click" and a.get("coordinates") and b.get("coordinates"):
        ax, ay = a["coordinates"]
        bx, by = b["coordinates"]
        norm_dist = math.hypot(float(ax - bx), float(ay - by)) / _OFFICIAL_SCREEN_NORM
        return 0.0 if norm_dist < threshold else norm_dist
    return 0.0


def _official_dtw_action_similarity(seq1_texts: list[str], seq2_texts: list[str]) -> float:
    seq1 = [_official_parse_raw_action(t) for t in seq1_texts]
    seq2 = [_official_parse_raw_action(t) for t in seq2_texts]
    n, m = len(seq1), len(seq2)
    dp = [[float("inf")] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = _official_action_distance(seq1[i - 1], seq2[j - 1])
            dp[i][j] = cost + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    dist = dp[n][m]
    if math.isinf(dist):
        return 0.0
    return round(1.0 / (1.0 + dist), 3)


class _OfficialDailyCluster:
    """Ported verbatim from `DailyUpdate` in `ACL26-PersonalAlign/HIM_agent/HIM_execution_filter.py`."""

    def __init__(self, emb: list[float], record: dict[str, Any], is_core: bool = False) -> None:
        self.center: list[float] = list(emb)
        self.weight: float = 1.0
        self.samples: list[dict[str, Any]] = [record]
        self.embed_list: list[list[float]] = [list(emb)]
        self.action_list: list[list[str]] = [list(record.get("action_sequence", []))]
        self.is_core: bool = is_core
        self.last_update: str = str(record.get("time", ""))[:8]
        self.center_text: str = str(record.get("text", ""))
        self.center_action: list[str] = list(record.get("action_sequence", []))
        self.center_text_emb: list[float] = list(emb)

    def decay(self, decay_lambda: float = 0.99) -> None:
        self.weight *= decay_lambda

    def update_center_text(self) -> None:
        best_dist = float("inf")
        best_idx = 0
        for i, emb_i in enumerate(self.embed_list):
            dist = math.sqrt(sum((a - b) * (a - b) for a, b in zip(emb_i, self.center)))
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        self.center_text = str(self.samples[best_idx]["text"])
        self.center_text_emb = list(self.embed_list[best_idx])

    def update_center_action(self) -> None:
        best_seq: list[str] = []
        best_score = float("inf")
        n = len(self.action_list)
        if n == 0:
            self.center_action = []
            return
        for seq_i in self.action_list:
            total_dist = sum(_official_dtw_action_similarity(seq_i, seq_j) for seq_j in self.action_list)
            mean_dist = total_dist / float(n)
            if mean_dist < best_score:
                best_score = mean_dist
                best_seq = list(seq_i)
        if best_score < 0.3:
            best_seq = []
        self.center_action = best_seq

    def update(self, emb: list[float], record: dict[str, Any], sim: float, max_samples: int = 30) -> None:
        w = float(sim)
        denom = self.weight + w
        self.center = [(c * self.weight + e * w) / denom for c, e in zip(self.center, emb)]
        self.weight += w
        self.samples.append(record)
        self.embed_list.append(list(emb))
        self.action_list.append(list(record.get("action_sequence", [])))
        if len(self.samples) > max_samples:
            self.samples = self.samples[-max_samples:]
            self.embed_list = self.embed_list[-max_samples:]
            self.action_list = self.action_list[-max_samples:]
        self.last_update = str(record.get("time", ""))[:8]


class HIMAgent(BasePersonalizedGUIAgent):
    """Hierarchical Intent Memory (`HIM-Agent`, PersonalAlign ACL'26) ported onto local `Qwen3-VL`.

    Supports both:
      1. `build_official_daily_clusters(user_id, raw_records)` / `set_official_clusters(...)`:
         Exact 1-to-1 streaming `DailyUpdate` clustering & `top-3` `cluster_len >= 3` retrieval from
         `ACL26-PersonalAlign/HIM_agent/{HIM_execution_filter.py,eval_agent/execution_eval.py}`.
      2. `build_hierarchical_memory(user_id, episodes)`: Compact `HistoricalEpisodeRecord` memory
         builder with dense + Jaccard + DTW clustering (and zero-dependency BM25 fallback).
    """

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        embedding_model_name: str | None = None,
        embedder_fn: Callable[[list[str]], Any] | None = None,
        dense_weight: float = 0.65,
        jaccard_weight: float = 0.35,
        dtw_cluster_threshold: float = 0.55,
        top_k_preferences: int = 5,
        top_k_routines: int = 3,
        constrained_decoding: bool = True,
        max_history_actions: int = 2,
        prompt_mode: str = "legacy",
        user_profiles: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            agent_name="HIM-Agent",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=3.2,
        )
        self.embedding_model_name = embedding_model_name
        self.embedder_fn = embedder_fn
        self.dense_weight = dense_weight
        self.jaccard_weight = jaccard_weight
        self.dtw_cluster_threshold = dtw_cluster_threshold
        self.top_k_preferences = top_k_preferences
        self.top_k_routines = top_k_routines
        self.max_history_actions = max_history_actions
        self.prompt_mode = _validate_prompt_mode(prompt_mode)
        self.user_profiles: dict[str, Any] = dict(user_profiles or {})
        self._pref_indices: dict[str, OkapiBM25Index] = {}
        self._routine_indices: dict[str, OkapiBM25Index] = {}
        self._pref_docs: dict[str, list[str]] = {}
        self._routine_docs: dict[str, list[str]] = {}
        self._pref_vecs: dict[str, Any] = {}
        self._routine_vecs: dict[str, Any] = {}
        self._official_clusters: dict[str, list[dict[str, Any]]] = {}
        self._query_vec_cache: dict[str, Any] = {}
        self._embedder_model: Any = None

    def _encode_texts(self, texts: list[str]) -> Any | None:
        if not texts:
            return None
        if self.embedder_fn is not None:
            return self.embedder_fn(texts)
        if self.embedding_model_name:
            if self._embedder_model is None:
                if self.embedding_model_name not in _SHARED_EMBEDDERS:
                    from sentence_transformers import SentenceTransformer  # type: ignore

                    # Load once per process on CPU (`0 MiB` GPU VRAM alongside vLLM!)
                    _SHARED_EMBEDDERS[self.embedding_model_name] = SentenceTransformer(
                        self.embedding_model_name,
                        device="cpu",
                        trust_remote_code=True,
                    )
                self._embedder_model = _SHARED_EMBEDDERS[self.embedding_model_name]
            return self._embedder_model.encode(texts, normalize_embeddings=True)
        return None

    def _encode_query_cached(self, query: str) -> Any | None:
        if query in self._query_vec_cache:
            return self._query_vec_cache[query]
        vecs = self._encode_texts([query])
        if vecs is None:
            return None
        q_vec = vecs[0]
        self._query_vec_cache[query] = q_vec
        return q_vec

    def set_official_clusters(self, user_id: str, clusters: list[dict[str, Any]]) -> None:
        """Register prebuilt `HIM_execution_filter.py` `user_{id}_preference_memory.json` clusters."""
        self._official_clusters[str(user_id)] = list(clusters)

    def build_official_daily_clusters(
        self,
        user_id: str,
        raw_records: list[dict[str, Any]],
        decay_lambda: float = 0.99,
        max_pool_size: int = 50,
        max_samples_per_cluster: int = 30,
        core_cluster_radius: float = 0.6,
    ) -> list[dict[str, Any]]:
        """Exact port of `get_user_cluster` in `ACL26-PersonalAlign/HIM_agent/HIM_execution_filter.py`.

        Each item in `raw_records` has `{"text": intentDescription, "app": app, "time": YYYYMMDD_HHMMSS,
        "scenario": scenario, "action_sequence": list[str]}` (chronologically ordered).
        """
        if not raw_records:
            self._official_clusters[str(user_id)] = []
            return []

        ordered = sorted(raw_records, key=lambda r: str(r.get("time", "")))
        all_texts = [str(r.get("text", "")) for r in ordered]
        raw_embs = self._encode_texts(all_texts)
        if raw_embs is None:
            # Deterministic lexical unit-vector fallback when running pure-stdlib CPU unit tests
            vocab = sorted({tok for txt in all_texts for tok in tokenize_bm25(txt)}) or ["_empty_"]
            v_idx = {w: i for i, w in enumerate(vocab)}
            embs_list: list[list[float]] = []
            for txt in all_texts:
                vec = [0.0] * len(vocab)
                for tok in tokenize_bm25(txt):
                    vec[v_idx[tok]] += 1.0
                norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                embs_list.append([v / norm for v in vec])
        else:
            embs_list = [
                [float(x) for x in (row.tolist() if hasattr(row, "tolist") else row)]
                for row in raw_embs
            ]

        # Group by `YYYYMMDD` date in ascending chronological order
        by_date: dict[str, list[tuple[list[float], dict[str, Any]]]] = {}
        for emb, rec in zip(embs_list, ordered):
            m = re.match(r"(\d{8})", str(rec.get("time", "")))
            date_key = m.group(1) if m else str(rec.get("time", ""))
            by_date.setdefault(date_key, []).append((emb, rec))

        pool: list[_OfficialDailyCluster] = []
        for date_key in sorted(by_date.keys()):
            day_items = by_date[date_key]
            for c in pool:
                c.decay(decay_lambda=decay_lambda)
                c.update_center_text()
                c.update_center_action()

            for emb, record in day_items:
                assigned = False
                act_seq = list(record.get("action_sequence", []))
                rec_text = str(record.get("text", ""))

                for group_is_core in (True, False):
                    if assigned:
                        break
                    candidates = [c for c in pool if c.is_core == group_is_core]
                    for c in candidates:
                        dtw_sc = _official_dtw_action_similarity(act_seq, c.center_action)
                        cos_sc = sum(a * b for a, b in zip(emb, c.center))
                        jac_sc = _jaccard_word_similarity(rec_text, c.center_text)
                        sim = 0.7 * cos_sc + 0.15 * jac_sc + 0.15 * dtw_sc
                        if sim >= core_cluster_radius:
                            c.update(emb, record, sim, max_samples=max_samples_per_cluster)
                            if not group_is_core and c.weight > 3.0:
                                c.is_core = True
                            assigned = True
                            break

                if not assigned:
                    pool.append(_OfficialDailyCluster(emb, record, is_core=False))

            pool = sorted(pool, key=lambda x: x.weight, reverse=True)[:max_pool_size]

        exported: list[dict[str, Any]] = []
        for idx, c in enumerate(pool):
            samples_txt = [str(s.get("text", "")) for s in c.samples]
            apps = sorted({str(s.get("app", "")) for s in c.samples if s.get("app")})
            times = [str(s.get("time", "")) for s in c.samples]
            scenes = [str(s.get("scenario", "")) for s in c.samples]
            exported.append(
                {
                    "cluster_id": idx,
                    "app_preferences": apps,
                    "example_intents": samples_txt,
                    "time": times,
                    "scenario": scenes,
                    "last_update": c.last_update,
                    "cluster_len": len(samples_txt),
                    "consist": c.weight / max(1, len(samples_txt)),
                    "center_action": c.center_action,
                    "center_text": c.center_text,
                    "center_text_emb": c.center_text_emb,
                    "is_core": c.is_core,
                }
            )
        self._official_clusters[str(user_id)] = exported
        return exported

    def _retrieve_official_cluster_summaries(self, user_id: str, query: str, top_k: int = 3) -> list[list[str]]:
        """Exact port of `get_HIM_summaries` in `ACL26-PersonalAlign/HIM_agent/eval_agent/execution_eval.py`.

        Strictly enforces `cluster_len >= 3`: if a user has zero clusters with `cluster_len >= 3`,
        returns `[]` (`retrieved_intent = ""`), matching `execution_eval.py:145-175` 1-to-1.
        """
        clusters = self._official_clusters.get(str(user_id), [])
        if not clusters:
            return []
        eligible = [
            c for c in clusters if int(c.get("cluster_len", 0)) >= 3 and c.get("center_text_emb") is not None
        ]
        if not eligible:
            return []

        q_vec = self._encode_query_cached(query)
        if q_vec is not None:
            sims = [_cosine_vec_similarity(q_vec, c["center_text_emb"]) for c in eligible]
        else:
            sims = [_jaccard_word_similarity(query, str(c.get("center_text", ""))) for c in eligible]

        # Match `np.argsort(sims)[-3:]` ascending order from official `execution_eval.py:890`
        ranked_indices = sorted(range(len(eligible)), key=lambda i: sims[i])[-top_k:]
        return [
            [f"Intent: {eligible[i].get('center_text')}, Actions: {eligible[i].get('center_action')}"]
            for i in ranked_indices
        ]

    def _extract_dtw_routine_prototypes(self, episodes: list[HistoricalEpisodeRecord]) -> list[str]:
        """Group episodes by app + DTW trajectory similarity and pick the medoid prototype per cluster."""
        if not episodes:
            return []
        clusters: list[list[HistoricalEpisodeRecord]] = []
        for ep in episodes:
            placed = False
            for cluster in clusters:
                rep = cluster[0]
                if rep.app_name == ep.app_name:
                    sim = _dtw_action_sequence_similarity(rep.action_summary, ep.action_summary)
                    if sim >= self.dtw_cluster_threshold:
                        cluster.append(ep)
                        placed = True
                        break
            if not placed:
                clusters.append([ep])

        prototypes: list[str] = []
        for cluster in clusters:
            if len(cluster) == 1:
                medoid = cluster[0]
            else:
                medoid = max(
                    cluster,
                    key=lambda cand: sum(
                        0.6 * _dtw_action_sequence_similarity(cand.action_summary, other.action_summary)
                        + 0.4 * _jaccard_word_similarity(cand.instruction, other.instruction)
                        for other in cluster
                    ),
                )
            prototypes.append(
                f"RoutinePrototype(app={medoid.app_name}, freq={len(cluster)}, "
                f"intent={medoid.instruction!r}): {medoid.action_summary}"
            )
        return prototypes

    def build_hierarchical_memory(
        self,
        user_id: str,
        episodes: list[HistoricalEpisodeRecord],
        explicit_preferences: list[str] | None = None,
    ) -> None:
        """Populate Preference Memory and DTW-clustered Routine Prototypes for `user_id`."""
        pref_docs = list(explicit_preferences or [])
        for ep in episodes:
            if ep.preference_note:
                pref_docs.append(f"[{ep.app_name}] {ep.preference_note} (task: {ep.instruction})")
            else:
                pref_docs.append(f"[{ep.app_name}] User prefers: {ep.instruction}")
        pref_docs = list(dict.fromkeys(pref_docs))
        routine_docs = self._extract_dtw_routine_prototypes(episodes)

        self._pref_docs[user_id] = pref_docs
        self._routine_docs[user_id] = routine_docs
        self._pref_indices[user_id] = OkapiBM25Index(documents=pref_docs)
        self._routine_indices[user_id] = OkapiBM25Index(documents=routine_docs)

        p_vecs = self._encode_texts(pref_docs)
        r_vecs = self._encode_texts(routine_docs)
        if p_vecs is not None:
            self._pref_vecs[user_id] = p_vecs
        if r_vecs is not None:
            self._routine_vecs[user_id] = r_vecs

        # Also build official streaming clusters from `episodes` when official clusters weren't preloaded
        if str(user_id) not in self._official_clusters and episodes:
            raw_recs = []
            for i, ep in enumerate(sorted(episodes, key=lambda e: e.timestamp)):
                ts_int = int(ep.timestamp) if ep.timestamp >= 10_000_000 else (20250301 + (i // 5))
                ts_str = str(ts_int)
                acts = [s.strip() for s in ep.action_summary.split("->") if s.strip()]
                raw_recs.append(
                    {
                        "text": f"打开{ep.app_name}，{ep.instruction}" if ep.app_name and ep.app_name not in ep.instruction else ep.instruction,
                        "app": ep.app_name,
                        "time": ts_str,
                        "scenario": "",
                        "action_sequence": acts,
                    }
                )
            self.build_official_daily_clusters(str(user_id), raw_recs)

    def _hybrid_retrieve(
        self,
        query: str,
        docs: list[str],
        bm25_idx: OkapiBM25Index | None,
        doc_vecs: Any | None,
        top_k: int,
    ) -> list[str]:
        if not docs or top_k <= 0:
            return []
        if doc_vecs is not None:
            q_vec = self._encode_query_cached(query)
            if q_vec is not None:
                scored = [
                    (
                        self.dense_weight * _cosine_vec_similarity(q_vec, dv)
                        + self.jaccard_weight * _jaccard_word_similarity(query, doc),
                        doc,
                    )
                    for doc, dv in zip(docs, doc_vecs)
                ]
                scored.sort(key=lambda x: x[0], reverse=True)
                return [d for _, d in scored[:top_k]]

        bm25_scores = bm25_idx.score_all(query) if bm25_idx is not None else [0.0] * len(docs)
        max_bm25 = max(bm25_scores) if bm25_scores and max(bm25_scores) > 0 else 1.0
        scored_fb = [
            (
                0.7 * (b_sc / max_bm25) + 0.3 * _jaccard_word_similarity(query, doc),
                doc,
            )
            for b_sc, doc in zip(bm25_scores, docs)
        ]
        scored_fb.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored_fb[:top_k]]

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        query = obs.instruction.strip()
        hist = self._resolve_step_history(obs)

        if self.prompt_mode in ("official", "format_fewshot") and str(obs.user_id) in self._official_clusters:
            off_summaries = self._retrieve_official_cluster_summaries(
                str(obs.user_id), query, top_k=self.top_k_routines
            )
            retrieved_str = str(off_summaries) if off_summaries else ""
            sw, sh = _resolve_obs_screen_wh(obs)
            off_hist = _format_official_episode_history(hist, max_history_actions=None, screen_width=sw, screen_height=sh)
            prof_str = format_user_profile_dict(self.user_profiles.get(obs.user_id))
            official_prompt = QWEN3_OFFICIAL_USER_PROMPT_GENERALIZED.format(
                user_profile=prof_str,
                history_actions=off_hist,
                retrieved_intent=retrieved_str,
                instruction=obs.instruction,
            )
            mem_tokens = estimate_text_tokens(retrieved_str)
            return _make_mode_aware_policy_request(
                prompt_mode=self.prompt_mode,
                legacy_prompt="",
                official_user_prompt=official_prompt,
                obs=obs,
                lora_adapter_id=None,
                metadata={
                    "memory_tokens": mem_tokens,
                    "num_prefs_retrieved": len(off_summaries),
                    "num_routines_retrieved": len(off_summaries),
                    "retrieval_backend": "official_daily_clusters",
                },
                pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if str(obs.user_id) in self._official_clusters and obs.user_id not in self._pref_docs:
            # legacy (JSON) prompt with the same retrieved official clusters the other prompt modes use
            #
            summaries = self._retrieve_official_cluster_summaries(
                str(obs.user_id), query, top_k=self.top_k_routines
            )
            mem_block = (
                "Hierarchical Intent Memory:\n" + "\n".join(f"- {s[0]}" for s in summaries) if summaries else ""
            )
            return _make_mode_aware_policy_request(
                prompt_mode=self.prompt_mode,
                legacy_prompt=_format_base_prompt(
                    instruction=obs.instruction,
                    memory_section=mem_block,
                    recent_actions=hist,
                    max_history_actions=self.max_history_actions,
                ),
                official_user_prompt="",
                obs=obs,
                lora_adapter_id=None,
                metadata={
                    "memory_tokens": estimate_text_tokens(mem_block),
                    "num_prefs_retrieved": len(summaries),
                    "num_routines_retrieved": len(summaries),
                    "retrieval_backend": "official_daily_clusters",
                },
                pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        prefs = self._hybrid_retrieve(
            query=query,
            docs=self._pref_docs.get(obs.user_id, []),
            bm25_idx=self._pref_indices.get(obs.user_id),
            doc_vecs=self._pref_vecs.get(obs.user_id),
            top_k=self.top_k_preferences,
        )
        routines = self._hybrid_retrieve(
            query=query,
            docs=self._routine_docs.get(obs.user_id, []),
            bm25_idx=self._routine_indices.get(obs.user_id),
            doc_vecs=self._routine_vecs.get(obs.user_id),
            top_k=self.top_k_routines,
        )

        sections: list[str] = []
        if prefs:
            sections.append("Hierarchical Preference Memory:\n" + "\n".join(f"- {p}" for p in prefs))
        if routines:
            sections.append("Hierarchical Routine Memory:\n" + "\n".join(f"- {r}" for r in routines))
        mem_block = "\n".join(sections)
        mem_tokens = estimate_text_tokens(mem_block)

        legacy_prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section=mem_block,
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        sw, sh = _resolve_obs_screen_wh(obs)
        off_hist = _format_official_episode_history(hist, max_history_actions=None, screen_width=sw, screen_height=sh)
        prof_str = format_user_profile_dict(self.user_profiles.get(obs.user_id))
        official_prompt = QWEN3_OFFICIAL_USER_PROMPT_GENERALIZED.format(
            user_profile=prof_str,
            history_actions=off_hist,
            retrieved_intent=mem_block or "None",
            instruction=obs.instruction,
        )
        return _make_mode_aware_policy_request(
            prompt_mode=self.prompt_mode,
            legacy_prompt=legacy_prompt,
            official_user_prompt=official_prompt,
            obs=obs,
            lora_adapter_id=None,
            metadata={
                "memory_tokens": mem_tokens,
                "num_prefs_retrieved": len(prefs),
                "num_routines_retrieved": len(routines),
                "retrieval_backend": "dense+jaccard+dtw"
                if (obs.user_id in self._pref_vecs)
                else "bm25+jaccard+dtw",
            },
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
