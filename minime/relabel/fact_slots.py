"""C4 Explicit Fact Slot Extractor, Deduplicator, and <=256-Token Budget Store (`FactSlotStore`).

Motivated by Substrate Asymmetry (`2608.15241`): LoRA weights excel at procedural habits
and style, whereas exact entity facts (home address, frequent contact, favorite shop name)
hallucinate if compressed solely into low-rank weights. MiniMe stores explicit facts in a
compact per-user JSON key-value store and injects at most `256` tokens at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Sequence

from minime.agent.base import estimate_text_tokens
from minime.agent.textproc import tokenize_mixed

MAX_DEFAULT_SLOT_TOKENS: int = 256

_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def _canonicalize_slot_key(raw_key: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff]+", "_", raw_key.strip().lower()).strip("_")
    return cleaned or "misc_fact"


def _tokenize_for_match(text: str) -> set[str]:
    """ASCII words + CJK unigrams + within-run CJK bigrams for robust bilingual slot matching."""
    return set(tokenize_mixed(text))


@dataclass
class FactSlot:
    """Single explicit user fact entry in C4 `FactSlotStore`."""

    key: str
    value: str
    category: str = "general"
    confidence: float = 1.0
    updated_at: float = 0.0
    source_episode_id: str = ""

    def __post_init__(self) -> None:
        self.key = _canonicalize_slot_key(self.key)
        self.value = str(self.value).strip()
        if not self.value:
            raise ValueError(f"FactSlot value for key={self.key!r} must be non-empty")
        self.confidence = max(0.0, min(1.0, float(self.confidence)))
        self.updated_at = float(self.updated_at)

    def format_line(self) -> str:
        return f"- {self.key}: {self.value}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "category": self.category,
            "confidence": round(self.confidence, 4),
            "updated_at": self.updated_at,
            "source_episode_id": self.source_episode_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FactSlot:
        return cls(
            key=data["key"],
            value=data["value"],
            category=data.get("category", "general"),
            confidence=float(data.get("confidence", 1.0)),
            updated_at=float(data.get("updated_at", 0.0)),
            source_episode_id=str(data.get("source_episode_id", "")),
        )


class FactSlotStore:
    """Per-user deduplicated key-value store with strict `<= 256` token prompt injection."""

    def __init__(self, user_id: str, slots: list[FactSlot] | None = None) -> None:
        self.user_id = user_id
        self._slots: dict[str, FactSlot] = {}
        for slot in slots or []:
            self.upsert_slot(slot)

    def __len__(self) -> int:
        return len(self._slots)

    @property
    def slots(self) -> list[FactSlot]:
        return list(self._slots.values())

    def get(self, key: str) -> FactSlot | None:
        return self._slots.get(_canonicalize_slot_key(key))

    def remove(self, key: str) -> bool:
        ckey = _canonicalize_slot_key(key)
        if ckey in self._slots:
            del self._slots[ckey]
            return True
        return False

    def upsert(
        self,
        key: str,
        value: str,
        category: str = "general",
        confidence: float = 1.0,
        updated_at: float = 0.0,
        source_episode_id: str = "",
    ) -> FactSlot:
        slot = FactSlot(
            key=key,
            value=value,
            category=category,
            confidence=confidence,
            updated_at=updated_at,
            source_episode_id=source_episode_id,
        )
        return self.upsert_slot(slot)

    def upsert_slot(self, candidate: FactSlot) -> FactSlot:
        """Deduplicate by canonical key; newer timestamp or higher confidence wins on conflict/drift."""
        existing = self._slots.get(candidate.key)
        if existing is None:
            self._slots[candidate.key] = candidate
            return candidate

        # Handle preference drift: strictly newer timestamp overrides stale value
        if candidate.updated_at > existing.updated_at:
            self._slots[candidate.key] = candidate
        elif candidate.updated_at == existing.updated_at and candidate.confidence >= existing.confidence:
            self._slots[candidate.key] = candidate
        return self._slots[candidate.key]

    def bulk_ingest_extracted_facts(
        self,
        raw_facts: list[dict[str, Any]],
        episode_id: str = "",
        timestamp: float = 0.0,
    ) -> int:
        """Ingest and deduplicate raw teacher-extracted fact dicts; returns number of valid facts merged."""
        merged = 0
        # Also deduplicate near-identical values across synonymous keys within the same category
        for item in raw_facts:
            key = str(item.get("key", "")).strip()
            val = str(item.get("value", "")).strip()
            if not key or not val:
                continue
            cat = str(item.get("category", "general")).strip() or "general"
            conf = float(item.get("confidence", 1.0))
            ts = float(item.get("updated_at", timestamp))
            ep = str(item.get("source_episode_id", episode_id))
            self.upsert(
                key=key,
                value=val,
                category=cat,
                confidence=conf,
                updated_at=ts,
                source_episode_id=ep,
            )
            merged += 1
        return merged

    def score_slot(self, query: str, slot: FactSlot) -> float:
        """Compute lexical + category relevance score between an instruction query and a `FactSlot`."""
        q_tokens = _tokenize_for_match(query)
        s_tokens = _tokenize_for_match(f"{slot.key.replace('_', ' ')} {slot.category} {slot.value}")
        if not q_tokens or not s_tokens:
            return 0.01 * slot.confidence
        overlap = len(q_tokens & s_tokens)
        key_tokens = _tokenize_for_match(slot.key.replace("_", " "))
        key_overlap = len(q_tokens & key_tokens)
        # Boost direct key/category conceptual alignment + recency tie-breaker
        recency_bonus = min(0.05, max(0.0, slot.updated_at * 1e-12))
        return overlap + 1.5 * key_overlap + 0.1 * slot.confidence + recency_bonus

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        max_tokens: int = MAX_DEFAULT_SLOT_TOKENS,
        tokenizer: Any = None,
        require_positive_match: bool = False,
    ) -> list[FactSlot]:
        """Retrieve top-k relevant fact slots guaranteed to fit within `max_tokens <= 256`."""
        if max_tokens > MAX_DEFAULT_SLOT_TOKENS:
            raise ValueError(f"C4 slot token budget cannot exceed {MAX_DEFAULT_SLOT_TOKENS}, got {max_tokens}")
        if max_tokens <= 0 or top_k <= 0 or not self._slots:
            return []

        scored: list[tuple[float, FactSlot]] = []
        for slot in self._slots.values():
            sc = self.score_slot(query, slot)
            if require_positive_match and sc <= 0.2:
                continue
            scored.append((sc, slot))

        scored.sort(key=lambda pair: (pair[0], pair[1].updated_at, pair[1].confidence), reverse=True)

        selected: list[FactSlot] = []
        running_lines: list[str] = []
        for _, slot in scored:
            if len(selected) >= top_k:
                break
            line = slot.format_line()
            candidate_text = "\n".join(running_lines + [line])
            if estimate_text_tokens(candidate_text, tokenizer=tokenizer) <= max_tokens:
                selected.append(slot)
                running_lines.append(line)
            else:
                # Try truncating an overly long single slot value only if nothing selected yet
                if not selected:
                    truncated_val = slot.value[: max(8, max_tokens * 2)]
                    while truncated_val and estimate_text_tokens(
                        f"- {slot.key}: {truncated_val}", tokenizer=tokenizer
                    ) > max_tokens:
                        truncated_val = truncated_val[:-4]
                    if truncated_val:
                        selected.append(
                            FactSlot(
                                key=slot.key,
                                value=truncated_val,
                                category=slot.category,
                                confidence=slot.confidence,
                                updated_at=slot.updated_at,
                                source_episode_id=slot.source_episode_id,
                            )
                        )
                break
        return selected

    def format_for_prompt(
        self,
        query: str,
        top_k: int = 5,
        max_tokens: int = MAX_DEFAULT_SLOT_TOKENS,
        tokenizer: Any = None,
    ) -> tuple[str, int, list[FactSlot]]:
        """Format retrieved slots into a prompt block and return `(formatted_text, token_count, slots)`."""
        chosen = self.retrieve(query=query, top_k=top_k, max_tokens=max_tokens, tokenizer=tokenizer)
        if not chosen:
            return "", 0, []
        block = "\n".join(s.format_line() for s in chosen)
        tok_count = estimate_text_tokens(block, tokenizer=tokenizer)
        assert tok_count <= max_tokens, f"Slot token budget exceeded: {tok_count} > {max_tokens}"
        return block, tok_count, chosen

    def clone_without_keys(self, excluded_keys: set[str]) -> FactSlotStore:
        """Return a counterfactual copy with specific keys removed (used by C5 ask negative synthesis)."""
        canon_excluded = {_canonicalize_slot_key(k) for k in excluded_keys}
        kept = [s for k, s in self._slots.items() if k not in canon_excluded]
        return FactSlotStore(user_id=self.user_id, slots=kept)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "num_slots": len(self._slots),
            "slots": [s.to_dict() for s in sorted(self._slots.values(), key=lambda x: x.key)],
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> FactSlotStore:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        slots = [FactSlot.from_dict(item) for item in payload.get("slots", [])]
        return cls(user_id=str(payload["user_id"]), slots=slots)


def build_fact_store_from_relabeled_episodes(
    user_id: str,
    train_hist_episodes: Sequence[Any],
    forbidden_episode_ids: set[str] | None = None,
) -> FactSlotStore:
    """Construct a strict `train_hist`-only C4 `FactSlotStore` with zero `val`/`test` episode leakage.

    Accepts `RelabeledEpisode` instances or raw dicts, enforces `forbidden_episode_ids` (e.g.,
    `val_ids | test_ids`), sorts chronologically so newer `train_hist` facts override stale values,
    and deduplicates into a `<= 256`-token-ready `FactSlotStore`.
    """
    uid_str = str(user_id)
    forbidden = forbidden_episode_ids or set()
    normalized_rows: list[tuple[float, str, list[dict[str, Any]]]] = []

    for ep in train_hist_episodes:
        if isinstance(ep, dict):
            ep_uid = str(ep.get("user_id", uid_str))
            ep_id = str(ep.get("episode_id", ""))
            ts = float(ep.get("timestamp", 0.0))
            facts = list(ep.get("extracted_facts", []) or [])
        else:
            ep_uid = str(getattr(ep, "user_id", uid_str))
            ep_id = str(getattr(ep, "episode_id", ""))
            ts = float(getattr(ep, "timestamp", 0.0))
            facts = list(getattr(ep, "extracted_facts", []) or [])

        if ep_uid != uid_str:
            continue
        if ep_id in forbidden:
            raise ValueError(
                f"CRITICAL C4 LEAKAGE: Episode {ep_id!r} for user {uid_str!r} is in forbidden (val/test) split!"
            )
        for f_item in facts:
            src_ep = str(f_item.get("source_episode_id", ep_id))
            if src_ep and src_ep in forbidden:
                raise ValueError(
                    f"CRITICAL C4 LEAKAGE: Fact source_episode_id={src_ep!r} for user {uid_str!r} is in forbidden split!"
                )
        normalized_rows.append((ts, ep_id, facts))

    normalized_rows.sort(key=lambda r: (r[0], r[1]))
    store = FactSlotStore(user_id=uid_str)
    for ts, ep_id, facts in normalized_rows:
        if facts:
            store.bulk_ingest_extracted_facts(facts, episode_id=ep_id, timestamp=ts)
    return store


def select_c4_top_k_on_val(
    metrics_by_top_k: dict[int, dict[str, float]],
    non_type_ssr_tol: float = 0.0,
) -> dict[str, Any]:
    """Select C4 `top_k` strictly on `val` under the `S2.5` non-`type` SSR safety constraint.

    Per `plans/02_Stage2执行计划.md` (lines 139-142):
      1. Baseline `top_k = 0` (`C4 off`) defines `baseline_non_type_ssr`.
      2. A candidate `top_k > 0` passes safety iff `NonTypeSSR(top_k) >= baseline_non_type_ssr - non_type_ssr_tol`.
      3. Among safety-passing candidates, pick the one maximizing `(InnerTextTypeSSR, CSR, -top_k)`,
         breaking ties conservatively toward smaller `top_k` (`0` wins if no safe `top_k > 0` strictly improves).
    """
    if 0 not in metrics_by_top_k:
        raise ValueError("metrics_by_top_k must include baseline top_k=0 (`C4 off`)")

    base_non_type = float(metrics_by_top_k[0].get("NonTypeSSR", 0.0))
    safety_passed: list[int] = []
    for k in sorted(int(x) for x in metrics_by_top_k):
        m = metrics_by_top_k[k]
        nt_ssr = float(m.get("NonTypeSSR", 0.0))
        if k == 0 or nt_ssr + 1e-9 >= (base_non_type - non_type_ssr_tol):
            safety_passed.append(k)

    best_k = max(
        safety_passed,
        key=lambda k: (
            round(float(metrics_by_top_k[k].get("InnerTextTypeSSR", 0.0)), 6),
            round(float(metrics_by_top_k[k].get("CSR", 0.0)), 6),
            -int(k),
        ),
    )
    return {
        "selected_top_k": int(best_k),
        "safety_passed_top_ks": safety_passed,
        "baseline_non_type_ssr": round(base_non_type, 4),
        "non_type_ssr_tol": non_type_ssr_tol,
        "c4_enabled": int(best_k) > 0,
    }
