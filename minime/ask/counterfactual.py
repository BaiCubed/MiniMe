"""C5 Counterfactual Personal-Evidence-Deletion Dataset Builder (`6:2:2` `infer:slot:ask`).

Constructs calibrated personal ask-routing supervision directly from each user's own
interaction logs without artificial persona prompts:
  - `infer` (60%): Retains user's historical preference episodes; pairs vague instruction `~x`
    with retrieved historical evidence -> router learns preference is recoverable from weights.
  - `slot` (20%): Target entity resides in C4 `FactSlotStore` (e.g. `home_address`, `coffee_shop`)
    -> router learns explicit slot lookup suffices.
  - `ask` (20%): Counterfactually DELETES all episodes and fact slots evidencing preference `p`
    from user `u`'s history index, then queries vague instruction `~x` requiring `p` -> router
    learns to emit `ask_user(question)` strictly when personal evidence is absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any

from minime.agent.schema import RouterDecision
from minime.relabel.fact_slots import FactSlotStore
from minime.relabel.hindsight import RelabeledEpisode


@dataclass
class RouterSample:
    """Single training/evaluation example for the C5 Ask Evidence Router."""

    sample_id: str
    user_id: str
    instruction: str
    retrieved_evidence: list[str]
    matched_slots: list[str]
    label: RouterDecision
    preference_key: str = ""
    clarification_question: str = ""
    deleted_episode_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.label, str):
            self.label = RouterDecision(self.label)

    @property
    def label_id(self) -> int:
        mapping = {
            RouterDecision.INFER: 0,
            RouterDecision.SLOT: 1,
            RouterDecision.ASK: 2,
        }
        return mapping[self.label]

    def format_router_input(self) -> str:
        ev_text = " | ".join(self.retrieved_evidence) if self.retrieved_evidence else "(none)"
        sl_text = " | ".join(self.matched_slots) if self.matched_slots else "(none)"
        return (
            f"[Query] {self.instruction}\n"
            f"[FactSlots] {sl_text}\n"
            f"[LogEvidence] {ev_text}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "user_id": self.user_id,
            "instruction": self.instruction,
            "retrieved_evidence": self.retrieved_evidence,
            "matched_slots": self.matched_slots,
            "label": self.label.value,
            "label_id": self.label_id,
            "preference_key": self.preference_key,
            "clarification_question": self.clarification_question,
            "deleted_episode_ids": self.deleted_episode_ids,
        }


def _episode_matches_preference(ep: RelabeledEpisode, pref_terms: set[str]) -> bool:
    """Return True if an episode contains any evidence of `pref_terms` in slots, app, or explicit text."""
    haystack = " ".join(
        [
            ep.app_name,
            ep.explicit_instruction,
            " ".join(ep.preference_slots_omitted),
            " ".join(str(f.get("value", "")) for f in ep.extracted_facts),
        ]
    ).lower()
    for term in pref_terms:
        t = term.strip().lower()
        if t and t in haystack:
            return True
    return False


def _format_episode_evidence(ep: RelabeledEpisode) -> str:
    return f"[{ep.app_name}] {ep.explicit_instruction}"


def _build_clarification_question(ep: RelabeledEpisode) -> str:
    if ep.preference_slots_omitted:
        cat = ep.preference_category.replace("_", " ")
        return f"Could you specify your preferred {cat} for '{ep.vague_instruction}'?"
    return f"Which specific option would you like for '{ep.vague_instruction}'?"


class CounterfactualAskDatasetBuilder:
    """Builds balanced `(6 : 2 : 2)` (`infer : slot : ask`) router datasets via personal evidence deletion."""

    def __init__(
        self,
        target_ratio: tuple[int, int, int] = (6, 2, 2),
        top_k_evidence: int = 3,
        seed: int = 42,
    ) -> None:
        if len(target_ratio) != 3 or any(r <= 0 for r in target_ratio):
            raise ValueError(f"target_ratio must be 3 positive integers, got {target_ratio}")
        self.target_ratio = target_ratio
        self.top_k_evidence = top_k_evidence
        self.seed = seed

    def build_for_user(
        self,
        user_id: str,
        episodes: list[RelabeledEpisode],
        fact_store: FactSlotStore | None = None,
        total_samples: int | None = None,
    ) -> list[RouterSample]:
        """Construct counterfactual `infer`, `slot`, and `ask` pools for one user and balance to 6:2:2."""
        rng = random.Random(f"{self.seed}:{user_id}")
        user_eps = [e for e in episodes if e.user_id == user_id]
        if not user_eps:
            return []

        infer_pool: list[RouterSample] = []
        slot_pool: list[RouterSample] = []
        ask_pool: list[RouterSample] = []

        for idx, ep in enumerate(user_eps):
            pref_terms = {s for s in ep.preference_slots_omitted if s.strip()} or {ep.app_name}
            pref_key = "|".join(sorted(pref_terms))

            # 1. `infer` candidate: retain supporting episodes in user history
            supporting_eps = [
                other for other in user_eps if _episode_matches_preference(other, pref_terms)
            ]
            retained_evidence = [_format_episode_evidence(e) for e in supporting_eps[: self.top_k_evidence]]
            infer_pool.append(
                RouterSample(
                    sample_id=f"{user_id}_infer_{idx}",
                    user_id=user_id,
                    instruction=ep.vague_instruction,
                    retrieved_evidence=retained_evidence,
                    matched_slots=[],
                    label=RouterDecision.INFER,
                    preference_key=pref_key,
                    clarification_question="",
                )
            )

            # 2. `slot` candidate: explicit fact present in C4 FactSlotStore
            matched_slot_strs: list[str] = []
            if fact_store is not None and len(fact_store) > 0:
                matched = fact_store.retrieve(ep.vague_instruction, top_k=2, max_tokens=256)
                matched_slot_strs = [s.format_line() for s in matched]
            if not matched_slot_strs and ep.extracted_facts:
                for f in ep.extracted_facts[:2]:
                    if f.get("key") and f.get("value"):
                        matched_slot_strs.append(f"- {f['key']}: {f['value']}")
            if not matched_slot_strs:
                slot_val = next(iter(pref_terms))
                matched_slot_strs = [f"- default_{ep.preference_category}: {slot_val}"]

            slot_pool.append(
                RouterSample(
                    sample_id=f"{user_id}_slot_{idx}",
                    user_id=user_id,
                    instruction=ep.vague_instruction,
                    retrieved_evidence=[],
                    matched_slots=matched_slot_strs,
                    label=RouterDecision.SLOT,
                    preference_key=pref_key,
                    clarification_question="",
                )
            )

            # 3. `ask` candidate (Counterfactual Personal Evidence Deletion!):
            #    Delete ALL episodes matching `pref_terms` AND strip matching fact slots.
            deleted_ids = [
                other.episode_id for other in user_eps if _episode_matches_preference(other, pref_terms)
            ]
            surviving_eps = [
                other for other in user_eps if not _episode_matches_preference(other, pref_terms)
            ]
            # Distractor evidence comes ONLY from non-matching surviving episodes (zero preference leakage!)
            distractor_evidence = [
                _format_episode_evidence(other) for other in surviving_eps[: self.top_k_evidence]
            ]
            ask_pool.append(
                RouterSample(
                    sample_id=f"{user_id}_ask_{idx}",
                    user_id=user_id,
                    instruction=ep.vague_instruction,
                    retrieved_evidence=distractor_evidence,
                    matched_slots=[],
                    label=RouterDecision.ASK,
                    preference_key=pref_key,
                    clarification_question=_build_clarification_question(ep),
                    deleted_episode_ids=deleted_ids,
                )
            )

        return self._stratified_ratio_sample(
            infer_pool=infer_pool,
            slot_pool=slot_pool,
            ask_pool=ask_pool,
            total_samples=total_samples,
            rng=rng,
        )

    def build_dataset(
        self,
        episodes: list[RelabeledEpisode],
        fact_stores: dict[str, FactSlotStore] | None = None,
        samples_per_user: int | None = None,
    ) -> list[RouterSample]:
        """Build combined 6:2:2 router dataset across all training users."""
        stores = fact_stores or {}
        user_ids = sorted({e.user_id for e in episodes})
        all_samples: list[RouterSample] = []
        for uid in user_ids:
            all_samples.extend(
                self.build_for_user(
                    user_id=uid,
                    episodes=episodes,
                    fact_store=stores.get(uid),
                    total_samples=samples_per_user,
                )
            )
        return all_samples

    def _stratified_ratio_sample(
        self,
        infer_pool: list[RouterSample],
        slot_pool: list[RouterSample],
        ask_pool: list[RouterSample],
        total_samples: int | None,
        rng: random.Random,
    ) -> list[RouterSample]:
        r_infer, r_slot, r_ask = self.target_ratio
        ratio_sum = r_infer + r_slot + r_ask

        if total_samples is None:
            # Choose the largest exact integer multiple `k * ratio_sum` supported without excessive duplication,
            # minimum `1 * ratio_sum` (e.g. 10 samples -> 6:2:2).
            max_natural_units = max(1, len(infer_pool) // r_infer)
            units = max_natural_units
            n_infer = units * r_infer
            n_slot = units * r_slot
            n_ask = units * r_ask
        else:
            if total_samples < ratio_sum:
                total_samples = ratio_sum
            n_slot = max(1, int(round(total_samples * (r_slot / ratio_sum))))
            n_ask = max(1, int(round(total_samples * (r_ask / ratio_sum))))
            n_infer = max(1, total_samples - n_slot - n_ask)

        def _draw(pool: list[RouterSample], count: int) -> list[RouterSample]:
            if count <= len(pool):
                return rng.sample(pool, count)
            full_repeats = math.ceil(count / len(pool))
            expanded = (pool * full_repeats)[:count]
            rng.shuffle(expanded)
            return expanded

        combined = _draw(infer_pool, n_infer) + _draw(slot_pool, n_slot) + _draw(ask_pool, n_ask)
        rng.shuffle(combined)
        return combined
