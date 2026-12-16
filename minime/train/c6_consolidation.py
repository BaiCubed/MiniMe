"""C6 Windowed Continual Consolidation with Preference-Stratified & Anchor Replay.

Updates a user's C3 LoRA across chronological time windows (e.g., bi-weekly interaction
logs + online user corrections) and compares the three Figure 4 strategies (PDF Page 9):
  1. `INCREMENTAL_WITH_REPLAY` (MiniMe main): Incremental adapter update on new-window
     episodes + preference-stratified replay from old windows + `AndroidControl` ~2k anchors,
     with recency up-weighting (`drift_new_window_weight > 1.0`) when preference drift occurs.
  2. `INCREMENTAL_NO_REPLAY` (ablation): Incremental update on new window only (tests forgetting).
  3. `FULL_RETRAIN` (upper-bound cost): Retrain C3 from scratch on all cumulative windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import random
from typing import Any

from minime.relabel.fact_slots import FactSlotStore
from minime.relabel.hindsight import RelabeledEpisode
from minime.train.c3_user_lora import AnchorStepSample, PerUserLoRATrainer


class ConsolidationStrategy(str, Enum):
    """Three C6 continual consolidation modes compared in Figure 4."""

    INCREMENTAL_WITH_REPLAY = "incremental_with_replay"
    INCREMENTAL_NO_REPLAY = "incremental_no_replay"
    FULL_RETRAIN = "full_retrain"


class PreferenceStratifiedReplayBuffer:
    """Maintains bounded historical relabeled episodes stratified by `(preference_category, app_name)`."""

    def __init__(self, max_episodes: int = 64, seed: int = 42) -> None:
        if max_episodes <= 0:
            raise ValueError("max_episodes must be > 0")
        self.max_episodes = max_episodes
        self.seed = seed
        self._strata: dict[str, list[RelabeledEpisode]] = {}

    def __len__(self) -> int:
        return sum(len(v) for v in self._strata.values())

    @staticmethod
    def stratum_key(ep: RelabeledEpisode) -> str:
        return f"{ep.preference_category}::{ep.app_name}"

    def add_episodes(self, episodes: list[RelabeledEpisode]) -> None:
        for ep in episodes:
            key = self.stratum_key(ep)
            bucket = self._strata.setdefault(key, [])
            bucket.append(ep)
            # Keep newest episodes within each stratum if over capacity
            bucket.sort(key=lambda e: e.timestamp)

        self._enforce_capacity()

    def _enforce_capacity(self) -> None:
        total = len(self)
        if total <= self.max_episodes or not self._strata:
            return
        # Proportional stratified allocation with at least 1 slot per non-empty stratum when possible
        keys = sorted(self._strata.keys())
        per_stratum_quota = max(1, self.max_episodes // len(keys))
        for k in keys:
            if len(self._strata[k]) > per_stratum_quota:
                self._strata[k] = self._strata[k][-per_stratum_quota:]

        # Trim oldest overflow if rounding still exceeds max_episodes
        while len(self) > self.max_episodes:
            largest_k = max(self._strata.keys(), key=lambda x: len(self._strata[x]))
            self._strata[largest_k].pop(0)

    def sample_stratified(self, num_samples: int) -> list[RelabeledEpisode]:
        """Draw `num_samples` episodes stratified evenly across preference categories/apps."""
        if num_samples <= 0 or len(self) == 0:
            return []
        rng = random.Random(self.seed + len(self))
        non_empty_keys = [k for k, v in sorted(self._strata.items()) if v]
        if not non_empty_keys:
            return []

        selected: list[RelabeledEpisode] = []
        per_key = max(1, math.ceil(num_samples / len(non_empty_keys)))
        for k in non_empty_keys:
            bucket = self._strata[k]
            chosen = rng.sample(bucket, min(per_key, len(bucket)))
            selected.extend(chosen)

        rng.shuffle(selected)
        return selected[: min(num_samples, len(selected))]

    def get_all_episodes(self) -> list[RelabeledEpisode]:
        out: list[RelabeledEpisode] = []
        for k in sorted(self._strata.keys()):
            out.extend(self._strata[k])
        return out


@dataclass
class ConsolidationWindowPlan:
    """Prepared training payload for a single continual consolidation window `w`."""

    window_index: int
    strategy: ConsolidationStrategy
    train_episodes: list[RelabeledEpisode]
    anchor_samples: list[AnchorStepSample]
    episode_weights: dict[str, float]
    detected_drift_categories: list[str] = field(default_factory=list)
    warm_start_from_previous_adapter: bool = True


class WindowedConsolidator:
    """Schedules chronological windows, detects preference drift, and builds C6 update batches."""

    def __init__(
        self,
        trainer: PerUserLoRATrainer,
        strategy: ConsolidationStrategy = ConsolidationStrategy.INCREMENTAL_WITH_REPLAY,
        replay_buffer_size: int = 64,
        replay_ratio: float = 0.5,
        anchor_sample_quota: int = 200,
        drift_new_window_weight: float = 2.0,
        seed: int = 42,
    ) -> None:
        self.trainer = trainer
        self.strategy = ConsolidationStrategy(strategy)
        self.replay_buffer = PreferenceStratifiedReplayBuffer(max_episodes=replay_buffer_size, seed=seed)
        self.replay_ratio = replay_ratio
        self.anchor_sample_quota = anchor_sample_quota
        self.drift_new_window_weight = drift_new_window_weight
        self.seed = seed
        self._all_seen_episodes: list[RelabeledEpisode] = []
        self._latest_category_slots: dict[str, set[str]] = {}

    @staticmethod
    def split_into_chronological_windows(
        episodes: list[RelabeledEpisode], num_windows: int = 4
    ) -> list[list[RelabeledEpisode]]:
        """Partition a user's episodes chronologically into `num_windows` non-empty windows."""
        if num_windows <= 0:
            raise ValueError("num_windows must be > 0")
        if not episodes:
            return []
        ordered = sorted(episodes, key=lambda e: (e.timestamp, e.episode_id))
        k = min(num_windows, len(ordered))
        chunk = math.ceil(len(ordered) / k)
        return [ordered[i : i + chunk] for i in range(0, len(ordered), chunk)]

    def _detect_preference_drift(self, new_window_episodes: list[RelabeledEpisode]) -> set[str]:
        """Detect categories where new-window personal slot values diverge from prior windows."""
        drifted_cats: set[str] = set()
        for ep in new_window_episodes:
            cat = f"{ep.preference_category}::{ep.app_name}"
            new_slots = {s.strip().lower() for s in ep.preference_slots_omitted if s.strip()}
            if not new_slots:
                continue
            prev_slots = self._latest_category_slots.get(cat)
            if prev_slots is not None and not (new_slots & prev_slots):
                drifted_cats.add(cat)
            self._latest_category_slots[cat] = new_slots
        return drifted_cats

    def prepare_window(
        self,
        window_index: int,
        new_window_episodes: list[RelabeledEpisode],
        anchor_pool: list[AnchorStepSample] | None = None,
        fact_store: FactSlotStore | None = None,
    ) -> ConsolidationWindowPlan:
        """Build the exact training episode mix, anchor subset, and sample weights for window `w`."""
        drifted = self._detect_preference_drift(new_window_episodes)

        # Refresh explicit C4 FactSlotStore with any newly extracted facts (newer timestamp wins!)
        if fact_store is not None:
            for ep in new_window_episodes:
                if ep.extracted_facts:
                    fact_store.bulk_ingest_extracted_facts(
                        ep.extracted_facts, episode_id=ep.episode_id, timestamp=ep.timestamp
                    )

        rng = random.Random(self.seed + window_index)
        anchors_all = list(anchor_pool or [])
        chosen_anchors: list[AnchorStepSample] = []

        if self.strategy == ConsolidationStrategy.FULL_RETRAIN:
            cumulative = list(self._all_seen_episodes) + list(new_window_episodes)
            weights = {ep.episode_id: 1.0 for ep in cumulative}
            for ep in new_window_episodes:
                if f"{ep.preference_category}::{ep.app_name}" in drifted:
                    weights[ep.episode_id] = self.drift_new_window_weight
            if anchors_all:
                chosen_anchors = rng.sample(anchors_all, min(self.anchor_sample_quota, len(anchors_all)))
            plan = ConsolidationWindowPlan(
                window_index=window_index,
                strategy=self.strategy,
                train_episodes=cumulative,
                anchor_samples=chosen_anchors,
                episode_weights=weights,
                detected_drift_categories=sorted(drifted),
                warm_start_from_previous_adapter=False,
            )
        elif self.strategy == ConsolidationStrategy.INCREMENTAL_NO_REPLAY:
            weights = {ep.episode_id: 1.0 for ep in new_window_episodes}
            plan = ConsolidationWindowPlan(
                window_index=window_index,
                strategy=self.strategy,
                train_episodes=list(new_window_episodes),
                anchor_samples=[],
                episode_weights=weights,
                detected_drift_categories=sorted(drifted),
                warm_start_from_previous_adapter=(window_index > 0),
            )
        else:
            # INCREMENTAL_WITH_REPLAY (MiniMe Main Method)
            replay_count = max(1, int(round(len(new_window_episodes) * self.replay_ratio)))
            old_replay = self.replay_buffer.sample_stratified(replay_count) if window_index > 0 else []
            combined = list(new_window_episodes) + old_replay

            weights = {}
            for ep in old_replay:
                cat = f"{ep.preference_category}::{ep.app_name}"
                # Slightly down-weight superseded old-window habits when drift was detected!
                weights[ep.episode_id] = 0.5 if cat in drifted else 1.0
            for ep in new_window_episodes:
                cat = f"{ep.preference_category}::{ep.app_name}"
                weights[ep.episode_id] = self.drift_new_window_weight if cat in drifted else 1.0

            if anchors_all:
                chosen_anchors = rng.sample(anchors_all, min(self.anchor_sample_quota, len(anchors_all)))

            plan = ConsolidationWindowPlan(
                window_index=window_index,
                strategy=self.strategy,
                train_episodes=combined,
                anchor_samples=chosen_anchors,
                episode_weights=weights,
                detected_drift_categories=sorted(drifted),
                warm_start_from_previous_adapter=(window_index > 0),
            )

        # Update cumulative log & stratified replay buffer AFTER building current window's replay sample
        self._all_seen_episodes.extend(new_window_episodes)
        self.replay_buffer.add_episodes(new_window_episodes)
        return plan
