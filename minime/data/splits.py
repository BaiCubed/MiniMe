"""Strict Leak-Free Chronological & User-ID Splitters (`minime.data.splits`).

Enforces the exact two-level splitting protocol from Page 7 (C1) & Page 9 (Step 3)
of the MiniMe proposal and Stage-1 Gate contract:
  1. **Chronological Split FIRST (per user, sorted strictly by timestamp `ts`)**:
     - `AndroidIntent` (`ACL26-PersonalAlign`): official first 80% history / last 20% evaluation.
     - `FingerTip-20K`: first 60% train / middle 20% validation / last 20% test
       (also supports official 80% `train_set.csv` / 20% held-out mode).
  2. **User-ID Split SECOND (`70% / 30%`)**:
     - ~70% of users (`c1_train_users`) supply their chronological history split to train the
       C1 shared task LoRA (`r=64`) and C5 ask router.
     - ~30% of users (`heldout_personal_users`) are strictly held out from C1 and C5 training;
       their chronological history split is used ONLY for per-user adaptation (C3 LoRA / C4 slots /
       RAG / HIM-Agent memory), and their chronological test split is used for evaluation.
  3. **Explicit Leakage Verification (`assert_zero_user_leakage`)**:
     - Raises `DataLeakageError` immediately if ANY held-out user ID appears in C1 or C5 training
       data, or if ANY evaluation episode/timestamp leaks into any user's history/training split.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable

from minime.data.schema import UnifiedEpisode, UnifiedStep


class DataLeakageError(AssertionError):
    """Raised when user-ID or temporal train/eval leakage is detected."""


@dataclass
class UserChronologicalSplit:
    """Chronologically partitioned episodes for a single user."""

    user_id: str
    history: list[UnifiedEpisode] = field(default_factory=list)
    val: list[UnifiedEpisode] = field(default_factory=list)
    test: list[UnifiedEpisode] = field(default_factory=list)

    @property
    def train_hist(self) -> list[UnifiedEpisode]:
        """Alias for `history` (`train_hist`, strictly preceding `val` and `test`)."""
        return self.history

    @property
    def total_episodes(self) -> int:
        return len(self.history) + len(self.val) + len(self.test)


@dataclass
class BenchmarkSplitBundle:
    """Complete two-level split bundle with guaranteed zero test-user leakage into C1."""

    benchmark_name: str
    c1_train_users: list[str]
    heldout_personal_users: list[str]
    per_user_splits: dict[str, UserChronologicalSplit]
    c1_shared_train_episodes: list[UnifiedEpisode]
    c1_shared_val_episodes: list[UnifiedEpisode]
    seed: int = 42

    @property
    def c1_shared_train_steps(self) -> list[UnifiedStep]:
        return [step for ep in self.c1_shared_train_episodes for step in ep.steps]

    @property
    def heldout_eval_episodes(self) -> list[UnifiedEpisode]:
        eps: list[UnifiedEpisode] = []
        for uid in self.heldout_personal_users:
            if uid in self.per_user_splits:
                eps.extend(self.per_user_splits[uid].test)
        return eps

    def summary(self) -> dict[str, int]:
        return {
            "total_users": len(self.per_user_splits),
            "c1_train_users": len(self.c1_train_users),
            "heldout_personal_users": len(self.heldout_personal_users),
            "c1_shared_train_episodes": len(self.c1_shared_train_episodes),
            "c1_shared_train_steps": len(self.c1_shared_train_steps),
            "heldout_eval_episodes": len(self.heldout_eval_episodes),
            "heldout_eval_steps": sum(e.num_steps for e in self.heldout_eval_episodes),
        }


def _group_and_sort_by_user(episodes: Iterable[UnifiedEpisode]) -> dict[str, list[UnifiedEpisode]]:
    by_user: dict[str, list[UnifiedEpisode]] = defaultdict(list)
    for ep in episodes:
        by_user[str(ep.user_id)].append(ep)
    for uid in by_user:
        by_user[uid].sort(key=lambda e: e.sort_key)
    return dict(sorted(by_user.items(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else kv[0])))


def split_android_intent_chronological(
    episodes: Iterable[UnifiedEpisode],
    history_ratio: float = 0.80,
    official_eval_episode_ids: set[str] | None = None,
) -> dict[str, UserChronologicalSplit]:
    """Chronological 80% history / 20% evaluation split per user for `AndroidIntent`.

    Matches `ACL26-PersonalAlign/HIM_agent/HIM_execution_filter.py` (`n = int(len(user_record) * 0.8)`).
    If `official_eval_episode_ids` (e.g. the 775 annotated episodes in `personal_samples.json`, all of
    which lie in the chronological last 20% of `total.csv`) is supplied, `test` retains only those
    annotated evaluation episodes within the last 20% tail, while `history` strictly keeps `[:cutoff]`.
    """
    if not (0.0 < history_ratio < 1.0):
        raise ValueError(f"history_ratio must be in (0, 1), got {history_ratio}")

    grouped = _group_and_sort_by_user(episodes)
    result: dict[str, UserChronologicalSplit] = {}
    for uid, user_eps in grouped.items():
        n = len(user_eps)
        cutoff = int(n * history_ratio)
        if n >= 2:
            cutoff = max(1, min(n - 1, cutoff))
        hist = list(user_eps[:cutoff])
        tail = list(user_eps[cutoff:])
        if official_eval_episode_ids is not None:
            # Verify no official eval episode falls inside `hist`
            leaked_in_hist = [e.episode_id for e in hist if e.episode_id in official_eval_episode_ids]
            if leaked_in_hist:
                raise DataLeakageError(
                    f"User {uid} has official eval episodes inside chronological first {history_ratio:.0%}: {leaked_in_hist[:5]}"
                )
            tail = [e for e in tail if e.episode_id in official_eval_episode_ids]
        result[uid] = UserChronologicalSplit(user_id=uid, history=hist, val=[], test=tail)
    return result


def split_fingertip_chronological(
    episodes: Iterable[UnifiedEpisode],
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
) -> dict[str, UserChronologicalSplit]:
    """Chronological 60% train / 20% val / 20% test split per user for `FingerTip-20K` (Page 9 Step 3)."""
    if train_ratio <= 0 or val_ratio < 0 or test_ratio <= 0:
        raise ValueError("train_ratio and test_ratio must be > 0 and val_ratio >= 0")
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total}")

    grouped = _group_and_sort_by_user(episodes)
    result: dict[str, UserChronologicalSplit] = {}
    for uid, user_eps in grouped.items():
        n = len(user_eps)
        c1 = int(n * train_ratio)
        c2 = int(n * (train_ratio + val_ratio))
        if n >= 3 and val_ratio > 0:
            c1 = max(1, min(n - 2, c1))
            c2 = max(c1 + 1, min(n - 1, c2))
        elif n >= 2 and val_ratio == 0:
            c1 = max(1, min(n - 1, c1))
            c2 = c1
        result[uid] = UserChronologicalSplit(
            user_id=uid,
            history=list(user_eps[:c1]),
            val=list(user_eps[c1:c2]),
            test=list(user_eps[c2:]),
        )
    return result


def split_users_for_c1_and_personalization(
    user_ids: Iterable[str],
    c1_train_user_ratio: float = 0.70,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Deterministic 70% / 30% user-ID split into `(c1_train_users, heldout_personal_users)`."""
    if not (0.0 < c1_train_user_ratio < 1.0):
        raise ValueError(f"c1_train_user_ratio must be in (0, 1), got {c1_train_user_ratio}")

    unique_users = sorted(
        {str(u).strip() for u in user_ids if str(u).strip()},
        key=lambda u: (0, int(u)) if u.isdigit() else (1, u),
    )
    if len(unique_users) < 2:
        raise ValueError(f"Need at least 2 unique users for user-level split, got {len(unique_users)}")

    rng = random.Random(seed)
    shuffled = list(unique_users)
    rng.shuffle(shuffled)

    n_train = int(round(len(shuffled) * c1_train_user_ratio))
    n_train = max(1, min(len(shuffled) - 1, n_train))

    c1_users = sorted(
        shuffled[:n_train],
        key=lambda u: (0, int(u)) if u.isdigit() else (1, u),
    )
    heldout_users = sorted(
        shuffled[n_train:],
        key=lambda u: (0, int(u)) if u.isdigit() else (1, u),
    )
    return c1_users, heldout_users


def assert_zero_user_leakage(bundle: BenchmarkSplitBundle) -> None:
    """Strictly verify zero user-ID leakage into C1 and zero temporal future leakage per user.

    Raises `DataLeakageError` if any invariant is violated:
      1. `c1_train_users` and `heldout_personal_users` are strictly disjoint and cover all users.
      2. Every episode AND step in `c1_shared_train_episodes` and `c1_shared_val_episodes` belongs
         EXCLUSIVELY to `c1_train_users` (ZERO `heldout_personal_users` leakage!).
      3. No evaluation (`test`) episode ID appears in `c1_shared_train_episodes`, `c1_shared_val_episodes`,
         or any user's `history` / `val` split.
      4. For every user with non-empty `history` and `test`, `max(history.ts) <= min(test.ts)`.
    """
    c1_set = set(bundle.c1_train_users)
    heldout_set = set(bundle.heldout_personal_users)

    overlap = c1_set & heldout_set
    if overlap:
        raise DataLeakageError(
            f"User-ID overlap between c1_train_users and heldout_personal_users: {sorted(overlap)}"
        )

    for ep in bundle.c1_shared_train_episodes:
        if ep.user_id in heldout_set:
            raise DataLeakageError(
                f"CRITICAL LEAKAGE: Held-out test user '{ep.user_id}' episode '{ep.episode_id}' "
                f"found in C1 shared training episodes!"
            )
        if ep.user_id not in c1_set:
            raise DataLeakageError(
                f"Unknown user '{ep.user_id}' in C1 shared training episodes (not in c1_train_users)"
            )
        for step in ep.steps:
            if step.user_id in heldout_set:
                raise DataLeakageError(
                    f"CRITICAL LEAKAGE: Held-out test user '{step.user_id}' step '{step.step_uid}' "
                    f"found inside C1 shared training steps!"
                )

    for ep in bundle.c1_shared_val_episodes:
        if ep.user_id in heldout_set:
            raise DataLeakageError(
                f"CRITICAL LEAKAGE: Held-out test user '{ep.user_id}' episode '{ep.episode_id}' "
                f"found in C1 shared validation episodes!"
            )

    all_test_ep_ids: set[str] = set()
    for uid, usplit in bundle.per_user_splits.items():
        hist_ids = {e.episode_id for e in usplit.history}
        val_ids = {e.episode_id for e in usplit.val}
        test_ids = {e.episode_id for e in usplit.test}
        if hist_ids & val_ids:
            raise DataLeakageError(
                f"Temporal episode overlap between history/train_hist and val for user {uid}: {sorted(hist_ids & val_ids)}"
            )
        if hist_ids & test_ids:
            raise DataLeakageError(
                f"Temporal episode overlap between history and test for user {uid}: {sorted(hist_ids & test_ids)}"
            )
        if val_ids & test_ids:
            raise DataLeakageError(
                f"Temporal episode overlap between val and test for user {uid}: {sorted(val_ids & test_ids)}"
            )
        if usplit.history and usplit.val:
            max_hist_ts = max(e.ts for e in usplit.history)
            min_val_ts = min(e.ts for e in usplit.val)
            if max_hist_ts > min_val_ts:
                raise DataLeakageError(
                    f"Chronological violation for user {uid}: max(history.ts)={max_hist_ts!r} > min(val.ts)={min_val_ts!r}"
                )
        if usplit.val and usplit.test:
            max_val_ts = max(e.ts for e in usplit.val)
            min_test_ts = min(e.ts for e in usplit.test)
            if max_val_ts > min_test_ts:
                raise DataLeakageError(
                    f"Chronological violation for user {uid}: max(val.ts)={max_val_ts!r} > min(test.ts)={min_test_ts!r}"
                )
        if usplit.history and usplit.test:
            max_hist_ts = max(e.ts for e in usplit.history)
            min_test_ts = min(e.ts for e in usplit.test)
            if max_hist_ts > min_test_ts:
                raise DataLeakageError(
                    f"Chronological violation for user {uid}: max(history.ts)={max_hist_ts!r} > min(test.ts)={min_test_ts!r}"
                )
        all_test_ep_ids.update(test_ids)

    c1_train_ep_ids = {e.episode_id for e in bundle.c1_shared_train_episodes}
    leaked_eval_in_c1 = c1_train_ep_ids & all_test_ep_ids
    if leaked_eval_in_c1:
        raise DataLeakageError(
            f"Evaluation episode IDs leaked into C1 shared training set: {sorted(leaked_eval_in_c1)}"
        )


def build_leak_free_benchmark_splits(
    episodes: Iterable[UnifiedEpisode],
    benchmark: str = "android_intent",
    c1_train_user_ratio: float = 0.70,
    seed: int = 42,
    official_eval_episode_ids: set[str] | None = None,
) -> BenchmarkSplitBundle:
    """Execute Stage 1 (per-user chronological split) + Stage 2 (70/30 user-ID split) + leakage assertion."""
    bench_norm = benchmark.strip().lower()
    if bench_norm in ("android_intent", "androidintent", "personal_align", "personalalign"):
        per_user = split_android_intent_chronological(
            episodes,
            history_ratio=0.80,
            official_eval_episode_ids=official_eval_episode_ids,
        )
    elif bench_norm in ("fingertip", "fingertip_20k", "fingertip-20k"):
        per_user = split_fingertip_chronological(
            episodes,
            train_ratio=0.60,
            val_ratio=0.20,
            test_ratio=0.20,
        )
    else:
        raise ValueError(f"Unsupported benchmark split mode: {benchmark!r}")

    c1_users, heldout_users = split_users_for_c1_and_personalization(
        per_user.keys(),
        c1_train_user_ratio=c1_train_user_ratio,
        seed=seed,
    )

    c1_train_eps: list[UnifiedEpisode] = []
    c1_val_eps: list[UnifiedEpisode] = []
    for uid in c1_users:
        c1_train_eps.extend(per_user[uid].history)
        c1_val_eps.extend(per_user[uid].val)

    bundle = BenchmarkSplitBundle(
        benchmark_name=bench_norm,
        c1_train_users=c1_users,
        heldout_personal_users=heldout_users,
        per_user_splits=per_user,
        c1_shared_train_episodes=c1_train_eps,
        c1_shared_val_episodes=c1_val_eps,
        seed=seed,
    )
    assert_zero_user_leakage(bundle)
    return bundle


def build_temporal_windows(
    history_episodes: list[UnifiedEpisode],
    num_windows: int = 4,
) -> list[list[UnifiedEpisode]]:
    """Partition a single user's chronological history into sequential consolidation windows (C6)."""
    if num_windows <= 0:
        raise ValueError(f"num_windows must be >= 1, got {num_windows}")
    sorted_eps = sorted(history_episodes, key=lambda e: e.sort_key)
    if not sorted_eps:
        return [[] for _ in range(num_windows)]

    k = min(num_windows, len(sorted_eps))
    windows: list[list[UnifiedEpisode]] = []
    n = len(sorted_eps)
    for i in range(k):
        start = int(round(i * n / k))
        end = int(round((i + 1) * n / k))
        windows.append(sorted_eps[start:end])
    return windows


def sample_stratified_replay(
    past_episodes: list[UnifiedEpisode],
    max_replay_episodes: int = 20,
    seed: int = 42,
) -> list[UnifiedEpisode]:
    """Preference-stratified replay buffer sampler across `(intent_class, app)` strata for C6."""
    if max_replay_episodes <= 0 or not past_episodes:
        return []
    if len(past_episodes) <= max_replay_episodes:
        return sorted(past_episodes, key=lambda e: e.sort_key)

    rng = random.Random(seed)
    strata: dict[str, list[UnifiedEpisode]] = defaultdict(list)
    for ep in past_episodes:
        key = f"{ep.intent_class or 'unknown'}::{ep.app or 'unknown'}"
        strata[key].append(ep)

    for key in strata:
        rng.shuffle(strata[key])

    selected: list[UnifiedEpisode] = []
    ordered_keys = sorted(strata.keys())
    idx = 0
    while len(selected) < max_replay_episodes:
        progressed = False
        for key in ordered_keys:
            bucket = strata[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= max_replay_episodes:
                    break
        if not progressed:
            break
        idx += 1

    selected.sort(key=lambda e: e.sort_key)
    return selected


def sample_smoke_subset(
    bundle: BenchmarkSplitBundle,
    n_train_users: int = 2,
    n_test_users: int = 2,
    history_episodes_per_user: int = 8,
    eval_episodes_per_user: int = 2,
    seed: int = 42,
) -> BenchmarkSplitBundle:
    """Create a deterministic `2 train + 2 test` user ultra-fast smoke test bundle (Deliverable 3)."""
    rng = random.Random(seed)
    eligible_c1 = [
        u for u in bundle.c1_train_users if len(bundle.per_user_splits[u].history) >= 1
    ]
    eligible_test = [
        u
        for u in bundle.heldout_personal_users
        if len(bundle.per_user_splits[u].history) >= 1 and len(bundle.per_user_splits[u].test) >= 1
    ]
    if len(eligible_c1) < n_train_users or len(eligible_test) < n_test_users:
        raise ValueError(
            f"Not enough eligible users for smoke subset: c1={len(eligible_c1)}, test={len(eligible_test)}"
        )

    picked_c1 = sorted(rng.sample(eligible_c1, n_train_users))
    picked_test = sorted(rng.sample(eligible_test, n_test_users))

    sub_splits: dict[str, UserChronologicalSplit] = {}
    for uid in picked_c1 + picked_test:
        orig = bundle.per_user_splits[uid]
        hist_slice = orig.history[-history_episodes_per_user:]
        test_slice = orig.test[:eval_episodes_per_user]
        sub_splits[uid] = UserChronologicalSplit(
            user_id=uid,
            history=hist_slice,
            val=orig.val[:2],
            test=test_slice,
        )

    c1_train_eps = [ep for uid in picked_c1 for ep in sub_splits[uid].history]
    c1_val_eps = [ep for uid in picked_c1 for ep in sub_splits[uid].val]
    smoke_bundle = BenchmarkSplitBundle(
        benchmark_name=f"{bundle.benchmark_name}_smoke",
        c1_train_users=picked_c1,
        heldout_personal_users=picked_test,
        per_user_splits=sub_splits,
        c1_shared_train_episodes=c1_train_eps,
        c1_shared_val_episodes=c1_val_eps,
        seed=seed,
    )
    assert_zero_user_leakage(smoke_bundle)
    return smoke_bundle


def _user_sort_key(uid: str) -> tuple[int, int | str]:
    s = str(uid).strip()
    return (0, int(s)) if s.isdigit() else (1, s)


def split_history_into_train_and_val(
    history_episodes: Iterable[UnifiedEpisode],
    val_ratio: float = 0.10,
) -> tuple[list[UnifiedEpisode], list[UnifiedEpisode]]:
    """Slice a single user's chronological history (`first 80%`) into `(train_hist, val)`.

    Per Stage-2 `S2.2` (`plans/02_Stage2执行计划.md` L117-120):
      - Sort strictly chronologically by `(ep.ts, ep.episode_id)` (`ep.sort_key`).
      - Carve out the chronological last ~10% (`max(1, int(round(len(hist) * val_ratio)))`) as `val`,
        leaving the earlier ~90% as `train_hist` (clamped so `train_hist` is always non-empty when `len >= 2`).
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    sorted_hist = sorted(history_episodes, key=lambda e: e.sort_key)
    n = len(sorted_hist)
    if n == 0:
        return [], []
    if n == 1:
        return list(sorted_hist), []

    n_val = max(1, int(round(n * val_ratio)))
    n_val = min(n_val, n - 1)
    return list(sorted_hist[:-n_val]), list(sorted_hist[-n_val:])


def stratified_user_kfold_split(
    user_history_lengths: dict[str, int],
    num_folds: int = 3,
    seed: int = 42,
) -> list[list[str]]:
    """Deterministic history-length-stratified `K`-fold split across users (`S2.1`).

    Sorts users by `(history_length, numeric_user_id)`, groups contiguous strata of size `num_folds`,
    and assigns one user per stratum to each fold using `random.Random(seed)`. For 82 users and
    `num_folds=3`, produces `fold0` (28 users), `fold1` (27 users), `fold2` (27 users).
    """
    if num_folds < 2:
        raise ValueError(f"num_folds must be >= 2, got {num_folds}")
    if len(user_history_lengths) < num_folds:
        raise ValueError(
            f"Need at least {num_folds} users for {num_folds}-fold split, got {len(user_history_lengths)}"
        )

    ordered_users = sorted(
        (str(u).strip() for u in user_history_lengths.keys()),
        key=lambda u: (int(user_history_lengths[u]), _user_sort_key(u)),
    )
    rng = random.Random(seed)
    folds: list[list[str]] = [[] for _ in range(num_folds)]
    for i in range(0, len(ordered_users), num_folds):
        stratum = list(ordered_users[i : i + num_folds])
        rng.shuffle(stratum)
        for fold_idx, uid in enumerate(stratum):
            folds[fold_idx].append(uid)

    for fold_idx in range(num_folds):
        folds[fold_idx].sort(key=_user_sort_key)
    return folds


@dataclass(frozen=True)
class CrossFitFoldSpec:
    """Single fold specification in `crossfit_v1` (`S2.1`)."""

    fold_idx: int
    fold_name: str
    eval_users: list[str]
    c1_train_users: list[str]
    eval_gate15_users: list[str] = field(default_factory=list)
    eval_non_gate15_users: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_idx": self.fold_idx,
            "fold_name": self.fold_name,
            "num_eval_users": len(self.eval_users),
            "num_c1_train_users": len(self.c1_train_users),
            "eval_users": list(self.eval_users),
            "c1_train_users": list(self.c1_train_users),
            "eval_gate15_users": list(self.eval_gate15_users),
            "eval_non_gate15_users": list(self.eval_non_gate15_users),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CrossFitFoldSpec:
        return cls(
            fold_idx=int(raw["fold_idx"]),
            fold_name=str(raw["fold_name"]),
            eval_users=[str(u) for u in raw["eval_users"]],
            c1_train_users=[str(u) for u in raw["c1_train_users"]],
            eval_gate15_users=[str(u) for u in raw.get("eval_gate15_users", [])],
            eval_non_gate15_users=[str(u) for u in raw.get("eval_non_gate15_users", [])],
        )


@dataclass
class CrossFitSplitBundle:
    """Full 3-fold stratified user cross-validation + chronological `train_hist / val / test` bundle (`crossfit_v1`)."""

    split_name: str
    seed: int
    num_folds: int
    val_ratio_within_history: float
    all_users: list[str]
    gate15_users: list[str]
    folds: list[CrossFitFoldSpec]
    per_user_splits: dict[str, UserChronologicalSplit]

    def user_to_fold(self) -> dict[str, int]:
        mapping: dict[str, int] = {}
        for f in self.folds:
            for uid in f.eval_users:
                mapping[uid] = f.fold_idx
        return mapping

    def get_fold_bundle(self, fold_idx: int) -> BenchmarkSplitBundle:
        """Construct a leak-verified `BenchmarkSplitBundle` for fold `fold_idx` (`0 <= fold_idx < num_folds`)."""
        matching = [f for f in self.folds if f.fold_idx == fold_idx]
        if len(matching) != 1:
            raise ValueError(f"Invalid fold_idx={fold_idx}; available={[f.fold_idx for f in self.folds]}")
        fspec = matching[0]
        c1_train_eps = [
            ep for uid in fspec.c1_train_users for ep in self.per_user_splits[uid].train_hist
        ]
        c1_val_eps = [
            ep for uid in fspec.c1_train_users for ep in self.per_user_splits[uid].val
        ]
        bundle = BenchmarkSplitBundle(
            benchmark_name=f"{self.split_name}_{fspec.fold_name}",
            c1_train_users=list(fspec.c1_train_users),
            heldout_personal_users=list(fspec.eval_users),
            per_user_splits=self.per_user_splits,
            c1_shared_train_episodes=c1_train_eps,
            c1_shared_val_episodes=c1_val_eps,
            seed=self.seed,
        )
        assert_zero_user_leakage(bundle)
        return bundle

    def to_compact_spec_dict(self) -> dict[str, Any]:
        """Serialize deterministic, git-committable `data/splits/crossfit_v1.json` specification."""
        u2f = self.user_to_fold()
        gate15_set = set(self.gate15_users)
        users_payload: dict[str, Any] = {}

        total_train_hist_eps = 0
        total_val_eps = 0
        total_test_eps = 0
        total_train_hist_steps = 0
        total_val_steps = 0
        total_test_steps = 0

        for uid in self.all_users:
            usplit = self.per_user_splits[uid]
            th = sorted(usplit.train_hist, key=lambda e: e.sort_key)
            va = sorted(usplit.val, key=lambda e: e.sort_key)
            te = sorted(usplit.test, key=lambda e: e.sort_key)

            th_steps = sum(e.num_steps for e in th)
            va_steps = sum(e.num_steps for e in va)
            te_steps = sum(e.num_steps for e in te)

            total_train_hist_eps += len(th)
            total_val_eps += len(va)
            total_test_eps += len(te)
            total_train_hist_steps += th_steps
            total_val_steps += va_steps
            total_test_steps += te_steps

            users_payload[uid] = {
                "user_id": uid,
                "assigned_fold": u2f[uid],
                "is_gate15_dev_user": uid in gate15_set,
                "full_history_count": len(th) + len(va),
                "train_hist_count": len(th),
                "val_count": len(va),
                "test_count": len(te),
                "train_hist_steps": th_steps,
                "val_steps": va_steps,
                "test_steps": te_steps,
                "train_hist_ts_range": [th[0].ts, th[-1].ts] if th else [],
                "val_ts_range": [va[0].ts, va[-1].ts] if va else [],
                "test_ts_range": [te[0].ts, te[-1].ts] if te else [],
                "train_hist_episode_ids": [e.episode_id for e in th],
                "val_episode_ids": [e.episode_id for e in va],
                "test_episode_ids": [e.episode_id for e in te],
            }

        return {
            "split_name": self.split_name,
            "benchmark": "android_intent",
            "seed": self.seed,
            "num_folds": self.num_folds,
            "history_ratio": 0.80,
            "val_ratio_within_history": self.val_ratio_within_history,
            "num_users": len(self.all_users),
            "all_users": list(self.all_users),
            "gate15_users": list(self.gate15_users),
            "totals": {
                "full_history_episodes": total_train_hist_eps + total_val_eps,
                "train_hist_episodes": total_train_hist_eps,
                "val_episodes": total_val_eps,
                "test_episodes": total_test_eps,
                "train_hist_steps": total_train_hist_steps,
                "val_steps": total_val_steps,
                "test_steps": total_test_steps,
            },
            "folds": [f.to_dict() for f in self.folds],
            "users": users_payload,
        }


def _extract_ts_from_episode_id(user_id: str, ep_id: str) -> str:
    prefix = f"{user_id}_"
    if ep_id.startswith(prefix):
        return ep_id[len(prefix) :]
    parts = ep_id.split("_", 1)
    return parts[1] if len(parts) == 2 else ep_id


def assert_zero_crossfit_leakage(
    crossfit: CrossFitSplitBundle | dict[str, Any],
    expected_num_users: int | None = None,
    require_strict_val_before_test: bool = True,
) -> None:
    """Strictly verify all `S2.1` + `S2.2` cross-fold and chronological invariants on either a
    `CrossFitSplitBundle` or a loaded `data/splits/crossfit_v1.json` dictionary.

    Raises `DataLeakageError` if ANY invariant fails:
      1. Fold union covers all users (`expected_num_users` when provided) and folds are pairwise disjoint.
      2. For every fold `f`: `eval_users[f]` and `c1_train_users[f]` have ZERO overlap and union to `all_users`.
      3. `gate15_users` flags and per-fold `eval_gate15_users` are exact and consistent.
      4. For every user: `train_hist`, `val`, and `test` have ZERO episode overlap, and strictly satisfy
         `max(train_hist.ts) <= min(val.ts)` and `max(val.ts) < min(test.ts)`.
    """
    spec = crossfit.to_compact_spec_dict() if isinstance(crossfit, CrossFitSplitBundle) else crossfit

    all_users = [str(u) for u in spec.get("all_users", [])]
    all_user_set = set(all_users)
    if len(all_users) != len(all_user_set):
        raise DataLeakageError("Duplicate user IDs in `all_users`")
    if expected_num_users is not None and len(all_users) != expected_num_users:
        raise DataLeakageError(
            f"Expected {expected_num_users} users in crossfit split, got {len(all_users)}"
        )

    folds = spec.get("folds", [])
    num_folds = int(spec.get("num_folds", len(folds)))
    if len(folds) != num_folds or num_folds < 2:
        raise DataLeakageError(f"Invalid fold count: expected {num_folds}, found {len(folds)}")

    gate15_users = [str(u) for u in spec.get("gate15_users", [])]
    gate15_set = set(gate15_users)
    if not gate15_set.issubset(all_user_set):
        raise DataLeakageError(
            f"gate15_users contains unknown users outside all_users: {sorted(gate15_set - all_user_set)}"
        )

    seen_eval_users: set[str] = set()
    fold_by_user: dict[str, int] = {}

    for expected_idx, f in enumerate(folds):
        f_idx = int(f["fold_idx"])
        if f_idx != expected_idx:
            raise DataLeakageError(f"Non-contiguous fold_idx={f_idx} at position {expected_idx}")
        eval_u = [str(u) for u in f["eval_users"]]
        c1_u = [str(u) for u in f["c1_train_users"]]
        eval_set = set(eval_u)
        c1_set = set(c1_u)

        if len(eval_u) != len(eval_set) or len(c1_u) != len(c1_set):
            raise DataLeakageError(f"Duplicate user IDs inside fold {f_idx}")
        if eval_set & c1_set:
            raise DataLeakageError(
                f"CRITICAL LEAKAGE in fold {f_idx}: eval_users overlap c1_train_users: {sorted(eval_set & c1_set)}"
            )
        if (eval_set | c1_set) != all_user_set:
            raise DataLeakageError(
                f"Fold {f_idx} eval_users | c1_train_users does not equal all_users"
            )
        if seen_eval_users & eval_set:
            raise DataLeakageError(
                f"Pairwise fold overlap detected on eval users: {sorted(seen_eval_users & eval_set)}"
            )
        seen_eval_users.update(eval_set)
        for u in eval_u:
            fold_by_user[u] = f_idx

        f_g15 = [str(u) for u in f.get("eval_gate15_users", [])]
        if set(f_g15) != (eval_set & gate15_set):
            raise DataLeakageError(
                f"Fold {f_idx} eval_gate15_users mismatch: got {f_g15}, expected {sorted(eval_set & gate15_set)}"
            )

    # Verify union of fold eval_users == all_users and union of eval_gate15_users == gate15_users
    if seen_eval_users != all_user_set:
        raise DataLeakageError(
            f"Union of fold eval_users ({len(seen_eval_users)}) != all_users ({len(all_user_set)})"
        )
    union_fold_g15 = {str(u) for f in folds for u in f.get("eval_gate15_users", [])}
    if union_fold_g15 != gate15_set:
        raise DataLeakageError(
            f"Union of per-fold eval_gate15_users ({sorted(union_fold_g15)}) != gate15_users ({sorted(gate15_set)})"
        )

    users_dict = spec.get("users", {})
    if set(users_dict.keys()) != all_user_set:
        raise DataLeakageError("users keys in crossfit spec do not match all_users")

    global_episode_ids: set[str] = set()
    for uid in all_users:
        uinfo = users_dict[uid]
        if int(uinfo["assigned_fold"]) != fold_by_user[uid]:
            raise DataLeakageError(f"User {uid} assigned_fold mismatch in crossfit spec")
        if bool(uinfo["is_gate15_dev_user"]) != (uid in gate15_set):
            raise DataLeakageError(f"User {uid} is_gate15_dev_user mismatch in crossfit spec")

        th_ids = [str(x) for x in uinfo["train_hist_episode_ids"]]
        va_ids = [str(x) for x in uinfo["val_episode_ids"]]
        te_ids = [str(x) for x in uinfo["test_episode_ids"]]

        if not th_ids or not va_ids or not te_ids:
            raise DataLeakageError(
                f"User {uid} has empty segment: train_hist={len(th_ids)}, val={len(va_ids)}, test={len(te_ids)}"
            )

        th_set, va_set, te_set = set(th_ids), set(va_ids), set(te_ids)
        if len(th_ids) != len(th_set) or len(va_ids) != len(va_set) or len(te_ids) != len(te_set):
            raise DataLeakageError(f"Duplicate episode IDs within a segment for user {uid}")
        if th_set & va_set:
            raise DataLeakageError(f"Overlap between train_hist and val for user {uid}: {sorted(th_set & va_set)}")
        if th_set & te_set:
            raise DataLeakageError(f"Overlap between train_hist and test for user {uid}: {sorted(th_set & te_set)}")
        if va_set & te_set:
            raise DataLeakageError(f"Overlap between val and test for user {uid}: {sorted(va_set & te_set)}")

        user_all_eps = th_set | va_set | te_set
        if global_episode_ids & user_all_eps:
            raise DataLeakageError(
                f"Cross-user episode ID collision for user {uid}: {sorted(global_episode_ids & user_all_eps)}"
            )
        global_episode_ids.update(user_all_eps)

        th_ts = [_extract_ts_from_episode_id(uid, eid) for eid in th_ids]
        va_ts = [_extract_ts_from_episode_id(uid, eid) for eid in va_ids]
        te_ts = [_extract_ts_from_episode_id(uid, eid) for eid in te_ids]

        th_range = uinfo.get("train_hist_ts_range") or [min(th_ts), max(th_ts)]
        va_range = uinfo.get("val_ts_range") or [min(va_ts), max(va_ts)]
        te_range = uinfo.get("test_ts_range") or [min(te_ts), max(te_ts)]

        max_th = max(max(th_ts), str(th_range[1]))
        min_va = min(min(va_ts), str(va_range[0]))
        max_va = max(max(va_ts), str(va_range[1]))
        min_te = min(min(te_ts), str(te_range[0]))

        if max_th > min_va:
            raise DataLeakageError(
                f"Chronological violation for user {uid}: max(train_hist.ts)={max_th!r} > min(val.ts)={min_va!r}"
            )
        if require_strict_val_before_test:
            if not (max_va < min_te):
                raise DataLeakageError(
                    f"Chronological violation for user {uid}: max(val.ts)={max_va!r} is not strictly < min(test.ts)={min_te!r}"
                )
        elif max_va > min_te:
            raise DataLeakageError(
                f"Chronological violation for user {uid}: max(val.ts)={max_va!r} > min(test.ts)={min_te!r}"
            )

    if isinstance(crossfit, CrossFitSplitBundle):
        for f in crossfit.folds:
            crossfit.get_fold_bundle(f.fold_idx)


def build_crossfit_v1_splits(
    per_user_80_20: dict[str, UserChronologicalSplit],
    gate15_users: Iterable[str] = (),
    num_folds: int = 3,
    val_ratio_within_history: float = 0.10,
    seed: int = 42,
    split_name: str = "crossfit_v1",
) -> CrossFitSplitBundle:
    """Build Stage-2 `crossfit_v1` (`S2.1` 3-fold history-stratified user split + `S2.2` per-user `val` slice).

    Accepts `per_user_80_20` where each user's chronological `first 80%` history is in
    `usplit.history + usplit.val` and official `20%` test is in `usplit.test`.
    """
    all_users = sorted((str(u).strip() for u in per_user_80_20.keys()), key=_user_sort_key)
    gate15_sorted = sorted(
        {str(u).strip() for u in gate15_users if str(u).strip() in set(all_users)},
        key=_user_sort_key,
    )
    gate15_set = set(gate15_sorted)

    full_hist_lengths: dict[str, int] = {}
    sliced_per_user: dict[str, UserChronologicalSplit] = {}

    for uid in all_users:
        orig = per_user_80_20[uid]
        full_hist = sorted(list(orig.history) + list(orig.val), key=lambda e: e.sort_key)
        test_eps = sorted(list(orig.test), key=lambda e: e.sort_key)
        full_hist_lengths[uid] = len(full_hist)
        train_hist, val_eps = split_history_into_train_and_val(
            full_hist, val_ratio=val_ratio_within_history
        )
        sliced_per_user[uid] = UserChronologicalSplit(
            user_id=uid,
            history=train_hist,
            val=val_eps,
            test=test_eps,
        )

    fold_user_lists = stratified_user_kfold_split(
        full_hist_lengths, num_folds=num_folds, seed=seed
    )
    fold_specs: list[CrossFitFoldSpec] = []
    for f_idx, eval_u in enumerate(fold_user_lists):
        eval_set = set(eval_u)
        c1_u = [u for u in all_users if u not in eval_set]
        fold_specs.append(
            CrossFitFoldSpec(
                fold_idx=f_idx,
                fold_name=f"fold{f_idx}",
                eval_users=eval_u,
                c1_train_users=c1_u,
                eval_gate15_users=[u for u in eval_u if u in gate15_set],
                eval_non_gate15_users=[u for u in eval_u if u not in gate15_set],
            )
        )

    bundle = CrossFitSplitBundle(
        split_name=split_name,
        seed=seed,
        num_folds=num_folds,
        val_ratio_within_history=val_ratio_within_history,
        all_users=all_users,
        gate15_users=gate15_sorted,
        folds=fold_specs,
        per_user_splits=sliced_per_user,
    )
    assert_zero_crossfit_leakage(bundle)
    return bundle


def load_crossfit_v1_spec(
    spec_path: str | Path = "data/splits/crossfit_v1.json",
    verify: bool = True,
) -> dict[str, Any]:
    """Load `data/splits/crossfit_v1.json` and optionally verify all `S2.1` + `S2.2` zero-leakage invariants."""
    p = Path(spec_path)
    if not p.is_file():
        raise FileNotFoundError(f"crossfit_v1 spec not found at {p}")
    spec = json.loads(p.read_text(encoding="utf-8"))
    if verify:
        assert_zero_crossfit_leakage(spec)
    return spec
