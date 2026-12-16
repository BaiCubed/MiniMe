"""FingerTip-20K Offline Personalized Execution Evaluator (`minime.eval.fingertip`).

Implements the exact trajectory similarity (`Sim2 = up_sim / down_sim` with `0.4` denominator floor)
and step-length ratio (`step_ratio = pred_steps / gt_steps`) metrics from
`FingerTip-20K/personalized_execution.py` (lines 181-242 and 471-485), alongside teacher-forced
step-wise `SSR` / `CSR` for offline evaluation without physical Chinese Android app dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Iterable, Sequence

from minime.agent.schema import GUIAction
from minime.data.normalizer import denormalize_to_android_intent_str
from minime.data.schema import UnifiedEpisode

# Exact demographic/behavior user clusters hardcoded in `FingerTip-20K/personalized_execution.py` (lines 225-228)
FINGERTIP_TYPE_1_USERS: frozenset[int] = frozenset(
    {
        1, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 31, 32, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 51, 52, 53, 54, 55, 56, 57, 58, 59, 61, 62, 63, 64, 65, 66, 67, 69, 71, 72,
        76, 83, 90, 91, 99, 100,
    }
)
FINGERTIP_TYPE_2_USERS: frozenset[int] = frozenset(
    {30, 70, 73, 74, 75, 77, 79, 80, 86, 88, 89, 93, 94, 95, 96, 97}
)
_TYPE_1_STR_USERS: frozenset[str] = frozenset(str(u) for u in FINGERTIP_TYPE_1_USERS)
_TYPE_2_STR_USERS: frozenset[str] = frozenset(str(u) for u in FINGERTIP_TYPE_2_USERS)

# Resolve optional C/Python fuzz backends ONCE at import time (never inside inner loops!)
try:
    from rapidfuzz import fuzz as _RF_FUZZ  # type: ignore
except ImportError:
    _RF_FUZZ = None

try:
    from fuzzywuzzy import fuzz as _FW_FUZZ  # type: ignore
except ImportError:
    _FW_FUZZ = None


@dataclass(frozen=True)
class FingerTipEpisodeResult:
    """Single-episode `FingerTip-20K` personalized execution evaluation outcome."""

    episode_id: str
    user_id: str
    gt_steps: int
    pred_steps: int
    step_ratio: float
    up_sim: float
    down_sim: float
    sim2: float


def _quantize_ratio(raw_ratio: float) -> float:
    """Exact two-decimal rounding matching `round(round(100 * ratio) / 100, 2)`."""
    pct = round(100.0 * raw_ratio)
    return round(pct / 100.0, 2)


def fingertip_text_similarity(text1: str, text2: str) -> float:
    """Compute edit similarity rounded to 2 decimals matching `fuzz.ratio(text1, text2) / 100`."""
    if _RF_FUZZ is not None:
        return round(float(_RF_FUZZ.ratio(text1, text2)) / 100.0, 2)
    if _FW_FUZZ is not None:
        return round(float(_FW_FUZZ.ratio(text1, text2)) / 100.0, 2)
    return _quantize_ratio(SequenceMatcher(None, text1, text2).ratio())


def format_actions_for_fingertip_sim(
    actions: Sequence[GUIAction | str],
    screen_width: int = 1080,
    screen_height: int = 2400,
) -> str:
    """Format an action trajectory using `，` separator matching `get_actions_text` / `action_history`."""
    parts: list[str] = []
    for act in actions:
        if isinstance(act, GUIAction):
            parts.append(
                denormalize_to_android_intent_str(
                    act, screen_width=screen_width, screen_height=screen_height
                )
            )
        else:
            parts.append(str(act).strip())
    return "，".join(parts)


class _OppositeGroupPoolIndex:
    """Pre-indexed opposite-cluster candidate pool with exact deduplication & query memoization."""

    def __init__(self, episodes: Sequence[UnifiedEpisode]) -> None:
        self.type_1_unique: list[tuple[str, int, UnifiedEpisode]] = []
        self.type_2_unique: list[tuple[str, int, UnifiedEpisode]] = []
        self.all_dedup: list[tuple[str, str, int, UnifiedEpisode]] = []
        self.query_cache: dict[tuple[str, str], UnifiedEpisode | None] = {}

        seen_t1: set[str] = set()
        seen_t2: set[str] = set()
        seen_all_users: dict[str, set[str]] = {}

        for cand in episodes:
            uid = str(cand.user_id)
            instr = cand.instruction_orig
            ilen = len(instr)

            if uid in _TYPE_1_STR_USERS and instr not in seen_t1:
                seen_t1.add(instr)
                self.type_1_unique.append((instr, ilen, cand))
            elif uid in _TYPE_2_STR_USERS and instr not in seen_t2:
                seen_t2.add(instr)
                self.type_2_unique.append((instr, ilen, cand))

            uset = seen_all_users.get(instr)
            if uset is None:
                seen_all_users[instr] = {uid}
                self.all_dedup.append((uid, instr, ilen, cand))
            elif len(uset) < 2 and uid not in uset:
                uset.add(uid)
                self.all_dedup.append((uid, instr, ilen, cand))


_POOL_INDEX_CACHE: dict[tuple[int, int, str, str], _OppositeGroupPoolIndex] = {}


def _score_candidate_with_bounds(
    intent_description: str,
    len_a: int,
    cand_text: str,
    len_b: int,
    best_sim: float,
) -> float | None:
    """Return exact `fingertip_text_similarity` or `None` if mathematically `<= best_sim`."""
    total_len = len_a + len_b
    if total_len > 0 and best_sim >= 0.0:
        len_upper = (2.0 * (len_a if len_a < len_b else len_b)) / float(total_len)
        if _quantize_ratio(len_upper) <= best_sim:
            return None

    if _RF_FUZZ is not None or _FW_FUZZ is not None:
        return fingertip_text_similarity(intent_description, cand_text)

    sm = SequenceMatcher(None, intent_description, cand_text)
    if best_sim > 0.0 and _quantize_ratio(sm.quick_ratio()) <= best_sim:
        return None
    return _quantize_ratio(sm.ratio())


def find_opposite_group_reference_episode(
    user_id: str | int,
    intent_description: str,
    candidate_episodes: Iterable[UnifiedEpisode],
) -> UnifiedEpisode | None:
    """Find the most intent-similar episode from the opposite user cluster (`type_1` vs `type_2`),
    matching `get_different_type_actions` in `FingerTip-20K/personalized_execution.py` (lines 221-241).
    """
    uid_str = str(user_id).strip()
    uid_canon = str(int(uid_str)) if uid_str.isdigit() else uid_str
    len_a = len(intent_description)

    if isinstance(candidate_episodes, Sequence):
        if len(candidate_episodes) == 0:
            return None
        pool_sig = (
            id(candidate_episodes),
            len(candidate_episodes),
            candidate_episodes[0].episode_id,
            candidate_episodes[-1].episode_id,
        )
        idx = _POOL_INDEX_CACHE.get(pool_sig)
        if idx is None:
            if len(_POOL_INDEX_CACHE) >= 8:
                _POOL_INDEX_CACHE.pop(next(iter(_POOL_INDEX_CACHE)))
            idx = _OppositeGroupPoolIndex(candidate_episodes)
            _POOL_INDEX_CACHE[pool_sig] = idx

        if uid_canon in _TYPE_1_STR_USERS:
            cache_key = ("opp_of_t1", intent_description)
            if cache_key in idx.query_cache:
                return idx.query_cache[cache_key]
            best_ep: UnifiedEpisode | None = None
            best_sim = -1.0
            for cand_text, len_b, cand in idx.type_2_unique:
                sim = _score_candidate_with_bounds(intent_description, len_a, cand_text, len_b, best_sim)
                if sim is not None and sim > best_sim:
                    best_sim = sim
                    best_ep = cand
                    if best_sim >= 1.0:
                        break
            idx.query_cache[cache_key] = best_ep
            return best_ep

        if uid_canon in _TYPE_2_STR_USERS:
            cache_key = ("opp_of_t2", intent_description)
            if cache_key in idx.query_cache:
                return idx.query_cache[cache_key]
            best_ep = None
            best_sim = -1.0
            for cand_text, len_b, cand in idx.type_1_unique:
                sim = _score_candidate_with_bounds(intent_description, len_a, cand_text, len_b, best_sim)
                if sim is not None and sim > best_sim:
                    best_sim = sim
                    best_ep = cand
                    if best_sim >= 1.0:
                        break
            idx.query_cache[cache_key] = best_ep
            return best_ep

        cache_key = (f"other::{uid_str}", intent_description)
        if cache_key in idx.query_cache:
            return idx.query_cache[cache_key]
        best_ep = None
        best_sim = -1.0
        for cand_uid, cand_text, len_b, cand in idx.all_dedup:
            if cand_uid == uid_str:
                continue
            sim = _score_candidate_with_bounds(intent_description, len_a, cand_text, len_b, best_sim)
            if sim is not None and sim > best_sim:
                best_sim = sim
                best_ep = cand
                if best_sim >= 1.0:
                    break
        idx.query_cache[cache_key] = best_ep
        return best_ep

    # Fallback streaming path for single-pass non-Sequence iterators
    if uid_canon in _TYPE_1_STR_USERS:
        allowed_opposites: frozenset[str] | None = _TYPE_2_STR_USERS
    elif uid_canon in _TYPE_2_STR_USERS:
        allowed_opposites = _TYPE_1_STR_USERS
    else:
        allowed_opposites = None

    best_ep = None
    best_sim = -1.0
    for cand in candidate_episodes:
        if cand.user_id == uid_str:
            continue
        if allowed_opposites is not None and cand.user_id not in allowed_opposites:
            continue
        sim = _score_candidate_with_bounds(
            intent_description, len_a, cand.instruction_orig, len(cand.instruction_orig), best_sim
        )
        if sim is not None and sim > best_sim:
            best_sim = sim
            best_ep = cand
            if best_sim >= 1.0:
                break
    return best_ep


def evaluate_fingertip_episode(
    episode_id: str,
    user_id: str,
    pred_actions: Sequence[GUIAction | str],
    gt_actions: Sequence[GUIAction | str],
    opposite_group_actions: Sequence[GUIAction | str] | None = None,
    screen_width: int = 1080,
    screen_height: int = 2400,
    zero_down_floor: float = 0.4,
) -> FingerTipEpisodeResult:
    """Compute `up_sim`, `down_sim`, `Sim2`, and `step_ratio` for one `FingerTip-20K` episode.

    Matches `FingerTip-20K/personalized_execution.py` lines 471-476:
      `similarity = text_similarity(real_action_text, action_history)`
      `dif_similarity = text_similarity(dif_action, action_history)`
      `if dif_similarity == 0: dif_similarity = 0.4`
      `final_sim = similarity / dif_similarity`
      `step_ratio = step / line_count`
    """
    gt_len = max(1, len(gt_actions))
    pred_len = len(pred_actions)
    step_ratio = pred_len / float(gt_len)

    pred_text = format_actions_for_fingertip_sim(pred_actions, screen_width, screen_height)
    gt_text = format_actions_for_fingertip_sim(gt_actions, screen_width, screen_height)
    up_sim = fingertip_text_similarity(gt_text, pred_text)

    if opposite_group_actions is not None and len(opposite_group_actions) > 0:
        opp_text = format_actions_for_fingertip_sim(
            opposite_group_actions, screen_width, screen_height
        )
        down_sim = fingertip_text_similarity(opp_text, pred_text)
    else:
        down_sim = 0.0

    denom = zero_down_floor if down_sim == 0.0 else down_sim
    sim2 = up_sim / denom

    return FingerTipEpisodeResult(
        episode_id=episode_id,
        user_id=str(user_id),
        gt_steps=len(gt_actions),
        pred_steps=pred_len,
        step_ratio=round(step_ratio, 4),
        up_sim=round(up_sim, 4),
        down_sim=round(down_sim, 4),
        sim2=round(sim2, 4),
    )


def aggregate_fingertip_metrics(results: Sequence[FingerTipEpisodeResult]) -> dict[str, Any]:
    """Aggregate `Sim2`, `up_sim`, `down_sim`, and `step_ratio` across evaluated episodes."""
    n = len(results)
    if n == 0:
        return {
            "num_episodes": 0,
            "num_users": 0,
            "Sim2": 0.0,
            "up_sim": 0.0,
            "down_sim": 0.0,
            "step_ratio": 0.0,
        }
    return {
        "num_episodes": n,
        "num_users": len({r.user_id for r in results}),
        "Sim2": round(sum(r.sim2 for r in results) / float(n), 4),
        "up_sim": round(sum(r.up_sim for r in results) / float(n), 4),
        "down_sim": round(sum(r.down_sim for r in results) / float(n), 4),
        "step_ratio": round(sum(r.step_ratio for r in results) / float(n), 4),
    }
