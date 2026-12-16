"""AndroidIntent (`ACL26-PersonalAlign`) Offline Metric Evaluator (`minime.eval.android_intent`).

Implements the exact step-level (`SSR`, `TypeAcc`) and episode-level (`CSR` — Cumulative Success Rate
with exponential step-decay weights `alpha=0.6`) evaluation formulas from
`ACL26-PersonalAlign/src/eval_execution/utils.py` (`eval_action`, `make_weights`, `compute_CSR`).

Works in pure Python stdlib (zero numpy requirement) while producing bit-identical floating-point
results to the official NumPy reference implementation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
import math
from typing import Any, Iterable

from minime.agent.schema import ActionType, GUIAction, parse_action
from minime.data.normalizer import normalize_fingertip_or_android_intent_action


@dataclass(frozen=True)
class StepEvalOutcome:
    """Single-step evaluation result on `AndroidIntent`."""

    episode_id: str
    step_idx: int
    user_id: str
    type_match: int
    step_success: int
    pred_action: GUIAction
    gt_action: GUIAction
    intent_class: str | None = None
    norm_coord_distance: float | None = None


def make_csr_weights(length: int, mode: str = "exp", alpha: float = 0.6) -> list[float]:
    """Compute step weights `w_0 .. w_{L-1}` matching `ACL26-PersonalAlign/src/eval_execution/utils.py`.

    In `exp` mode (default, `alpha=0.6`):
      `raw_k = exp(-alpha * k)`, `w_k = raw_k / sum(raw) * L`
    so `sum(w) == L`, giving early personalization steps (such as app selection and navigation entry)
    higher weight while preserving total episode mass `L`.
    """
    if length <= 0:
        return []
    if mode == "linear":
        return [float(length - k) + 1.0 for k in range(length)]
    if mode == "exp":
        raw = [math.exp(-alpha * k) for k in range(length)]
        total = sum(raw)
        return [(r / total) * float(length) for r in raw]
    if mode == "uniform":
        return [1.0 for _ in range(length)]
    raise ValueError(f"Unsupported CSR weight mode: {mode!r}")


def _coerce_gui_action(
    act: GUIAction | dict[str, Any] | str,
    screen_width: int = 1080,
    screen_height: int = 2400,
    coords_normalized: bool = True,
) -> GUIAction:
    if isinstance(act, GUIAction):
        return act
    if isinstance(act, (dict, str)):
        try:
            return parse_action(act)
        except Exception:
            parsed, _ = normalize_fingertip_or_android_intent_action(
                act,
                screen_width=screen_width,
                screen_height=screen_height,
                coords_already_normalized=coords_normalized,
            )
            return parsed
    raise TypeError(f"Cannot coerce {type(act).__name__} into GUIAction")


def eval_step_android_intent(
    pred: GUIAction | dict[str, Any] | str | None,
    gt: GUIAction | dict[str, Any] | str,
    coord_threshold: float = 0.14,
    text_threshold: float = 0.70,
    strict_click_vs_long_press: bool = False,
    official_dsl_type_similarity: bool = True,
    case_sensitive_open_app: bool = False,
) -> tuple[int, int, float | None]:
    """Evaluate a single predicted action against ground truth in `[0, 1000]` normalized space.

    Returns `(type_match, step_success, normalized_distance_or_none)`:
      - `click` / `long_press`: `relative_distance = hypot(x1 - x2, y1 - y2) / 1000.0 < 0.14`
        (Note: official `ACL26-PersonalAlign` treats `click` and `long_click` in the same family
        unless `strict_click_vs_long_press=True`).
      - `swipe` (`scroll`): `pred.direction == gt.direction`.
      - `open_app`: bidirectional substring containment (`gt_app in pred_app or pred_app in gt_app`).
      - `type`: `SequenceMatcher` ratio >= `0.70` (on `type(text='...')` per official code when
        `official_dsl_type_similarity=True`, or raw `.text` otherwise).
      - `back`, `home`, `wait`, `finish`: exact `action_type` match.
      - `ask_user`: exact `action_type == 'ask_user'` when `gt` is `ask_user`, else `(0, 0)`.
    """
    gt_act = _coerce_gui_action(gt)
    if pred is None:
        return 0, 0, None
    try:
        pred_act = _coerce_gui_action(pred)
    except Exception:
        return 0, 0, None

    gt_t = gt_act.action_type
    pr_t = pred_act.action_type

    if gt_t in (
        ActionType.BACK.value,
        ActionType.HOME.value,
        ActionType.WAIT.value,
        ActionType.FINISH.value,
        ActionType.ASK_USER.value,
    ):
        matched = int(pr_t == gt_t)
        return matched, matched, None

    if gt_t == ActionType.OPEN_APP.value:
        if pr_t != ActionType.OPEN_APP.value:
            return 0, 0, None
        g_app = (gt_act.app_name or "").strip()
        p_app = (pred_act.app_name or "").strip()
        if not case_sensitive_open_app:
            g_app = g_app.lower()
            p_app = p_app.lower()
        if not g_app or not p_app:
            return 1, 0, None
        sr = 1 if (g_app in p_app or p_app in g_app) else 0
        return 1, sr, None

    if gt_t == ActionType.SWIPE.value:
        if pr_t != ActionType.SWIPE.value:
            return 0, 0, None
        sr = 1 if (gt_act.direction == pred_act.direction) else 0
        return 1, sr, None

    if gt_t in (ActionType.CLICK.value, ActionType.LONG_PRESS.value):
        if strict_click_vs_long_press:
            if pr_t != gt_t:
                return 0, 0, None
        else:
            if pr_t not in (ActionType.CLICK.value, ActionType.LONG_PRESS.value):
                return 0, 0, None
        if pred_act.x is None or pred_act.y is None or gt_act.x is None or gt_act.y is None:
            return 1, 0, None
        dist = math.hypot(float(pred_act.x - gt_act.x), float(pred_act.y - gt_act.y)) / 1000.0
        sr = 1 if dist < coord_threshold else 0
        return 1, sr, dist

    if gt_t == ActionType.TYPE.value:
        if pr_t != ActionType.TYPE.value:
            return 0, 0, None
        if official_dsl_type_similarity:
            s_pred = f"type(text='{pred_act.text or ''}')"
            s_gt = f"type(text='{gt_act.text or ''}')"
        else:
            s_pred = pred_act.text or ""
            s_gt = gt_act.text or ""
        sim = SequenceMatcher(None, s_pred, s_gt).ratio()
        sr = 1 if sim >= text_threshold else 0
        return 1, sr, None

    return 0, 0, None


def compute_csr_from_outcomes(
    outcomes: Iterable[StepEvalOutcome],
    mode: str = "exp",
    alpha: float = 0.6,
) -> float:
    """Compute Cumulative Success Rate (`CSR`) across episodes exactly per `ACL26-PersonalAlign`."""
    episodes: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for out in outcomes:
        episodes[out.episode_id].append((out.step_idx, out.step_success))

    if not episodes:
        return 0.0

    total_correct = 0.0
    total_weight = 0.0
    for ep_steps in episodes.values():
        ep_sorted = sorted(ep_steps, key=lambda x: x[0])
        L = len(ep_sorted)
        weights = make_csr_weights(L, mode=mode, alpha=alpha)
        for (_, sr), w in zip(ep_sorted, weights):
            total_correct += float(sr) * w
            total_weight += w

    return (total_correct / total_weight) if total_weight > 0.0 else 0.0


def compute_android_intent_metrics(
    outcomes: list[StepEvalOutcome],
    mode: str = "exp",
    alpha: float = 0.6,
) -> dict[str, Any]:
    """Compute full `AndroidIntent` offline metrics (`CSR`, `SSR`, `TypeAcc`, `StrictEpisodeSR`, breakdowns)."""
    n = len(outcomes)
    if n == 0:
        return {
            "num_steps": 0,
            "num_episodes": 0,
            "num_users": 0,
            "CSR": 0.0,
            "SSR": 0.0,
            "TypeAcc": 0.0,
            "StrictEpisodeSR": 0.0,
            "Step0OpenAppRate": 0.0,
            "Step0AppAcc": 0.0,
            "InnerTextTypeSSR": 0.0,
            "by_intent_class": {},
            "by_user": {},
        }

    csr = compute_csr_from_outcomes(outcomes, mode=mode, alpha=alpha)
    ssr = sum(o.step_success for o in outcomes) / float(n)
    type_acc = sum(o.type_match for o in outcomes) / float(n)

    step0_outs = [o for o in outcomes if o.step_idx == 0 and o.gt_action.action_type == ActionType.OPEN_APP.value]
    step0_open_rate = (
        sum(1 for o in step0_outs if o.pred_action.action_type == ActionType.OPEN_APP.value) / float(len(step0_outs))
        if step0_outs
        else 0.0
    )
    step0_app_acc = (
        sum(o.step_success for o in step0_outs) / float(len(step0_outs))
        if step0_outs
        else 0.0
    )

    gt_type_outs = [o for o in outcomes if o.gt_action.action_type == ActionType.TYPE.value]
    inner_type_hits = 0
    for o in gt_type_outs:
        _, sr_inner, _ = eval_step_android_intent(
            o.pred_action, o.gt_action, official_dsl_type_similarity=False
        )
        inner_type_hits += sr_inner
    inner_type_ssr = inner_type_hits / float(len(gt_type_outs)) if gt_type_outs else 0.0

    by_ep: dict[str, list[StepEvalOutcome]] = defaultdict(list)
    by_class: dict[str, list[StepEvalOutcome]] = defaultdict(list)
    by_user: dict[str, list[StepEvalOutcome]] = defaultdict(list)
    for o in outcomes:
        by_ep[o.episode_id].append(o)
        if o.intent_class:
            by_class[o.intent_class].append(o)
        by_user[o.user_id].append(o)

    strict_ep_hits = sum(1 for steps in by_ep.values() if all(s.step_success == 1 for s in steps))
    strict_ep_sr = strict_ep_hits / float(len(by_ep))

    class_metrics = {
        cls_name: {
            "num_steps": len(cls_outs),
            "num_episodes": len({x.episode_id for x in cls_outs}),
            "CSR": round(compute_csr_from_outcomes(cls_outs, mode=mode, alpha=alpha), 4),
            "SSR": round(sum(x.step_success for x in cls_outs) / float(len(cls_outs)), 4),
        }
        for cls_name, cls_outs in sorted(by_class.items())
    }

    user_metrics = {
        uid: {
            "num_steps": len(u_outs),
            "num_episodes": len({x.episode_id for x in u_outs}),
            "CSR": round(compute_csr_from_outcomes(u_outs, mode=mode, alpha=alpha), 4),
            "SSR": round(sum(x.step_success for x in u_outs) / float(len(u_outs)), 4),
        }
        for uid, u_outs in sorted(by_user.items(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else kv[0]))
    }

    return {
        "num_steps": n,
        "num_episodes": len(by_ep),
        "num_users": len(by_user),
        "CSR": round(csr, 4),
        "SSR": round(ssr, 4),
        "TypeAcc": round(type_acc, 4),
        "StrictEpisodeSR": round(strict_ep_sr, 4),
        "Step0OpenAppRate": round(step0_open_rate, 4),
        "Step0AppAcc": round(step0_app_acc, 4),
        "InnerTextTypeSSR": round(inner_type_ssr, 4),
        "by_intent_class": class_metrics,
        "by_user": user_metrics,
    }
