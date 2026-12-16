"""Ask Router Calibration, Continual Retention, & Unified Agent Evaluation Runner (`minime.eval.ask_and_retention`).

Covers:
  1. **Table 3 (`C5 Ask Calibration`)**: `ask` Precision / Recall / F1, 3-way `infer`/`slot`/`ask`
     accuracy, Over-Asking Rate, Under-Asking Rate, and Expected Calibration Error (`ECE`).
  2. **Figure 4 (`C6 Continual Consolidation & Retention`)**: `AndroidControl` general GUI anchor
     step accuracy (`SSR`, `TypeAcc`), multi-window personalization `CSR` curve, and Backward Transfer (`BWT`).
  3. **Figure 2 & Table 4 (`Cost vs History Length` & Unified Batched Offline Runner)**: Executes any
     `BasePersonalizedGUIAgent` across `UnifiedEpisode` splits (supporting `agent.act_batch(...)` with
     `eval_batch_size=32` and strict `app_name=None` anti-oracle-leakage enforcement), writes structured
     JSONL step logs, and aggregates accuracy + token/latency/VRAM/storage metrics across history buckets.
"""

from __future__ import annotations

import os

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from minime.agent.base import BasePersonalizedGUIAgent
from minime.agent.schema import GUIAction, RouterDecision, parse_action
from minime.data.schema import UnifiedEpisode, UnifiedStep
from minime.eval.android_intent import (
    StepEvalOutcome,
    compute_android_intent_metrics,
    eval_step_android_intent,
)
from minime.eval.fingertip import (
    FingerTipEpisodeResult,
    aggregate_fingertip_metrics,
    evaluate_fingertip_episode,
    find_opposite_group_reference_episode,
)


def compute_ece(
    confidences: Sequence[float],
    correct_flags: Sequence[int | bool],
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (`ECE`) over `num_bins` equal-width `[0, 1]` intervals."""
    n = len(confidences)
    if n == 0 or len(correct_flags) != n:
        return 0.0
    if num_bins <= 0:
        raise ValueError("num_bins must be >= 1")

    bin_counts = [0] * num_bins
    bin_conf_sums = [0.0] * num_bins
    bin_acc_sums = [0.0] * num_bins

    for conf, corr in zip(confidences, correct_flags):
        c = max(0.0, min(1.0, float(conf)))
        b = min(num_bins - 1, int(c * num_bins))
        bin_counts[b] += 1
        bin_conf_sums[b] += c
        bin_acc_sums[b] += 1.0 if corr else 0.0

    ece = 0.0
    for b in range(num_bins):
        cnt = bin_counts[b]
        if cnt > 0:
            avg_conf = bin_conf_sums[b] / cnt
            avg_acc = bin_acc_sums[b] / cnt
            ece += (cnt / float(n)) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def compute_ask_calibration_metrics(
    pred_decisions: Sequence[str | RouterDecision],
    gt_decisions: Sequence[str | RouterDecision],
    pred_confidences: Sequence[float] | None = None,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute `ask` Precision, Recall, F1, Over-Asking Rate, 3-way accuracy, and `ECE` (Table 3)."""
    n = len(gt_decisions)
    if n == 0 or len(pred_decisions) != n:
        return {
            "num_samples": 0,
            "three_way_acc": 0.0,
            "ask_precision": 0.0,
            "ask_recall": 0.0,
            "ask_f1": 0.0,
            "over_ask_rate": 0.0,
            "under_ask_rate": 0.0,
            "ECE": 0.0,
        }

    preds = [d.value if isinstance(d, RouterDecision) else str(d).strip().lower() for d in pred_decisions]
    gts = [d.value if isinstance(d, RouterDecision) else str(d).strip().lower() for d in gt_decisions]

    exact_hits = [int(p == g) for p, g in zip(preds, gts)]
    three_way_acc = sum(exact_hits) / float(n)

    tp = sum(1 for p, g in zip(preds, gts) if p == "ask" and g == "ask")
    fp = sum(1 for p, g in zip(preds, gts) if p == "ask" and g != "ask")
    fn = sum(1 for p, g in zip(preds, gts) if p != "ask" and g == "ask")
    non_ask_gt = sum(1 for g in gts if g != "ask")
    ask_gt = sum(1 for g in gts if g == "ask")

    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    over_ask_rate = fp / float(non_ask_gt) if non_ask_gt > 0 else 0.0
    under_ask_rate = fn / float(ask_gt) if ask_gt > 0 else 0.0

    ece = 0.0
    if pred_confidences is not None and len(pred_confidences) == n:
        ece = compute_ece(pred_confidences, exact_hits, num_bins=num_bins)

    return {
        "num_samples": n,
        "three_way_acc": round(three_way_acc, 4),
        "ask_precision": round(precision, 4),
        "ask_recall": round(recall, 4),
        "ask_f1": round(f1, 4),
        "over_ask_rate": round(over_ask_rate, 4),
        "under_ask_rate": round(under_ask_rate, 4),
        "ECE": ece,
    }


def compute_continual_retention_metrics(
    window_csr_matrix: list[list[float]],
    anchor_step_accuracies: Sequence[float],
    base_anchor_accuracy: float | None = None,
) -> dict[str, Any]:
    """Compute continual consolidation & general retention metrics (Figure 4 & Hypothesis H5).

    `window_csr_matrix[t][i]` (for `0 <= i <= t < T`) is the CSR on window `i`'s test set
    after consolidating up through window `t`.
    Backward Transfer (`BWT`): `1/(T-1) * sum_{i=0}^{T-2} (R_{T-1, i} - R_{i, i})`.
    """
    T = len(window_csr_matrix)
    bwt = 0.0
    if T >= 2 and len(window_csr_matrix[-1]) >= T - 1:
        diffs: list[float] = []
        for i in range(T - 1):
            if len(window_csr_matrix[i]) > i:
                diffs.append(window_csr_matrix[-1][i] - window_csr_matrix[i][i])
        if diffs:
            bwt = sum(diffs) / float(len(diffs))

    final_avg_csr = (
        sum(window_csr_matrix[-1]) / float(len(window_csr_matrix[-1]))
        if T >= 1 and window_csr_matrix[-1]
        else 0.0
    )
    final_anchor_acc = float(anchor_step_accuracies[-1]) if anchor_step_accuracies else 0.0
    anchor_delta = (
        final_anchor_acc - float(base_anchor_accuracy)
        if base_anchor_accuracy is not None and anchor_step_accuracies
        else 0.0
    )
    return {
        "num_windows": T,
        "final_avg_CSR": round(final_avg_csr, 4),
        "backward_transfer_BWT": round(bwt, 4),
        "anchor_retention_curve": [round(float(x), 4) for x in anchor_step_accuracies],
        "final_anchor_SSR": round(final_anchor_acc, 4),
        "anchor_retention_delta": round(anchor_delta, 4),
    }


def _execute_step_requests(
    agent: BasePersonalizedGUIAgent,
    step_requests: list[dict[str, Any]],
    eval_batch_size: int = 32,
) -> list[tuple[str, dict[str, Any], float]]:
    """Dispatch `step_requests` via `agent.act_batch` (when available & `eval_batch_size > 1`)
    or sequential `agent.act`, returning `[(action_json, token_stats, latency_ms), ...]`.
    """
    if not step_requests:
        return []

    act_batch_fn = getattr(agent, "act_batch", None)
    if eval_batch_size > 1 and callable(act_batch_fn):
        results: list[tuple[str, dict[str, Any], float]] = []
        for start in range(0, len(step_requests), eval_batch_size):
            chunk = step_requests[start : start + eval_batch_size]
            chunk_out = act_batch_fn(chunk)
            if len(chunk_out) != len(chunk):
                raise RuntimeError(
                    f"agent.act_batch returned {len(chunk_out)} results for chunk of size {len(chunk)}"
                )
            results.extend(chunk_out)
        return results

    results = []
    prev_ep_id: str | None = None
    for req in step_requests:
        ep_id = req.get("episode_id")
        if ep_id != prev_ep_id or not req.get("history_actions"):
            agent.reset_episode()
            prev_ep_id = ep_id
        out = agent.act(
            instruction=req["instruction"],
            screen_history=req["screen_history"],
            user_id=req["user_id"],
            history_actions=req["history_actions"],
            app_name=req.get("app_name"),
            episode_id=ep_id,
        )
        results.append(out)
    return results


def evaluate_anchor_steps(
    agent: BasePersonalizedGUIAgent,
    anchor_steps: Sequence[UnifiedStep],
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate general GUI navigation retention on `AndroidControl` anchor steps.

    Never passes ground-truth `step.app` (`app_name=None`) so zero target-app oracle leakage occurs.
    """
    requests: list[dict[str, Any]] = [
        {
            "instruction": step.instruction_orig,
            "screen_history": [step.screenshot] if step.screenshot else [],
            "user_id": step.user_id,
            "history_actions": [],
            "app_name": None,
            "episode_id": step.episode_id,
        }
        for step in anchor_steps
    ]
    raw_preds = _execute_step_requests(agent, requests, eval_batch_size=eval_batch_size)

    outcomes: list[StepEvalOutcome] = []
    for step, (action_json, _, _) in zip(anchor_steps, raw_preds):
        pred_act = parse_action(action_json)
        t_match, sr, dist = eval_step_android_intent(pred_act, step.action)
        outcomes.append(
            StepEvalOutcome(
                episode_id=step.episode_id,
                step_idx=step.step_idx,
                user_id=step.user_id,
                type_match=t_match,
                step_success=sr,
                pred_action=pred_act,
                gt_action=step.action,
                norm_coord_distance=dist,
            )
        )
    metrics = compute_android_intent_metrics(outcomes)
    return {
        "num_anchor_steps": metrics["num_steps"],
        "anchor_SSR": metrics["SSR"],
        "anchor_TypeAcc": metrics["TypeAcc"],
    }


def _history_bucket_label(history_len: int) -> str:
    if history_len <= 25:
        return "001-025"
    if history_len <= 50:
        return "026-050"
    if history_len <= 100:
        return "051-100"
    if history_len <= 150:
        return "101-150"
    return "151+"


def evaluate_agent_on_episodes(
    agent: BasePersonalizedGUIAgent,
    eval_episodes: Iterable[UnifiedEpisode],
    use_ambiguous_instruction: bool = True,
    history_window: int = 2,
    user_history_lengths: dict[str, int] | None = None,
    reference_pool_for_fingertip: Sequence[UnifiedEpisode] | None = None,
    output_jsonl_path: str | Path | None = None,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    """Run unified teacher-forced evaluation over `UnifiedEpisode`s (batched when `agent.act_batch` exists).

    Guarantees:
      - `app_name=None` on every step so ground-truth target `step.app` never leaks on Step 0 (`desktop.jpg`).
      - Identical `StepEvalOutcome`, `FingerTipEpisodeResult`, `cost_vs_history_curve`, and step JSONL logs
        whether executed via `agent.act_batch` (`eval_batch_size > 1`) or sequential `agent.act`.
    """
    agent.reset_telemetry()
    # MINIME_EXPLICIT_INSTR=1 evaluates with the original (explicit) instructions
    if os.environ.get("MINIME_EXPLICIT_INSTR", "") == "1":
        use_ambiguous_instruction = False
    non_empty_episodes: list[UnifiedEpisode] = [ep for ep in eval_episodes if ep.steps]

    step_requests: list[dict[str, Any]] = []
    step_context: list[tuple[int, UnifiedEpisode, UnifiedStep, str, int, str]] = []

    for ep_pos, ep in enumerate(non_empty_episodes):
        hist_len = (user_history_lengths or {}).get(ep.user_id, 0)
        b_label = _history_bucket_label(hist_len)
        for step in ep.steps:
            prior_compact = ep.action_compact_history(step.step_idx, window=history_window)
            instruction = step.effective_instruction(use_ambiguous=use_ambiguous_instruction)
            step_requests.append(
                {
                    "instruction": instruction,
                    "screen_history": [step.screenshot] if step.screenshot else [],
                    "user_id": step.user_id,
                    "history_actions": prior_compact,
                    "app_name": None,
                    "episode_id": step.episode_id,
                }
            )
            step_context.append((ep_pos, ep, step, instruction, hist_len, b_label))

    raw_preds = _execute_step_requests(agent, step_requests, eval_batch_size=eval_batch_size)

    step_outcomes: list[StepEvalOutcome] = []
    ep_pred_map: dict[int, list[GUIAction]] = defaultdict(list)
    bucket_outcomes: dict[str, list[StepEvalOutcome]] = defaultdict(list)
    bucket_tokens: dict[str, list[int]] = defaultdict(list)
    bucket_latencies: dict[str, list[float]] = defaultdict(list)

    log_file = None
    if output_jsonl_path is not None:
        out_p = Path(output_jsonl_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        log_file = out_p.open("w", encoding="utf-8")

    try:
        for (ep_pos, ep, step, instruction, hist_len, b_label), (
            action_json,
            token_stats,
            latency_ms,
        ) in zip(step_context, raw_preds):
            pred_act = parse_action(action_json)
            ep_pred_map[ep_pos].append(pred_act)

            t_match, sr, dist = eval_step_android_intent(pred_act, step.action)
            outcome = StepEvalOutcome(
                episode_id=step.episode_id,
                step_idx=step.step_idx,
                user_id=step.user_id,
                type_match=t_match,
                step_success=sr,
                pred_action=pred_act,
                gt_action=step.action,
                intent_class=step.intent_class or ep.intent_class,
                norm_coord_distance=dist,
            )
            step_outcomes.append(outcome)
            bucket_outcomes[b_label].append(outcome)
            bucket_tokens[b_label].append(int(token_stats["total_tokens"]))
            bucket_latencies[b_label].append(float(latency_ms))

            if log_file is not None:
                log_record = {
                    "agent_name": agent.agent_name,
                    "backbone_name": agent.backbone_name,
                    "user_id": step.user_id,
                    "episode_id": step.episode_id,
                    "step_idx": step.step_idx,
                    "history_episodes_count": hist_len,
                    "instruction": instruction,
                    "gt_action": step.action.to_dict(),
                    "pred_action": pred_act.to_dict(),
                    "type_match": t_match,
                    "step_success": sr,
                    "norm_coord_distance": round(dist, 4) if dist is not None else None,
                    **token_stats,
                    "latency_ms": round(latency_ms, 3),
                }
                log_file.write(json.dumps(log_record, ensure_ascii=False) + "\n")
    finally:
        if log_file is not None:
            log_file.close()

    ft_results: list[FingerTipEpisodeResult] = []
    for ep_pos, ep in enumerate(non_empty_episodes):
        ep_pred_actions = ep_pred_map[ep_pos]
        ep_gt_actions = [s.action for s in ep.steps]
        opp_actions: list[GUIAction] | None = None
        if reference_pool_for_fingertip:
            opp_ep = find_opposite_group_reference_episode(
                ep.user_id, ep.instruction_orig, reference_pool_for_fingertip
            )
            if opp_ep is not None and opp_ep.steps:
                opp_actions = [s.action for s in opp_ep.steps]

        ft_results.append(
            evaluate_fingertip_episode(
                episode_id=ep.episode_id,
                user_id=ep.user_id,
                pred_actions=ep_pred_actions,
                gt_actions=ep_gt_actions,
                opposite_group_actions=opp_actions,
                screen_width=ep.steps[0].screen_width,
                screen_height=ep.steps[0].screen_height,
            )
        )

    ai_metrics = compute_android_intent_metrics(step_outcomes)
    ft_metrics = aggregate_fingertip_metrics(ft_results)
    cost_summary = agent.get_cost_summary()

    curve: dict[str, dict[str, Any]] = {}
    for b_label in sorted(bucket_outcomes.keys()):
        b_outs = bucket_outcomes[b_label]
        b_toks = bucket_tokens[b_label]
        b_lats = bucket_latencies[b_label]
        b_ai = compute_android_intent_metrics(b_outs)
        curve[b_label] = {
            "num_steps": b_ai["num_steps"],
            "num_episodes": b_ai["num_episodes"],
            "CSR": b_ai["CSR"],
            "SSR": b_ai["SSR"],
            "mean_total_tokens": round(sum(b_toks) / float(len(b_toks)), 2) if b_toks else 0.0,
            "mean_latency_ms": round(sum(b_lats) / float(len(b_lats)), 3) if b_lats else 0.0,
        }

    return {
        "agent_name": agent.agent_name,
        "backbone_name": agent.backbone_name,
        "android_intent": ai_metrics,
        "fingertip": ft_metrics,
        "efficiency": cost_summary,
        "cost_vs_history_curve": curve,
    }
