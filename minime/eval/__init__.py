"""MiniMe Offline Benchmark & Efficiency Evaluators (`minime.eval`).

Exports:
  - `AndroidIntent` (`ACL26-PersonalAlign`): `CSR` (exponential `alpha=0.6`), `SSR`, `TypeAcc`, `StrictEpisodeSR`
  - `FingerTip-20K`: `Sim2` (`up_sim / down_sim` with `0.4` zero-floor), `step_ratio`
  - `C5 Ask Calibration`: `ask` Precision/Recall/F1, Over-Asking Rate, `ECE`
  - `C6 Retention`: `AndroidControl` anchor `SSR`, `BWT`, and `evaluate_agent_on_episodes` runner
"""

from __future__ import annotations

from minime.eval.android_intent import (
    StepEvalOutcome,
    compute_android_intent_metrics,
    compute_csr_from_outcomes,
    eval_step_android_intent,
    make_csr_weights,
)
from minime.eval.ask_and_retention import (
    compute_ask_calibration_metrics,
    compute_continual_retention_metrics,
    compute_ece,
    evaluate_agent_on_episodes,
    evaluate_anchor_steps,
)
from minime.eval.fingertip import (
    FINGERTIP_TYPE_1_USERS,
    FINGERTIP_TYPE_2_USERS,
    FingerTipEpisodeResult,
    aggregate_fingertip_metrics,
    evaluate_fingertip_episode,
    find_opposite_group_reference_episode,
    fingertip_text_similarity,
    format_actions_for_fingertip_sim,
)
from minime.eval.parity import (
    compare_step_jsonl_parity,
    official_reference_eval_action,
)

__all__ = [
    "FINGERTIP_TYPE_1_USERS",
    "FINGERTIP_TYPE_2_USERS",
    "FingerTipEpisodeResult",
    "StepEvalOutcome",
    "aggregate_fingertip_metrics",
    "compare_step_jsonl_parity",
    "compute_android_intent_metrics",
    "compute_ask_calibration_metrics",
    "compute_continual_retention_metrics",
    "compute_csr_from_outcomes",
    "compute_ece",
    "eval_step_android_intent",
    "evaluate_agent_on_episodes",
    "evaluate_anchor_steps",
    "evaluate_fingertip_episode",
    "find_opposite_group_reference_episode",
    "fingertip_text_similarity",
    "format_actions_for_fingertip_sim",
    "make_csr_weights",
    "official_reference_eval_action",
]
