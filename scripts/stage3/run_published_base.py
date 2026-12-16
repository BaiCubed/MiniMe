#!/usr/bin/env python3
"""Stage-3 training-free published baselines (Mobile-Agent-E, AWM) on the plain backbone.

Same protocol as `scripts/remote/run_s4_base_method.py` (format_fewshot prompt, unconstrained
decoding, memory built strictly from train_hist). Writes <output_dir>/eval_logs/<slug>_steps.jsonl.
"""

from __future__ import annotations

import os

from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minime.baselines.stage3_published import AWMAgent, MobileAgentEAgent  # noqa: E402
from minime.eval import evaluate_agent_on_episodes  # noqa: E402
from scripts.pipeline.run_gate_pilot import _is_completed_step_jsonl  # noqa: E402
from scripts.pipeline.run_s4_s5_g1_eval import (  # noqa: E402

    _build_arg_parser,
    _build_backend,
    _load_crossfit_spec,
    _load_eval_episodes_for_users,
    _load_train_hist_memory_for_users,
    _user_sort_key,
    enforce_preregistration_gate,
)

METHODS = {"mobile_agent_e": "Mobile-Agent-E", "awm": "AWM"}



# MINIME_BASELINE_PROTOCOL=json: family-neutral baseline protocol for non-Qwen backbones:
# JSON action prompt ("legacy" mode) + grammar-constrained decoding. Default: Qwen3-VL format_fewshot, unconstrained.
_JSON = os.environ.get("MINIME_BASELINE_PROTOCOL", "format_fewshot").strip().lower() == "json"
_PM, _CD = ("legacy", True) if _JSON else ("format_fewshot", False)

def main() -> int:
    p = _build_arg_parser()
    p.add_argument("--methods", type=str, required=True)
    p.add_argument("--slug-suffix", type=str, default="_4b")
    args = p.parse_args()
    if args.split == "test":
        enforce_preregistration_gate(args.split, args.preregistration_path)
    wanted = [m.strip() for m in args.methods.split(",") if m.strip()]
    spec = _load_crossfit_spec(args)
    users = sorted([str(u) for u in spec["all_users"]], key=_user_sort_key)
    cf_dir, relabel_dir = Path(args.crossfit_dir), Path(args.relabel_dir)
    eval_eps = _load_eval_episodes_for_users(cf_dir, relabel_dir, spec, users, args.split)
    _, hist_recs, _, hist_lens = _load_train_hist_memory_for_users(cf_dir, relabel_dir, spec, users)
    logs_dir = Path(args.output_dir) / "eval_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    be: Any = None
    for m in wanted:
        slug = f"{m}{args.slug_suffix}"
        step_log = logs_dir / f"{slug}_steps.jsonl"
        if _is_completed_step_jsonl(step_log, eval_eps) is not None:
            continue
        if be is None:
            be = _build_backend(args, model_path=args.backbone, enable_lora=False, lora_registry=None,
                                use_official_smart_resize=True)
        if m == "mobile_agent_e":
            ag: Any = MobileAgentEAgent(backbone_name=args.backbone, backend=be, prompt_mode=_PM, constrained_decoding=_CD)
            for uid in users:
                ag.evolve_from_history(uid, hist_recs[uid])
        elif m == "awm":
            ag = AWMAgent(backbone_name=args.backbone, backend=be, prompt_mode=_PM, constrained_decoding=_CD)
            for uid in users:
                ag.induce_workflows(uid, hist_recs[uid])
        else:
            raise ValueError(m)
        ag.agent_name = f"{METHODS[m]} ({args.backbone.split('/')[-1]})"
        evaluate_agent_on_episodes(
            agent=ag, eval_episodes=eval_eps, use_ambiguous_instruction=True,
            user_history_lengths=hist_lens, reference_pool_for_fingertip=None,
            output_jsonl_path=step_log, eval_batch_size=args.eval_batch_size,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
