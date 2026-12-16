#!/usr/bin/env python3
"""Run specific Base-4B `format_fewshot` methods (`scripts/remote/run_s4_base_method.py`).

Must be a real `.py` file on disk so `vllm==0.16.0` `spawn` `EngineCore_DP0` imports `__main__` cleanly.
Writes directly to `<output_dir>/eval_logs/<slug>_steps.jsonl` across all 82 users (`7,915` steps),
matching `_worker_eval_base_4b` in `scripts/pipeline/run_s4_s5_g1_eval.py` 1-to-1!
"""

from __future__ import annotations

import os

from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minime.agent.prompts_s1 import format_user_profile_dict  # noqa: E402
from minime.baselines import (  # noqa: E402
    FullHistoryAgent,
    HIMAgent,
    LLMProfileAgent,
    RAGAgent,
    ZeroMemAgent,
)
from minime.data.loaders import load_user_profiles_csv  # noqa: E402
from minime.eval import evaluate_agent_on_episodes  # noqa: E402
from scripts.pipeline.run_gate_pilot import _is_completed_step_jsonl  # noqa: E402
from scripts.pipeline.run_s4_s5_g1_eval import (  # noqa: E402

    BASE_4B_METHODS,
    _build_arg_parser,
    _build_backend,
    _load_crossfit_spec,
    _load_eval_episodes_for_users,
    _load_or_build_leak_free_him_clusters,
    _load_train_hist_memory_for_users,
    _user_sort_key,
    enforce_preregistration_gate,
)



# MINIME_BASELINE_PROTOCOL=json: family-neutral baseline protocol for non-Qwen backbones:
# JSON action prompt ("legacy" mode) + grammar-constrained decoding. Default: Qwen3-VL format_fewshot, unconstrained.
_JSON = os.environ.get("MINIME_BASELINE_PROTOCOL", "format_fewshot").strip().lower() == "json"
_PM, _CD = ("legacy", True) if _JSON else ("format_fewshot", False)

def main() -> int:
    p = _build_arg_parser()
    p.add_argument("--methods", type=str, required=True, help="Comma-separated subset of BASE_4B_METHODS slugs")
    args = p.parse_args()

    enforce_preregistration_gate(args.split, args.preregistration_path)
    wanted = {m.strip() for m in args.methods.split(",") if m.strip()}
    selected_specs = [t for t in BASE_4B_METHODS if t[0] in wanted]
    if not selected_specs:
        raise ValueError(f"No valid BASE_4B_METHODS matched --methods={args.methods!r}")

    cf_dir = Path(args.crossfit_dir)
    relabel_dir = Path(args.relabel_dir)
    out_dir = Path(args.output_dir)
    spec = _load_crossfit_spec(args)

    all_users = sorted([str(u) for u in spec["all_users"]], key=_user_sort_key)
    eval_eps = _load_eval_episodes_for_users(cf_dir, relabel_dir, spec, all_users, args.split)
    _, hist_recs, _, hist_lens = _load_train_hist_memory_for_users(cf_dir, relabel_dir, spec, all_users)
    him_clusters = (
        _load_or_build_leak_free_him_clusters(args, spec, all_users, out_dir / "him_train_hist_clusters")
        if "him_agent_4b" in wanted
        else None
    )

    csv_profiles: dict[str, dict[str, str]] = {}
    if args.personal_align_root:
        prof_csv = Path(args.personal_align_root) / "samples" / "user_profile.csv"
        if prof_csv.is_file():
            csv_profiles = load_user_profiles_csv(prof_csv)

    logs_dir = out_dir / "eval_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    emb_name = None if args.execution_backend == "mock" else args.embedding_model

    be_holder: dict[str, Any] = {}

    def _get_be() -> Any:
        if "be" not in be_holder:
            be_holder["be"] = _build_backend(
                args,
                model_path=args.backbone,
                enable_lora=False,
                lora_registry=None,
                use_official_smart_resize=True,
            )
        return be_holder["be"]

    for slug, disp_name, storage_mb in selected_specs:
        step_log = logs_dir / f"{slug}_steps.jsonl"
        if _is_completed_step_jsonl(step_log, eval_eps) is not None:
            print(f"[BaseMethod] Skipping already-completed {slug}", flush=True)
            continue

        print(f"[BaseMethod] Starting {slug} ({len(eval_eps)} episodes)...", flush=True)
        be = _get_be()
        if slug == "zero_shot_4b":
            ag: Any = ZeroMemAgent(backbone_name=args.backbone, backend=be, constrained_decoding=_CD, prompt_mode=_PM)
        elif slug == "rag_topk_4b":
            ag = RAGAgent(backbone_name=args.backbone, backend=be, user_histories=hist_recs, top_k=5, constrained_decoding=_CD, prompt_mode=_PM)
        elif slug == "full_history_4b":
            ag = FullHistoryAgent(backbone_name=args.backbone, backend=be, user_histories=hist_recs, constrained_decoding=_CD, prompt_mode=_PM)
        elif slug == "llm_profile_4b":
            ag = LLMProfileAgent(backbone_name=args.backbone, backend=be, constrained_decoding=_CD, prompt_mode=_PM)
            for uid in all_users:
                hist_summary = ag.build_profile_from_episodes(uid, hist_recs[uid])
                if uid in csv_profiles:
                    demo = format_user_profile_dict(csv_profiles[uid])
                    ag.user_profiles[uid] = f"{demo}\n{hist_summary}" if demo != "None" else hist_summary
        else:
            ag = HIMAgent(backbone_name=args.backbone, backend=be, embedding_model_name=emb_name, constrained_decoding=_CD, prompt_mode=_PM)
            if him_clusters is not None:
                for uid in all_users:
                    ag.set_official_clusters(uid, him_clusters.get(uid, []))
            else:
                for uid in all_users:
                    ag.build_hierarchical_memory(uid, hist_recs[uid])

        ag.agent_name = disp_name
        ag.per_user_storage_mb = storage_mb
        evaluate_agent_on_episodes(
            agent=ag,
            eval_episodes=eval_eps,
            use_ambiguous_instruction=True,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=None,
            output_jsonl_path=step_log,
            eval_batch_size=args.eval_batch_size,
        )
        print(f"[BaseMethod] DONE {slug} -> {step_log}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
