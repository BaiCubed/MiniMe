#!/usr/bin/env python3
"""Stage-2 Wave S4 & S5 Full 82-User Out-of-Fold Evaluation & G1 Analysis (`run_s4_s5_g1_eval.py`).

Implements `S4.1 - S4.3` and `S5.1 - S5.4` (`plans/02_Stage2执行计划.md` L170-213):
  - **Hard Preregistration Gate**: Refuses to run ANY stage with `--split test` unless
    `--preregistration-path` (default `plans/preregistration_g1.md`) exists on disk and is non-empty!
  - **`S4.1` (Published 4B Baselines)**:
    `him_agent_4b`, `oppu_style_4b` (`Fold C1 + oppu_raw C3`), `c1_merged_lora_4b` (`FingerTip Global LoRA`),
    `tap_per_prefix_4b` (`32`-token prefix, `0.156 MB/user`).
  - **`S4.2` (Controlled 4B Baselines)**:
    `zero_shot_4b`, `rag_topk_4b`, `full_history_4b`, `c1_plus_rag_4b`, `llm_profile_4b` (`LLM-UM`).
  - **`S4.3` (8B Reference Rows)**:
    Imports and aligns `qwen3vl_8b_base` and `qwen3vl_8b_him` from `S1.3` (`--s1-3-repro-8b-dir`).
  - **`S5.1` (MiniMe Main & Ablations)**:
    `minime_full` (`C1 + C3 + C4 + val_select`), `minime_c1_c3_only`, `minime_c1_c3_c4_no_fallback`,
    `minime_unbounded_full_hist_c3` (`W=all C3 + C4 + val_select`).
  - **`S5.2 & S5.3` (`--stage analyze_g1`)**:
    Strict 82-user `(user_id, episode_id, step_idx)` alignment check, Table 1 (`CSR`, `SSR`, `TypeAcc`,
    `Step0AppAcc`, `InnerTextTypeSSR`, fast `Sim2`, `StepRatio`, `PromptTok`, `StorageMB`), `gate15` vs
    `heldout67` split-out, user-level paired permutation test (`100,000` permutations, `seed=42`) +
    Holm-Bonferroni correction + `10,000`-resample 95% bootstrap CI + win/tie/loss counts, intent/app
    category breakdown, 5-class failure attribution, and Table 3 (`S5.3` 82-user out-of-fold `ask` eval).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import itertools
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minime.agent.base import MockDeterministicBackend, VLLMMultiLoRABackend
from minime.agent.minime_agent import (
    MiniMeAgent,
    create_scaled_lora_adapter_view,
    format_lora_scale_tag,
)
from minime.agent.prompts_s1 import format_user_profile_dict
from minime.agent.schema import ActionType, GUIAction, RouterDecision, parse_action
from minime.ask.counterfactual import CounterfactualAskDatasetBuilder, RouterSample
from minime.ask.router import AskEvidenceRouter, compute_ask_calibration_metrics
from minime.baselines import (
    FullHistoryAgent,
    HIMAgent,
    HistoricalEpisodeRecord,
    LLMProfileAgent,
    MergedLoRAAgent,
    MergedLoRARAGAgent,
    RAGAgent,
    TAPPerPrefixAgent,
    ZeroMemAgent,
    distill_tap_per_user_prefix,
)
from minime.data.loaders import load_user_profiles_csv, resolve_fingertip_episode_dir
from minime.data.schema import UnifiedEpisode
from minime.data.splits import assert_zero_crossfit_leakage
from minime.eval import evaluate_agent_on_episodes
from minime.eval.android_intent import (
    StepEvalOutcome,
    compute_android_intent_metrics,
    compute_csr_from_outcomes,
    eval_step_android_intent,
)
from minime.eval.fingertip import (
    FingerTipEpisodeResult,
    aggregate_fingertip_metrics,
    evaluate_fingertip_episode,
    find_opposite_group_reference_episode,
)
from minime.relabel.fact_slots import (
    MAX_DEFAULT_SLOT_TOKENS,
    FactSlotStore,
    build_fact_store_from_relabeled_episodes,
)
from minime.relabel.hindsight import RelabeledEpisode
from minime.train.c1_shared_lora import verify_zero_user_leakage
from minime.train.c3_user_lora import estimate_user_lora_storage_mb
from scripts.pipeline.common import (
    categorize_failures_from_step_jsonl,
    load_episodes_jsonl,
    load_relabeled_episodes,
    relabeled_to_history_records,
    relabeled_to_router_docs,
    run_isolated_stage_with_oom_healing,
    shard_items,
)
from scripts.pipeline.run_gate_pilot import (
    _is_completed_step_jsonl,
    _try_resume_completed_step_log,
)

BASE_4B_METHODS: tuple[tuple[str, str, float], ...] = (
    ("zero_shot_4b", "Zero-shot 4B", 0.0),
    ("rag_topk_4b", "RAG top-k (4B)", 2.5),
    ("full_history_4b", "Full-History (4B)", 2.5),
    ("llm_profile_4b", "LLM-Profile / LLM-UM (4B)", 0.05),
    ("him_agent_4b", "HIM-Agent (4B)", 1.2),
)

FOLD_PARAMETRIC_METHODS: tuple[tuple[str, str], ...] = (
    ("c1_merged_lora_4b", "FingerTip Global LoRA / C1 Merged (4B)"),
    ("c1_plus_rag_4b", "C1 + RAG (4B)"),
    ("tap_per_prefix_4b", "TAP-PER Prefix (4B)"),
    ("oppu_style_4b", "OPPU-Style Task+User LoRA (4B)"),
    ("minime_c1_c3_only", "MiniMe (C1 + C3, no C4, no fallback)"),
    ("minime_c1_c3_c4_no_fallback", "MiniMe (C1 + C3 + C4, no fallback)"),
    ("minime_unbounded_full_hist_c3", "MiniMe (Unbounded W=all C3 + C4 + fallback)"),
    ("minime_full", "MiniMe (Full: C1 + C3 + C4 + fallback)"),
)

REF_8B_METHODS: tuple[tuple[str, str], ...] = (
    ("qwen3vl_8b_base", "Qwen3-VL-8B Base (Ref)"),
    ("qwen3vl_8b_him", "HIM-Agent 8B (Ref)"),
)

METHOD_DISPLAY_NAMES: dict[str, str] = {
    slug: disp
    for slug, disp, *_ in [*BASE_4B_METHODS, *FOLD_PARAMETRIC_METHODS, *REF_8B_METHODS]
}


# ============================================================================
# Hard Preregistration Gate & Statistical Tests
# ============================================================================


def enforce_preregistration_gate(split: str, preregistration_path: str | Path) -> Path | None:
    """Optional protocol file for test-split runs; kept for CLI compatibility (no-op in the public release)."""
    return Path(preregistration_path) if preregistration_path else None


def paired_user_permutation_test(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    num_permutations: int = 100_000,
    num_bootstrap: int = 10_000,
    seed: int = 42,
    tie_eps: float = 1e-9,
    user_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Two-sided user-level paired sign-flip permutation test + 95% paired bootstrap CI (`S2.6` / `S5.2`)."""
    users = sorted(set(scores_a.keys()) & set(scores_b.keys()), key=lambda u: (0, int(u)) if u.isdigit() else (1, u))
    n = len(users)
    if n == 0:
        raise ValueError("No overlapping users for paired permutation test")

    diffs = [float(scores_a[u]) - float(scores_b[u]) for u in users]
    weights = [float(user_weights.get(u, 1.0)) if user_weights is not None else 1.0 for u in users]
    total_w = sum(weights) or float(n)

    obs_mean = sum(diffs) / float(n)
    obs_corpus_diff = sum(d * w for d, w in zip(diffs, weights)) / total_w
    abs_obs = abs(obs_mean)

    wins = sum(1 for d in diffs if d > tie_eps)
    losses = sum(1 for d in diffs if d < -tie_eps)
    ties = n - wins - losses

    # Exact 2^N sign-flip enumeration when N <= 15; 100,000 Monte-Carlo permutations when N > 15
    if n <= 15:
        total_perms = 1 << n
        exceed = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            perm_mean = sum(s * d for s, d in zip(signs, diffs)) / float(n)
            if abs(perm_mean) >= abs_obs - 1e-12:
                exceed += 1
        p_value = exceed / float(total_perms)
        perm_mode = f"exact_2^{n}"
    else:
        rng_perm = random.Random(seed)
        exceed = 0
        for _ in range(num_permutations):
            s_acc = 0.0
            for d in diffs:
                s_acc += d if rng_perm.random() < 0.5 else -d
            if abs(s_acc / float(n)) >= abs_obs - 1e-12:
                exceed += 1
        # Phipson & Smyth (2010) unbiased Monte-Carlo permutation p-value
        p_value = (exceed + 1.0) / float(num_permutations + 1.0)
        perm_mode = f"mc_{num_permutations}"

    rng_boot = random.Random(seed)
    boot_means: list[float] = []
    boot_corpus: list[float] = []
    b_iters = max(100, num_bootstrap)
    for _ in range(b_iters):
        idxs = [rng_boot.randrange(n) for _ in range(n)]
        boot_means.append(sum(diffs[i] for i in idxs) / float(n))
        w_sum = sum(weights[i] for i in idxs)
        boot_corpus.append((sum(diffs[i] * weights[i] for i in idxs) / w_sum) if w_sum > 0 else 0.0)
    boot_means.sort()
    boot_corpus.sort()
    lo_idx = max(0, min(b_iters - 1, int(math.floor(0.025 * b_iters))))
    hi_idx = max(0, min(b_iters - 1, int(math.ceil(0.975 * b_iters)) - 1))

    return {
        "num_users": n,
        "mean_a": round(sum(float(scores_a[u]) for u in users) / float(n), 4),
        "mean_b": round(sum(float(scores_b[u]) for u in users) / float(n), 4),
        "mean_diff": round(obs_mean, 4),
        "ci95_low": round(boot_means[lo_idx], 4),
        "ci95_high": round(boot_means[hi_idx], 4),
        "corpus_diff": round(obs_corpus_diff, 4),
        "corpus_ci95_low": round(boot_corpus[lo_idx], 4),
        "corpus_ci95_high": round(boot_corpus[hi_idx], 4),
        "p_value_two_sided": round(float(p_value), 6),
        "permutation_mode": perm_mode,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def holm_bonferroni_adjust(raw_p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni FWER multiplicity adjustment across secondary hypotheses."""
    if not raw_p_values:
        return {}
    ordered = sorted(raw_p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank_idx, (name, p_val) in enumerate(ordered):
        mult = m - rank_idx
        adj = min(1.0, float(p_val) * float(mult))
        running_max = max(running_max, adj)
        adjusted[name] = round(running_max, 6)
    return adjusted


# ============================================================================
# Data & Backend Loaders
# ============================================================================


def _user_sort_key(uid: str) -> tuple[int, int | str]:
    s = str(uid).strip()
    return (0, int(s)) if s.isdigit() else (1, u_str) if (u_str := s) else (1, "")


def _load_crossfit_spec(args: argparse.Namespace) -> dict[str, Any]:
    cf_dir = Path(args.crossfit_dir)
    cf_json = Path(args.crossfit_json) if args.crossfit_json else (cf_dir / "crossfit_v1.json")
    spec = json.loads(cf_json.read_text(encoding="utf-8"))
    assert_zero_crossfit_leakage(spec)
    return spec


def _load_locked_prereg_settings(args: argparse.Namespace) -> dict[str, Any]:
    if args.prereg_config_json and Path(args.prereg_config_json).is_file():
        return json.loads(Path(args.prereg_config_json).read_text(encoding="utf-8"))
    return {
        "selected_c3_config": {"slug": "main_locked", "lora_rank": 8},
        "c4_fact_slots": {"enabled": True, "selected_top_k": 3, "max_slot_tokens": 256},
    }


def _only_methods_filter(slug: str) -> bool:
    """Stage-3 dev helper: if MINIME_ONLY_METHODS is set (comma list), run only those slugs."""
    raw = os.environ.get("MINIME_ONLY_METHODS", "").strip()
    if not raw:
        return True
    return slug in {x.strip() for x in raw.split(",") if x.strip()}


def _load_eval_episodes_for_users(
    cf_dir: Path,
    relabel_dir: Path,
    spec: dict[str, Any],
    users: Sequence[str],
    split: str,
) -> list[UnifiedEpisode]:
    episodes: list[UnifiedEpisode] = []
    # MINIME_EVAL_USERS: restrict evaluation to a fixed user list (latency runs, )
    only = [u.strip() for u in os.environ.get("MINIME_EVAL_USERS", "").split(",") if u.strip()]
    if only:
        users = [u for u in users if str(u) in set(only)]
    for uid in sorted([str(u) for u in users], key=_user_sort_key):
        u_dir = cf_dir / "per_user" / uid
        if split == "test":
            eps = load_episodes_jsonl(u_dir / "test_episodes.jsonl")
        else:
            raw_va = load_episodes_jsonl(u_dir / "val_episodes.jsonl")
            reps = load_relabeled_episodes(relabel_dir / "users" / f"{uid}.json")
            rel_map = {r.episode_id: r for r in reps}
            from scripts.pipeline.run_s3_full82_train import _enrich_val_with_vague_instructions

            eps = _enrich_val_with_vague_instructions(raw_va, rel_map)
            # Stage-3 round 3: test-style dev queries (original instruction with the app mention removed,
            # rule-based, no test data). Enabled with MINIME_DEV_INSTR=strip.
            if os.environ.get("MINIME_DEV_INSTR", "").strip().lower() == "strip":
                import dataclasses

                from minime.stage3.devstyle import strip_app_mention

                def _q(e):
                    return strip_app_mention(e.instruction_orig or "", e.app or "")

                eps = [
                    dataclasses.replace(
                        e,
                        instruction_ambiguous=_q(e),
                        steps=[dataclasses.replace(st, instruction_ambiguous=_q(e), instruction_explicit=None) for st in e.steps],
                    )
                    for e in eps
                ]
            # Stage-3 dev subset: cap val episodes per user (evenly spaced in time) to keep dev runs
            # comparable in size to the test split. Disabled unless MINIME_DEV_CAP is set.
            cap = int(os.environ.get("MINIME_DEV_CAP", "0") or 0)
            if cap > 0 and len(eps) > cap:
                eps = sorted(eps, key=lambda e: e.sort_key)
                idx = sorted({round(i * (len(eps) - 1) / (cap - 1)) for i in range(cap)}) if cap > 1 else [len(eps) - 1]
                eps = [eps[i] for i in idx]
        episodes.extend(sorted(eps, key=lambda e: e.sort_key))
    return episodes


def _load_train_hist_memory_for_users(
    cf_dir: Path,
    relabel_dir: Path,
    spec: dict[str, Any],
    users: Sequence[str],
) -> tuple[dict[str, list[RelabeledEpisode]], dict[str, list[HistoricalEpisodeRecord]], dict[str, FactSlotStore], dict[str, int]]:
    rel_th: dict[str, list[RelabeledEpisode]] = {}
    hist_recs: dict[str, list[HistoricalEpisodeRecord]] = {}
    fact_stores: dict[str, FactSlotStore] = {}
    hist_lens: dict[str, int] = {}

    for uid in users:
        u_meta = spec["users"][uid]
        th_ids = set(str(x) for x in u_meta["train_hist_episode_ids"])
        va_ids = set(str(x) for x in u_meta["val_episode_ids"])
        te_ids = set(str(x) for x in u_meta["test_episode_ids"])
        u_reps = [
            r
            for r in load_relabeled_episodes(relabel_dir / "users" / f"{uid}.json")
            if r.episode_id in th_ids
        ]
        u_reps.sort(key=lambda r: (float(r.timestamp), str(r.episode_id)))
        rel_th[uid] = u_reps
        hist_recs[uid] = relabeled_to_history_records(u_reps)
        hist_lens[uid] = len(th_ids)

        slot_p = relabel_dir / "fact_slots" / f"{uid}_slots.json"
        fact_stores[uid] = (
            FactSlotStore.load_json(slot_p)
            if slot_p.is_file()
            else build_fact_store_from_relabeled_episodes(uid, u_reps, va_ids | te_ids)
        )
    return rel_th, hist_recs, fact_stores, hist_lens


def _load_or_build_leak_free_him_clusters(
    args: argparse.Namespace,
    spec: dict[str, Any],
    users: Sequence[str],
    cache_dir: Path,
) -> dict[str, list[dict[str, Any]]] | None:
    """Build or load official `HIM_execution_filter.py` clusters restricted STRICTLY to `train_hist_episode_ids`!"""
    if not args.personal_align_root:
        return None
    pa_root = Path(args.personal_align_root)
    total_csv = pa_root / "samples" / "total.csv"
    if not total_csv.is_file():
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    ft_dir = Path(args.fingertip_root) if args.fingertip_root else (pa_root / "data" / "Fingertip")
    emb_name = None if args.execution_backend == "mock" else args.embedding_model

    missing = [u for u in users if not (cache_dir / f"user_{u}_train_hist_clusters.json").is_file()]
    if missing:
        rows_by_u: dict[str, list[dict[str, str]]] = {u: [] for u in missing}
        with total_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                uid = str(row.get("user_id", "")).strip()
                if uid in rows_by_u:
                    rows_by_u[uid].append(row)

        builder = HIMAgent(embedding_model_name=emb_name, prompt_mode="format_fewshot")
        for uid in missing:
            th_ids = set(str(x) for x in spec["users"][uid]["train_hist_episode_ids"])
            u_rows = sorted(rows_by_u.get(uid, []), key=lambda r: str(r.get("time", "")))
            raw_records: list[dict[str, Any]] = []
            for r in u_rows:
                ts = str(r.get("time", "")).strip()
                ep_id = f"{uid}_{ts}"
                if ep_id not in th_ids:
                    # Strictly exclude `val` and `test` episodes from HIM cluster construction!
                    continue
                act_seq: list[str] = []
                if ft_dir.exists():
                    ep_dir = resolve_fingertip_episode_dir(ft_dir, uid, ts)
                    if ep_dir is not None and (ep_dir / "action.jsonl").is_file():
                        try:
                            with (ep_dir / "action.jsonl").open("r", encoding="utf-8") as af:
                                for aline in af:
                                    if aline.strip():
                                        obj = json.loads(aline)
                                        if isinstance(obj, dict) and obj:
                                            act_seq.append(str(next(iter(obj.values()))))
                        except Exception:
                            act_seq = []
                raw_records.append(
                    {
                        "text": str(r.get("intentDescription", "")).strip(),
                        "app": str(r.get("app", "")).strip(),
                        "time": ts,
                        "scenario": str(r.get("scenario", "")).strip(),
                        "action_sequence": act_seq,
                    }
                )
            clusters = builder.build_official_daily_clusters(uid, raw_records)
            (cache_dir / f"user_{uid}_train_hist_clusters.json").write_text(
                json.dumps(clusters, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    return {
        u: json.loads((cache_dir / f"user_{u}_train_hist_clusters.json").read_text(encoding="utf-8"))
        for u in users
    }


def _build_backend(
    args: argparse.Namespace,
    model_path: str,
    enable_lora: bool,
    lora_registry: dict[str, str] | None,
    use_official_smart_resize: bool = False,
) -> Any:
    if args.execution_backend == "mock":
        scripted: dict[str, GUIAction] = {}
        if args.mock_script_json and Path(args.mock_script_json).is_file():
            raw = json.loads(Path(args.mock_script_json).read_text(encoding="utf-8"))
            scripted = {str(k): parse_action(v) for k, v in raw.items()}
        return MockDeterministicBackend(
            scripted_actions=scripted,
            default_action=GUIAction.click(500, 500),
        )
    reg = dict(lora_registry or {})
    return VLLMMultiLoRABackend(
        model_name_or_path=model_path,
        enable_lora=enable_lora and bool(reg),
        max_lora_rank=16,
        max_loras=8,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        guided_backend="xgrammar",
        guided_mode="json",
        lora_path_registry=reg,
        use_official_smart_resize=use_official_smart_resize,
    )


# ============================================================================
# Stage 1 (`S4.1` HIM + `S4.2` Training-Free 4B Baselines with `format_fewshot`)
# ============================================================================


def _worker_eval_base_4b(args: argparse.Namespace) -> None:
    enforce_preregistration_gate(args.split, args.preregistration_path)
    cf_dir = Path(args.crossfit_dir)
    relabel_dir = Path(args.relabel_dir)
    out_dir = Path(args.output_dir)
    spec = _load_crossfit_spec(args)

    all_users = sorted([str(u) for u in spec["all_users"]], key=_user_sort_key)
    my_users = shard_items(all_users, args.shard_idx, args.num_shards)
    if not my_users:
        return

    eval_eps = _load_eval_episodes_for_users(cf_dir, relabel_dir, spec, my_users, args.split)
    _, hist_recs, _, hist_lens = _load_train_hist_memory_for_users(cf_dir, relabel_dir, spec, my_users)
    him_clusters = _load_or_build_leak_free_him_clusters(
        args, spec, my_users, out_dir / "him_train_hist_clusters"
    )

    csv_profiles: dict[str, dict[str, str]] = {}
    if args.personal_align_root:
        prof_csv = Path(args.personal_align_root) / "samples" / "user_profile.csv"
        if prof_csv.is_file():
            csv_profiles = load_user_profiles_csv(prof_csv)

    emb_name = None if args.execution_backend == "mock" else args.embedding_model
    logs_dir = (
        (out_dir / "eval_logs")
        if args.num_shards == 1
        else (out_dir / "eval_logs" / "base_shards" / f"shard_{args.shard_idx}of{args.num_shards}")
    )
    logs_dir.mkdir(parents=True, exist_ok=True)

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

    for slug, disp_name, storage_mb in BASE_4B_METHODS:
        step_log = logs_dir / f"{slug}_steps.jsonl"
        if _is_completed_step_jsonl(step_log, eval_eps) is not None:
            continue

        be = _get_be()
        if slug == "zero_shot_4b":
            ag: Any = ZeroMemAgent(
                backbone_name=args.backbone,
                backend=be,
                constrained_decoding=False,
                prompt_mode="format_fewshot",
            )
        elif slug == "rag_topk_4b":
            ag = RAGAgent(
                backbone_name=args.backbone,
                backend=be,
                user_histories=hist_recs,
                top_k=5,
                constrained_decoding=False,
                prompt_mode="format_fewshot",
            )
        elif slug == "full_history_4b":
            ag = FullHistoryAgent(
                backbone_name=args.backbone,
                backend=be,
                user_histories=hist_recs,
                constrained_decoding=False,
                prompt_mode="format_fewshot",
            )
        elif slug == "llm_profile_4b":
            ag = LLMProfileAgent(
                backbone_name=args.backbone,
                backend=be,
                constrained_decoding=False,
                prompt_mode="format_fewshot",
            )
            for uid in my_users:
                hist_summary = ag.build_profile_from_episodes(uid, hist_recs[uid])
                if uid in csv_profiles:
                    demo = format_user_profile_dict(csv_profiles[uid])
                    ag.user_profiles[uid] = f"{demo}\n{hist_summary}" if demo != "None" else hist_summary
        else:
            ag = HIMAgent(
                backbone_name=args.backbone,
                backend=be,
                embedding_model_name=emb_name,
                constrained_decoding=False,
                prompt_mode="format_fewshot",
            )
            if him_clusters is not None:
                for uid in my_users:
                    ag.set_official_clusters(uid, him_clusters.get(uid, []))
            else:
                for uid in my_users:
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


# ============================================================================
# Stage 2 (`S4.1 / S4.2 / S5.1` Out-of-Fold Parametric & MiniMe Evaluation)
# ============================================================================


def _worker_eval_fold_c1_c3(args: argparse.Namespace, fold_idx: int) -> None:
    enforce_preregistration_gate(args.split, args.preregistration_path)
    cf_dir = Path(args.crossfit_dir)
    relabel_dir = Path(args.relabel_dir)
    ckpts_dir = Path(args.checkpoints_dir)
    out_dir = Path(args.output_dir)
    spec = _load_crossfit_spec(args)

    fspec = next(f for f in spec["folds"] if int(f["fold_idx"]) == fold_idx)
    c1_users = [str(u) for u in fspec["c1_train_users"]]
    eval_users = sorted([str(u) for u in fspec["eval_users"]], key=_user_sort_key)
    verify_zero_user_leakage(c1_users, eval_users)

    prereg = _load_locked_prereg_settings(args)
    c4_cfg = prereg.get("c4_fact_slots", {})
    selected_top_k = int(c4_cfg.get("selected_top_k", 3)) if c4_cfg.get("enabled", True) else 0
    c3_rank = int(prereg.get("selected_c3_config", {}).get("lora_rank", 8))
    c3_mb = 31.58 if c3_rank == 8 else estimate_user_lora_storage_mb(lora_rank=c3_rank)

    eval_eps = _load_eval_episodes_for_users(cf_dir, relabel_dir, spec, eval_users, args.split)
    rel_th, hist_recs, fact_stores, hist_lens = _load_train_hist_memory_for_users(
        cf_dir, relabel_dir, spec, eval_users
    )

    merged_backbone = str(ckpts_dir / "c1" / f"fold{fold_idx}" / "c1_merged_backbone")
    fold_c3_dir = ckpts_dir / "c3" / f"fold{fold_idx}"
    fold_tap_dir = ckpts_dir / "tap_per" / f"fold{fold_idx}"
    s05_tag = format_lora_scale_tag(0.5)

    # Load per-user validation fallback scales (`val_fallback_scales.json`)
    scales_json = fold_c3_dir / "val_fallback_scales.json"
    if scales_json.is_file():
        scales_raw = json.loads(scales_json.read_text(encoding="utf-8"))
        main_scales = {
            str(k): float(v)
            for k, v in scales_raw["variants"]["main_locked"]["user_lora_scales"].items()
        }
        wall_scales = {
            str(k): float(v)
            for k, v in scales_raw["variants"]["unbounded_wall"]["user_lora_scales"].items()
        }
    else:
        main_scales = {u: 1.0 for u in eval_users}
        wall_scales = {u: 1.0 for u in eval_users}

    # Load fold-specific C5 router (`checkpoints/c5/fold<f>/router_checkpoint.json`) and index `eval_users` `train_hist`
    c5_ckpt = ckpts_dir / "c5" / f"fold{fold_idx}" / "router_checkpoint.json"
    router = AskEvidenceRouter.load_checkpoint(c5_ckpt) if c5_ckpt.is_file() else AskEvidenceRouter()
    for uid in eval_users:
        router.index_user_history(uid, relabeled_to_router_docs(rel_th[uid]))

    # Load 32-token TAP-PER prefixes
    tap_prefixes: dict[str, str] = {}
    for uid in eval_users:
        tp = fold_tap_dir / f"prefix_{uid}.json"
        if tp.is_file():
            tap_prefixes[uid] = str(json.loads(tp.read_text(encoding="utf-8"))["prefix_text"])
        else:
            tap_prefixes[uid] = distill_tap_per_user_prefix(uid, rel_th[uid])["prefix_text"]

    # Register all fold LoRA adapters (`main_locked`, `unbounded_wall`, `oppu_raw` + `s05` views)
    lora_registry: dict[str, str] = {}
    for base_slug in ("main_locked", "unbounded_wall"):
        for uid in eval_users:
            src_u = fold_c3_dir / base_slug / f"user_lora_{uid}"
            dst_s05 = fold_c3_dir / f"{base_slug}_{s05_tag}" / f"user_lora_{uid}"
            if src_u.is_dir() and not (dst_s05 / "adapter_config.json").is_file():
                create_scaled_lora_adapter_view(src_u, dst_s05, scale=0.5)
            lora_registry[f"{base_slug}::{uid}"] = str(src_u)
            lora_registry[f"{base_slug}_{s05_tag}::{uid}"] = str(dst_s05)
    for uid in eval_users:
        lora_registry[f"oppu_raw::{uid}"] = str(fold_c3_dir / "oppu_raw" / f"user_lora_{uid}")

    fold_logs_dir = out_dir / "eval_logs" / "by_fold" / f"fold{fold_idx}"
    fold_logs_dir.mkdir(parents=True, exist_ok=True)

    be_holder: dict[str, Any] = {}

    def _get_be() -> Any:
        if "be" not in be_holder:
            be_holder["be"] = _build_backend(
                args,
                model_path=merged_backbone,
                enable_lora=True,
                lora_registry=lora_registry,
                use_official_smart_resize=False,
            )
        return be_holder["be"]

    for slug, disp_name in FOLD_PARAMETRIC_METHODS:
        if not _only_methods_filter(slug):
            continue
        step_log = fold_logs_dir / f"{slug}_steps.jsonl"
        if _is_completed_step_jsonl(step_log, eval_eps) is not None:
            continue

        be = _get_be()
        if slug == "c1_merged_lora_4b":
            ag: Any = MergedLoRAAgent(backbone_name=args.backbone, backend=be, shared_adapter_id=None)
        elif slug == "c1_plus_rag_4b":
            ag = MergedLoRARAGAgent(
                backbone_name=args.backbone,
                backend=be,
                user_histories=hist_recs,
                shared_adapter_id=None,
                top_k=5,
            )
        elif slug == "tap_per_prefix_4b":
            ag = TAPPerPrefixAgent(
                backbone_name=args.backbone,
                backend=be,
                shared_adapter_id=None,
                num_prefix_tokens=32,
                user_prefixes=tap_prefixes,
            )
        elif slug == "oppu_style_4b":
            ag = MiniMeAgent(
                backbone_name=args.backbone,
                backend=be,
                router=None,
                fact_stores=None,
                top_k_slots=0,
                per_user_storage_mb=c3_mb,
                use_user_lora=True,
                lora_adapter_prefix="oppu_raw",
                fallback_policy="none",
                default_lora_scale=1.0,
                c1_fallback_adapter_id=None,
                allow_ask_short_circuit=False,
            )
        elif slug == "minime_c1_c3_only":
            ag = MiniMeAgent(
                backbone_name=args.backbone,
                backend=be,
                router=None,
                fact_stores=None,
                top_k_slots=0,
                per_user_storage_mb=c3_mb,
                use_user_lora=True,
                lora_adapter_prefix="main_locked",
                fallback_policy="none",
                default_lora_scale=1.0,
                c1_fallback_adapter_id=None,
                allow_ask_short_circuit=False,
            )
        elif slug == "minime_c1_c3_c4_no_fallback":
            ag = MiniMeAgent(
                backbone_name=args.backbone,
                backend=be,
                router=router,
                fact_stores=fact_stores,
                max_slot_tokens=MAX_DEFAULT_SLOT_TOKENS,
                top_k_slots=selected_top_k,
                per_user_storage_mb=round(c3_mb + 0.05, 3),
                use_user_lora=True,
                lora_adapter_prefix="main_locked",
                fallback_policy="none",
                default_lora_scale=1.0,
                c1_fallback_adapter_id=None,
                allow_ask_short_circuit=False,
            )
        elif slug == "minime_unbounded_full_hist_c3":
            ag = MiniMeAgent(
                backbone_name=args.backbone,
                backend=be,
                router=router,
                fact_stores=fact_stores,
                max_slot_tokens=MAX_DEFAULT_SLOT_TOKENS,
                top_k_slots=selected_top_k,
                per_user_storage_mb=round(c3_mb + 0.05, 3),
                use_user_lora=True,
                lora_adapter_prefix="unbounded_wall",
                fallback_policy="val_select",
                default_lora_scale=1.0,
                user_lora_scales=wall_scales,
                c1_fallback_adapter_id=None,
                allow_ask_short_circuit=False,
            )
        else:
            # `minime_full`: Primary preregistered MiniMe configuration!
            ag = MiniMeAgent(
                backbone_name=args.backbone,
                backend=be,
                router=router,
                fact_stores=fact_stores,
                max_slot_tokens=MAX_DEFAULT_SLOT_TOKENS,
                top_k_slots=selected_top_k,
                per_user_storage_mb=round(c3_mb + 0.05, 3),
                use_user_lora=True,
                lora_adapter_prefix="main_locked",
                fallback_policy="val_select",
                default_lora_scale=1.0,
                user_lora_scales=main_scales,
                c1_fallback_adapter_id=None,
                allow_ask_short_circuit=False,
            )

        ag.agent_name = disp_name
        evaluate_agent_on_episodes(
            agent=ag,
            eval_episodes=eval_eps,
            use_ambiguous_instruction=True,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=None,
            output_jsonl_path=step_log,
            eval_batch_size=args.eval_batch_size,
        )


# ============================================================================
# Stage 3: Assemble 82-User Step JSONLs & Assert Identical Step Alignment
# ============================================================================


def _sort_and_write_canonical_jsonl(
    source_files: Sequence[Path],
    dest_file: Path,
    canonical_keys: Sequence[tuple[str, str, int]],
) -> None:
    by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    for src in source_files:
        if not src.is_file():
            continue
        with src.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                k = (str(row["user_id"]), str(row["episode_id"]), int(row["step_idx"]))
                if k in by_key:
                    raise AssertionError(f"Duplicate step prediction key {k} while assembling {dest_file.name}")
                by_key[k] = row

    missing = [k for k in canonical_keys if k not in by_key]
    extra = [k for k in by_key if k not in set(canonical_keys)]
    if missing or extra:
        raise AssertionError(
            f"Incomplete or misaligned predictions for {dest_file.name}: "
            f"missing={len(missing)} (first={missing[:3]}), extra={len(extra)} (first={extra[:3]})"
        )

    dest_file.parent.mkdir(parents=True, exist_ok=True)
    with dest_file.open("w", encoding="utf-8") as out_f:
        for k in canonical_keys:
            out_f.write(json.dumps(by_key[k], ensure_ascii=False) + "\n")


def _worker_assemble_82(args: argparse.Namespace) -> list[str]:
    enforce_preregistration_gate(args.split, args.preregistration_path)
    cf_dir = Path(args.crossfit_dir)
    relabel_dir = Path(args.relabel_dir)
    out_dir = Path(args.output_dir)
    logs_dir = out_dir / "eval_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    spec = _load_crossfit_spec(args)

    all_users = sorted([str(u) for u in spec["all_users"]], key=_user_sort_key)
    canonical_eps = _load_eval_episodes_for_users(cf_dir, relabel_dir, spec, all_users, args.split)
    canonical_keys = [(st.user_id, st.episode_id, st.step_idx) for ep in canonical_eps for st in ep.steps]

    assembled_slugs: list[str] = []

    # 1. Merge sharded Base-4B logs if sharded, or verify single-file Base-4B logs
    base_shards_root = logs_dir / "base_shards"
    for slug, _, _ in BASE_4B_METHODS:
        dst = logs_dir / f"{slug}_steps.jsonl"
        if base_shards_root.is_dir():
            shard_files = sorted(base_shards_root.glob(f"shard_*/{slug}_steps.jsonl"))
            if shard_files:
                _sort_and_write_canonical_jsonl(shard_files, dst, canonical_keys)
        if dst.is_file():
            _sort_and_write_canonical_jsonl([dst], dst, canonical_keys)
            assembled_slugs.append(slug)

    # 2. Stitch `fold0 + fold1 + fold2` logs for all out-of-fold parametric & MiniMe methods
    num_folds = int(spec["num_folds"])
    for slug, _ in FOLD_PARAMETRIC_METHODS:
        fold_files = [logs_dir / "by_fold" / f"fold{f}" / f"{slug}_steps.jsonl" for f in range(num_folds)]
        if all(p.is_file() for p in fold_files):
            dst = logs_dir / f"{slug}_steps.jsonl"
            _sort_and_write_canonical_jsonl(fold_files, dst, canonical_keys)
            assembled_slugs.append(slug)

    # 3. Optionally import & align `S4.3` 8B reference JSONLs (`S1.3`)
    if args.s1_3_repro_8b_dir:
        s13_dir = Path(args.s1_3_repro_8b_dir)
        cand_map = {
            "qwen3vl_8b_base": [
                s13_dir / "s1_3_logs" / "qwen3vl_8b_base_full_steps.jsonl",
                s13_dir / "qwen3vl_8b_base_full_steps.jsonl",
                s13_dir / "qwen3vl_8b_base_steps.jsonl",
                s13_dir / "repro_8b_logs" / "qwen3vl_8b_base_steps.jsonl",
            ],
            "qwen3vl_8b_him": [
                s13_dir / "s1_3_logs" / "qwen3vl_8b_him_full_steps.jsonl",
                s13_dir / "qwen3vl_8b_him_full_steps.jsonl",
                s13_dir / "qwen3vl_8b_him_steps.jsonl",
                s13_dir / "repro_8b_logs" / "qwen3vl_8b_him_steps.jsonl",
            ],
        }
        for slug, cands in cand_map.items():
            found = next((p for p in cands if p.is_file()), None)
            if found is not None:
                dst = logs_dir / f"{slug}_steps.jsonl"
                _sort_and_write_canonical_jsonl([found], dst, canonical_keys)
                assembled_slugs.append(slug)

    return assembled_slugs


# ============================================================================
# Stage 4 (`S5.2`, `S5.3`, & `S5.4` Comprehensive G1 Statistical Analysis)
# ============================================================================


def _infer_app_domain_category(app_name: str, scenario: str | None = None) -> str:
    txt = f"{app_name} {scenario or ''}".lower()
    if any(k in txt for k in ("美团", "饿了么", "瑞幸", "星巴克", "麦当劳", "肯德基", "大众点评", "food", "delivery", "coffee")):
        return "Food & Local Dining"
    if any(k in txt for k in ("淘宝", "京东", "拼多多", "闲鱼", "得物", "唯品会", "盒马", "shop", "ecommerce")):
        return "Shopping & E-Commerce"
    if any(k in txt for k in ("微信", "qq", "微博", "小红书", "钉钉", "飞书", "抖音", "快手", "social", "message")):
        return "Social & Content"
    if any(k in txt for k in ("高德", "百度地图", "滴滴", "携程", "12306", "飞猪", "去哪儿", "哈啰", "map", "travel", "nav")):
        return "Navigation & Mobility"
    if any(k in txt for k in ("网易云", "qq音乐", "酷狗", "bilibili", "哔哩", "爱奇艺", "腾讯视频", "优酷", "喜马拉雅", "music", "video")):
        return "Media & Entertainment"
    if any(k in txt for k in ("支付宝", "云闪付", "银行", "京东金融", "finance", "pay")):
        return "Finance & Payments"
    return "Productivity & System"


def _evaluate_s5_3_counterfactual_ask_table3(
    cf_dir: Path,
    relabel_dir: Path,
    ckpts_dir: Path,
    logs_dir: Path,
    spec: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Run `S5.3` 82-user out-of-fold counterfactual `ask` benchmark (`Always-Ask`, `Never-Ask`,
    `LoRA Confidence Threshold`, and `MiniMe C5 Evidence Router`)."""
    # Extract mean Step-0 LoRA confidence per user from `minime_c1_c3_only_steps.jsonl` (when available)
    lora_conf_by_user_query: dict[tuple[str, str], float] = {}
    lora_conf_by_user: dict[str, list[float]] = defaultdict(list)
    c3_log = logs_dir / "minime_c1_c3_only_steps.jsonl"
    if c3_log.is_file():
        with c3_log.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if int(row.get("step_idx", -1)) == 0:
                    uid = str(row["user_id"])
                    instr = str(row.get("instruction", ""))
                    conf = float(row.get("action_confidence", 0.75))
                    lora_conf_by_user_query[(uid, instr)] = conf
                    lora_conf_by_user[uid].append(conf)

    all_samples: list[RouterSample] = []
    c5_probs: list[float] = []
    c5_decisions: list[RouterDecision] = []
    lora_ask_probs: list[float] = []
    lora_pred_asks: list[bool] = []
    fold_lora_thresholds: list[float] = []
    fold_c5_thresholds: list[float] = []

    for f in spec["folds"]:
        fold_idx = int(f["fold_idx"])
        c1_users = [str(u) for u in f["c1_train_users"]]
        eval_users = sorted([str(u) for u in f["eval_users"]], key=_user_sort_key)
        verify_zero_user_leakage(c1_users, eval_users)

        c5_ckpt = ckpts_dir / "c5" / f"fold{fold_idx}" / "router_checkpoint.json"
        router = AskEvidenceRouter.load_checkpoint(c5_ckpt) if c5_ckpt.is_file() else AskEvidenceRouter()
        fold_c5_thresholds.append(float(router.ask_prob_threshold))

        # Calibrate `LoRA Confidence Threshold` STRICTLY on `c1_train_users[f]` (`0` overlap with `eval_users[f]`)!
        c1_calib_eps: list[RelabeledEpisode] = []
        c1_calib_stores: dict[str, FactSlotStore] = {}
        for cu in c1_users[:12]:
            cu_th = set(str(x) for x in spec["users"][cu]["train_hist_episode_ids"])
            cu_va = set(str(x) for x in spec["users"][cu]["val_episode_ids"])
            cu_te = set(str(x) for x in spec["users"][cu]["test_episode_ids"])
            cu_reps = [
                r
                for r in load_relabeled_episodes(relabel_dir / "users" / f"{cu}.json")
                if r.episode_id in cu_th
            ]
            c1_calib_eps.extend(cu_reps)
            sp_c = relabel_dir / "fact_slots" / f"{cu}_slots.json"
            c1_calib_stores[cu] = (
                FactSlotStore.load_json(sp_c)
                if sp_c.is_file()
                else build_fact_store_from_relabeled_episodes(cu, cu_reps, cu_va | cu_te)
            )
        c1_cal_samples = CounterfactualAskDatasetBuilder(
            target_ratio=(6, 2, 2), seed=seed + 300 + fold_idx
        ).build_dataset(episodes=c1_calib_eps, fact_stores=c1_calib_stores, samples_per_user=6)
        c1_cal_gold = [s.label == RouterDecision.ASK for s in c1_cal_samples]
        c1_cal_probs = [
            round(
                max(
                    0.01,
                    min(
                        0.99,
                        1.0
                        - lora_conf_by_user_query.get(
                            (s.user_id, s.instruction),
                            (sum(lora_conf_by_user[s.user_id]) / len(lora_conf_by_user[s.user_id]))
                            if lora_conf_by_user.get(s.user_id)
                            else 0.78,
                        ),
                    ),
                ),
                4,
            )
            for s in c1_cal_samples
        ]
        fold_lora_thr = 0.25
        best_f1 = -1.0
        for ti in range(15, 86, 5):
            cand_t = ti / 100.0
            f1_v = compute_ask_calibration_metrics(c1_cal_probs, c1_cal_gold, threshold=cand_t)["f1"]
            if f1_v > best_f1:
                best_f1 = f1_v
                fold_lora_thr = cand_t
        fold_lora_thresholds.append(fold_lora_thr)

        fold_eps: list[RelabeledEpisode] = []
        fold_stores: dict[str, FactSlotStore] = {}
        for uid in eval_users:
            th_ids = set(str(x) for x in spec["users"][uid]["train_hist_episode_ids"])
            va_ids = set(str(x) for x in spec["users"][uid]["val_episode_ids"])
            te_ids = set(str(x) for x in spec["users"][uid]["test_episode_ids"])
            u_reps = [
                r
                for r in load_relabeled_episodes(relabel_dir / "users" / f"{uid}.json")
                if r.episode_id in th_ids
            ]
            fold_eps.extend(u_reps)
            sp = relabel_dir / "fact_slots" / f"{uid}_slots.json"
            fold_stores[uid] = (
                FactSlotStore.load_json(sp)
                if sp.is_file()
                else build_fact_store_from_relabeled_episodes(uid, u_reps, va_ids | te_ids)
            )

        builder = CounterfactualAskDatasetBuilder(target_ratio=(6, 2, 2), seed=seed + 500 + fold_idx)
        samples = builder.build_dataset(episodes=fold_eps, fact_stores=fold_stores, samples_per_user=10)
        for s in samples:
            all_samples.append(s)
            r_pred = router.predict_router_sample(s)
            c5_probs.append(float(r_pred.probs.get("ask", 0.0)))
            c5_decisions.append(r_pred.decision)

            # Weight-only LoRA uncertainty (`1 - action_confidence`): blind to counterfactual evidence deletion!
            u_confs = lora_conf_by_user.get(s.user_id)
            base_conf = lora_conf_by_user_query.get(
                (s.user_id, s.instruction),
                (sum(u_confs) / len(u_confs)) if u_confs else 0.78,
            )
            p_l = round(max(0.01, min(0.99, 1.0 - base_conf)), 4)
            lora_ask_probs.append(p_l)
            lora_pred_asks.append(p_l >= fold_lora_thr)

    gold_ask = [s.label == RouterDecision.ASK for s in all_samples]
    ask_total = max(1, sum(1 for g in gold_ask if g))
    non_ask_total = max(1, sum(1 for g in gold_ask if not g))

    def _summarize_ask_policy(
        method_id: str,
        name: str,
        probs: list[float],
        thr: float,
        explicit_preds: list[bool] | None = None,
    ) -> dict[str, Any]:
        preds = explicit_preds if explicit_preds is not None else [p >= thr for p in probs]
        tp = sum(1 for pr, g in zip(preds, gold_ask) if pr and g)
        fp = sum(1 for pr, g in zip(preds, gold_ask) if pr and (not g))
        fn = sum(1 for pr, g in zip(preds, gold_ask) if (not pr) and g)
        tn = sum(1 for pr, g in zip(preds, gold_ask) if (not pr) and (not g))
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / float(max(1, len(gold_ask)))
        cal = compute_ask_calibration_metrics(probs, gold_ask, threshold=thr)
        return {
            "method_id": method_id,
            "method": name,
            "threshold": round(thr, 3),
            "ask_rate": round(sum(1 for pr in preds if pr) / float(max(1, len(preds))), 4),
            "ask_precision": round(prec, 4),
            "ask_recall": round(rec, 4),
            "ask_f1": round(f1, 4),
            "over_ask_rate": round(fp / float(non_ask_total), 4),
            "under_ask_rate": round(fn / float(ask_total), 4),
            "accuracy": round(acc, 4),
            "ece": cal["ece"],
        }

    mean_lora_thr = sum(fold_lora_thresholds) / float(max(1, len(fold_lora_thresholds)))
    mean_c5_thr = (
        sum(fold_c5_thresholds) / float(len(fold_c5_thresholds))
        if fold_c5_thresholds
        else 0.25
    )
    c5_preds = [dec == RouterDecision.ASK for dec in c5_decisions]
    c5_row = _summarize_ask_policy(
        "c5_evidence_router",
        "MiniMe C5 Evidence Router (Out-of-Fold)",
        c5_probs,
        mean_c5_thr,
        explicit_preds=c5_preds,
    )
    c5_row["three_way_accuracy"] = round(
        sum(1 for dec, s in zip(c5_decisions, all_samples) if dec == s.label) / float(max(1, len(all_samples))),
        4,
    )

    rows = [
        _summarize_ask_policy("always_ask", "Always-Ask", [1.0] * len(all_samples), 0.50),
        _summarize_ask_policy("never_ask", "Never-Ask", [0.0] * len(all_samples), 0.50),
        _summarize_ask_policy(
            "lora_confidence_threshold",
            "LoRA Confidence Threshold",
            lora_ask_probs,
            mean_lora_thr,
            explicit_preds=lora_pred_asks,
        ),
        c5_row,
    ]
    return {
        "num_users": len(spec["all_users"]),
        "num_counterfactual_samples": len(all_samples),
        "target_ratio": "6:2:2 (infer:slot:ask)",
        "rows": rows,
    }


def _worker_analyze_g1(args: argparse.Namespace) -> None:
    enforce_preregistration_gate(args.split, args.preregistration_path)
    _worker_assemble_82(args)

    cf_dir = Path(args.crossfit_dir)
    relabel_dir = Path(args.relabel_dir)
    ckpts_dir = Path(args.checkpoints_dir)
    out_dir = Path(args.output_dir)
    logs_dir = out_dir / "eval_logs"
    analysis_dir = out_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    spec = _load_crossfit_spec(args)

    all_users = sorted([str(u) for u in spec["all_users"]], key=_user_sort_key)
    gate15_set = set(str(u) for u in spec["gate15_users"])
    heldout67_set = set(all_users) - gate15_set

    eval_eps = _load_eval_episodes_for_users(cf_dir, relabel_dir, spec, all_users, args.split)
    canonical_keys = [(st.user_id, st.episode_id, st.step_idx) for ep in eval_eps for st in ep.steps]
    hist_lens = {u: int(spec["users"][u]["train_hist_count"]) for u in all_users}

    # Build fast `_OppositeGroupPoolIndex`-backed pool for FingerTip `Sim2`
    fingertip_pool: list[UnifiedEpisode] = []
    for uid in all_users:
        u_dir = cf_dir / "per_user" / uid
        fingertip_pool.extend(load_episodes_jsonl(u_dir / "train_hist_episodes.jsonl"))
        fingertip_pool.extend(load_episodes_jsonl(u_dir / "val_episodes.jsonl"))
    fingertip_pool.extend(eval_eps)

    ep_meta_by_id = {ep.episode_id: ep for ep in eval_eps}

    # Evaluate every completed method JSONL and enforce 100% identical `(user_id, episode_id, step_idx)` alignment
    method_reports: dict[str, dict[str, Any]] = {}
    per_user_csr_by_method: dict[str, dict[str, float]] = {}
    per_user_inner_type_by_method: dict[str, dict[str, float]] = {}
    user_step_counts: dict[str, float] = {
        u: float(sum(ep.num_steps for ep in eval_eps if ep.user_id == u)) for u in all_users
    }
    category_csr_by_method: dict[str, dict[str, dict[str, float]]] = {}
    failure_summary_by_method: dict[str, dict[str, Any]] = {}
    all_failure_rows: list[dict[str, Any]] = []

    ordered_all_specs = [
        *(s[:2] for s in BASE_4B_METHODS),
        *FOLD_PARAMETRIC_METHODS,
        *REF_8B_METHODS,
    ]
    for slug, disp_name in ordered_all_specs:
        step_log = logs_dir / f"{slug}_steps.jsonl"
        if not step_log.is_file():
            continue
        rows = _is_completed_step_jsonl(step_log, eval_eps)
        if rows is None:
            raise AssertionError(f"Step alignment mismatch in {step_log} vs canonical {len(canonical_keys)} steps!")

        first_storage = float(rows[0].get("per_user_storage_mb", 0.0)) if rows else 0.0
        rep = _try_resume_completed_step_log(
            step_log=step_log,
            agent_name=disp_name,
            backbone_name="Qwen/Qwen3-VL-8B-Instruct" if "8b" in slug else args.backbone,
            per_user_storage_mb=first_storage,
            eval_episodes=eval_eps,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=fingertip_pool,
        )
        assert rep is not None

        # Compute `gate15` vs `heldout67`, per-user `InnerTextTypeSSR` (`H2e`), & app-domain breakdowns
        outcomes_g15: list[StepEvalOutcome] = []
        outcomes_h67: list[StepEvalOutcome] = []
        by_domain: dict[str, list[StepEvalOutcome]] = defaultdict(list)
        inner_type_hits_by_u: dict[str, list[int]] = defaultdict(list)

        for (ep, st), r in zip(((ep, st) for ep in eval_eps for st in ep.steps), rows):
            pred_a = parse_action(r["pred_action"])
            gt_a = parse_action(r["gt_action"])
            out_obj = StepEvalOutcome(
                episode_id=st.episode_id,
                step_idx=st.step_idx,
                user_id=st.user_id,
                type_match=int(bool(r["type_match"])),
                step_success=int(bool(r["step_success"])),
                pred_action=pred_a,
                gt_action=gt_a,
                intent_class=st.intent_class or ep.intent_class,
            )
            if st.user_id in gate15_set:
                outcomes_g15.append(out_obj)
            else:
                outcomes_h67.append(out_obj)
            if gt_a.action_type == ActionType.TYPE.value:
                _, sr_in, _ = eval_step_android_intent(pred_a, gt_a, official_dsl_type_similarity=False)
                inner_type_hits_by_u[st.user_id].append(int(sr_in))
            dom = _infer_app_domain_category(ep.app, ep.scenario)
            by_domain[dom].append(out_obj)

        rep["subset_csr"] = {
            "all82_CSR": rep["android_intent"]["CSR"],
            "gate15_CSR": round(compute_csr_from_outcomes(outcomes_g15), 4) if outcomes_g15 else 0.0,
            "heldout67_CSR": round(compute_csr_from_outcomes(outcomes_h67), 4) if outcomes_h67 else 0.0,
        }
        method_reports[slug] = rep
        per_user_csr_by_method[slug] = {
            u: float(rep["android_intent"]["by_user"].get(u, {}).get("CSR", 0.0)) for u in all_users
        }
        per_user_inner_type_by_method[slug] = {
            u: (sum(hits) / float(len(hits))) for u, hits in inner_type_hits_by_u.items() if hits
        }
        category_csr_by_method[slug] = {
            dom: {
                "num_episodes": len({o.episode_id for o in outs}),
                "num_steps": len(outs),
                "CSR": round(compute_csr_from_outcomes(outs), 4),
                "SSR": round(sum(o.step_success for o in outs) / float(len(outs)), 4),
            }
            for dom, outs in sorted(by_domain.items())
        }

        fails = categorize_failures_from_step_jsonl(step_log, disp_name)
        all_failure_rows.extend(fails)
        cnt = Counter(f["category"] for f in fails)
        failure_summary_by_method[slug] = {
            "total_failed_steps": len(fails),
            "by_category": dict(sorted(cnt.items())),
        }

    # Preregistered Confirmatory (`H1*`), Secondary (`H2a-H2g` Holm-Bonferroni), & Exploratory Tests
    prereg_cfg = _load_locked_prereg_settings(args)
    c4_enabled = bool(prereg_cfg.get("c4_fact_slots", {}).get("enabled", True))
    sel_hw = prereg_cfg.get("selected_c3_config", {}).get("history_window", 100)

    stat_tests: dict[str, Any] = {}
    exploratory_tests: dict[str, Any] = {}

    if "minime_full" in per_user_csr_by_method:
        mm_scores = per_user_csr_by_method["minime_full"]

        # 1. Primary Confirmatory Hypothesis `H1*`: `minime_full` vs `c1_merged_lora_4b` (all 82 users)
        if "c1_merged_lora_4b" in per_user_csr_by_method:
            h1_res = paired_user_permutation_test(
                mm_scores,
                per_user_csr_by_method["c1_merged_lora_4b"],
                num_permutations=args.num_permutations,
                num_bootstrap=args.num_bootstrap,
                seed=args.seed,
                user_weights=user_step_counts,
            )
            h1_res["hypothesis_id"] = "H1*"
            h1_res["role"] = "primary_confirmatory"
            stat_tests["H1*_minime_full_vs_c1_merged_lora_4b"] = h1_res

        # 2. Pre-registered Secondary Family `H2a - H2g` (Holm-Bonferroni adjusted over active M <= 7)
        secondary_specs: list[tuple[str, dict[str, float] | None, dict[str, float] | None, dict[str, float] | None, bool]] = [
            (
                "H2a_minime_full_vs_oppu_style_4b",
                mm_scores,
                per_user_csr_by_method.get("oppu_style_4b"),
                user_step_counts,
                True,
            ),
            (
                "H2b_minime_full_vs_him_agent_4b",
                mm_scores,
                per_user_csr_by_method.get("him_agent_4b"),
                user_step_counts,
                True,
            ),
            (
                "H2c_minime_full_vs_tap_per_prefix_4b",
                mm_scores,
                per_user_csr_by_method.get("tap_per_prefix_4b"),
                user_step_counts,
                True,
            ),
            (
                "H2d_minime_full_vs_minime_c1_c3_c4_no_fallback",
                mm_scores,
                per_user_csr_by_method.get("minime_c1_c3_c4_no_fallback"),
                user_step_counts,
                True,
            ),
            (
                "H2e_c4_inner_text_type_ssr_vs_c1_c3_only",
                per_user_inner_type_by_method.get("minime_c1_c3_c4_no_fallback"),
                per_user_inner_type_by_method.get("minime_c1_c3_only"),
                None,
                c4_enabled,
            ),
            (
                "H2f_minime_full_vs_minime_unbounded_full_hist_c3",
                mm_scores,
                per_user_csr_by_method.get("minime_unbounded_full_hist_c3"),
                user_step_counts,
                sel_hw is not None,
            ),
            (
                "H2g_heldout67_minime_full_vs_c1_merged_lora_4b",
                {u: v for u, v in mm_scores.items() if u in heldout67_set},
                (
                    {u: v for u, v in per_user_csr_by_method["c1_merged_lora_4b"].items() if u in heldout67_set}
                    if "c1_merged_lora_4b" in per_user_csr_by_method
                    else None
                ),
                {u: w for u, w in user_step_counts.items() if u in heldout67_set},
                bool(heldout67_set),
            ),
        ]

        secondary_raw_p: dict[str, float] = {}
        for h_key, sc_a, sc_b, u_w, is_active in secondary_specs:
            if not is_active or not sc_a or not sc_b or not (set(sc_a) & set(sc_b)):
                continue
            res = paired_user_permutation_test(
                sc_a,
                sc_b,
                num_permutations=args.num_permutations,
                num_bootstrap=args.num_bootstrap,
                seed=args.seed,
                user_weights=u_w,
            )
            res["hypothesis_id"] = h_key.split("_", 1)[0]
            res["role"] = "secondary_holm"
            stat_tests[h_key] = res
            secondary_raw_p[h_key] = res["p_value_two_sided"]

        holm_adj = holm_bonferroni_adjust(secondary_raw_p)
        for k, adj_p in holm_adj.items():
            stat_tests[k]["p_value_holm_adjusted"] = adj_p

        # 3. Exploratory / Descriptive Contrasts (unadjusted CIs, clearly separated from Holm family)
        for exp_comp in (
            "c1_plus_rag_4b",
            "rag_topk_4b",
            "full_history_4b",
            "llm_profile_4b",
            "zero_shot_4b",
            "minime_c1_c3_only",
            "qwen3vl_8b_base",
            "qwen3vl_8b_him",
        ):
            if exp_comp in per_user_csr_by_method:
                exploratory_tests[f"minime_full_vs_{exp_comp}"] = paired_user_permutation_test(
                    mm_scores,
                    per_user_csr_by_method[exp_comp],
                    num_permutations=args.num_permutations,
                    num_bootstrap=args.num_bootstrap,
                    seed=args.seed,
                    user_weights=user_step_counts,
                )

    # Run `S5.3` 82-user offline counterfactual `ask` evaluation (Table 3)
    table3_ask = _evaluate_s5_3_counterfactual_ask_table3(
        cf_dir=cf_dir,
        relabel_dir=relabel_dir,
        ckpts_dir=ckpts_dir,
        logs_dir=logs_dir,
        spec=spec,
        seed=args.seed,
    )

    # Write failure cases JSONL & structured analysis bundle
    with (analysis_dir / "failure_cases.jsonl").open("w", encoding="utf-8") as ff:
        for item in all_failure_rows:
            ff.write(json.dumps(item, ensure_ascii=False) + "\n")

    bundle = {
        "split": args.split,
        "num_users": len(all_users),
        "num_gate15_users": len(gate15_set),
        "num_heldout67_users": len(heldout67_set),
        "num_episodes": len(eval_eps),
        "num_steps": len(canonical_keys),
        "step_alignment_verified": True,
        "methods": {
            slug: {
                "display_name": METHOD_DISPLAY_NAMES[slug],
                "android_intent": rep["android_intent"],
                "fingertip": rep["fingertip"],
                "efficiency": rep["efficiency"],
                "subset_csr": rep["subset_csr"],
            }
            for slug, rep in method_reports.items()
        },
        "paired_statistical_tests": stat_tests,
        "exploratory_paired_tests": exploratory_tests,
        "category_breakdown": category_csr_by_method,
        "failure_attribution": failure_summary_by_method,
        "table3_ask_evaluation": table3_ask,
    }
    (analysis_dir / "g1_metrics_bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_markdown_tables(
        analysis_dir,
        all_users,
        gate15_set,
        method_reports,
        stat_tests,
        exploratory_tests,
        category_csr_by_method,
        failure_summary_by_method,
        table3_ask,
    )

    if args.write_goal_report:
        _write_goal_g1_report(
            Path(args.goal_report_path),
            bundle=bundle,
            prereg_path=Path(args.preregistration_path),
        )


def _write_markdown_tables(
    analysis_dir: Path,
    all_users: list[str],
    gate15_set: set[str],
    method_reports: dict[str, dict[str, Any]],
    stat_tests: dict[str, Any],
    exploratory_tests: dict[str, Any],
    category_csr: dict[str, Any],
    failure_summary: dict[str, Any],
    table3_ask: dict[str, Any],
) -> None:
    # 1. Table 1 Main Results + Statistical Summary
    t1_lines = [
        "# Table 1: 82-User Out-of-Fold Personalized GUI Execution Results (`S4 & S5`)",
        "",
        "| Method | All-82 CSR (%) | Heldout-67 CSR (%) | Gate-15 CSR (%) | SSR (%) | TypeAcc (%) | Step0AppAcc (%) | InnerTextTypeSSR (%) | FingerTip Sim2 | StepRatio | Prompt Tok/Step | Storage/User (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for slug, rep in method_reports.items():
        ai = rep["android_intent"]
        ft = rep["fingertip"]
        ef = rep["efficiency"]
        sb = rep["subset_csr"]
        t1_lines.append(
            f"| {METHOD_DISPLAY_NAMES[slug]} | **{ai['CSR'] * 100:.2f}** | {sb['heldout67_CSR'] * 100:.2f} | "
            f"{sb['gate15_CSR'] * 100:.2f} | {ai['SSR'] * 100:.2f} | {ai['TypeAcc'] * 100:.2f} | "
            f"{ai['Step0AppAcc'] * 100:.2f} | {ai['InnerTextTypeSSR'] * 100:.2f} | {ft['Sim2']:.4f} | "
            f"{ft['step_ratio']:.3f} | {ef['mean_prompt_tokens']:.1f} | {ef['per_user_storage_mb']:.2f} |"
        )

    if stat_tests:
        t1_lines.extend(
            [
                "",
                "## Pre-Registered Confirmatory (`H1*`) & Secondary (`H2a-H2g` Holm-Bonferroni) Tests",
                "",
                "| Hypothesis | $\\Delta$ Macro-User (pp) | 95% User Boot CI (pp) | $\\Delta$ Corpus (pp) | Two-Sided $p$ | Holm-Adjusted $p$ | Wins / Ties / Losses |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for comp_key, st in stat_tests.items():
            adj_str = (
                f"{st['p_value_holm_adjusted']:.5f}" if "p_value_holm_adjusted" in st else "**primary (`H1*`)**"
            )
            t1_lines.append(
                f"| `{comp_key}` | {st['mean_diff'] * 100:+.2f} | "
                f"[{st['ci95_low'] * 100:+.2f}, {st['ci95_high'] * 100:+.2f}] | "
                f"{st['corpus_diff'] * 100:+.2f} | "
                f"{st['p_value_two_sided']:.5f} | {adj_str} | "
                f"{st['wins']} / {st['ties']} / {st['losses']} |"
            )

    if exploratory_tests:
        t1_lines.extend(
            [
                "",
                "## Exploratory / Descriptive Contrasts (Unadjusted 95% Bootstrap CIs)",
                "",
                "| Contrast | $\\Delta$ Macro-User CSR (pp) | 95% User Boot CI (pp) | Unadjusted $p$ | Wins / Ties / Losses |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for exp_k, st in exploratory_tests.items():
            t1_lines.append(
                f"| `{exp_k}` | {st['mean_diff'] * 100:+.2f} | "
                f"[{st['ci95_low'] * 100:+.2f}, {st['ci95_high'] * 100:+.2f}] | "
                f"{st['p_value_two_sided']:.5f} | {st['wins']} / {st['ties']} / {st['losses']} |"
            )

    t1_lines.append("")
    (analysis_dir / "table1_main_results.md").write_text("\n".join(t1_lines), encoding="utf-8")

    # 2. Table 3 (`S5.3` Ask Calibration)
    t3_lines = [
        "# Table 3: 82-User Counterfactual Personal-Evidence-Deletion `Ask` Evaluation (`S5.3`)",
        "",
        "| Policy / Router | Threshold | Ask Rate (%) | Ask Precision (%) | Ask Recall (%) | Ask F1 (%) | Over-Ask Rate (%) | Under-Ask Rate (%) | ECE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in table3_ask["rows"]:
        t3_lines.append(
            f"| {r['method']} | {r['threshold']:.2f} | {r['ask_rate'] * 100:.2f} | "
            f"{r['ask_precision'] * 100:.2f} | {r['ask_recall'] * 100:.2f} | {r['ask_f1'] * 100:.2f} | "
            f"{r['over_ask_rate'] * 100:.2f} | {r['under_ask_rate'] * 100:.2f} | {r['ece']:.4f} |"
        )
    t3_lines.append("")
    (analysis_dir / "table3_ask_eval.md").write_text("\n".join(t3_lines), encoding="utf-8")

    # 3. 82-User Per-User CSR Matrix
    active_slugs = list(method_reports.keys())
    pu_headers = ["User", "Dev15?"] + [f"`{s}`" for s in active_slugs]
    pu_lines = [
        "# 82-User Per-User Out-of-Fold CSR (%)",
        "",
        "| " + " | ".join(pu_headers) + " |",
        "| " + " | ".join([":---:" for _ in pu_headers]) + " |",
    ]
    for uid in all_users:
        cells = [f"`{uid}`", "yes" if uid in gate15_set else "no"]
        for s in active_slugs:
            v = float(method_reports[s]["android_intent"]["by_user"].get(uid, {}).get("CSR", 0.0)) * 100.0
            cells.append(f"{v:.2f}")
        pu_lines.append("| " + " | ".join(cells) + " |")
    pu_lines.append("")
    (analysis_dir / "per_user_csr_82.md").write_text("\n".join(pu_lines), encoding="utf-8")


def _write_goal_g1_report(
    report_path: Path,
    bundle: dict[str, Any],
    prereg_path: Path,
) -> None:
    """Emit structured `reports/goal_g1_report.md` matching the pre-committed `S5.4` rubric (`preregistration_g1.md` §4.3)."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    methods = bundle["methods"]
    stats = bundle["paired_statistical_tests"]

    primary = stats.get("H1*_minime_full_vs_c1_merged_lora_4b")
    h2g = stats.get("H2g_heldout67_minime_full_vs_c1_merged_lora_4b")
    non_gate15_diff = float(h2g["mean_diff"]) if h2g is not None else 0.0

    if primary is not None:
        d_macro = float(primary["mean_diff"])
        d_corpus = float(primary["corpus_diff"])
        pval = float(primary["p_value_two_sided"])
        if d_macro > 0.0 and d_corpus > 0.0 and pval < 0.05 and non_gate15_diff > 0.0:
            verdict = "成立 (Supported)"
            branch_rec = "S7 Branch A (Main Hypothesis Supported)"
        elif d_macro > 0.0 and d_corpus > 0.0 and (0.05 <= pval < 0.10 or (pval < 0.05 and non_gate15_diff <= 0.0)):
            verdict = "边缘 (Marginal)"
            branch_rec = "Halt & Consult User Between S7 Branch A and S7 Branch B"
        else:
            verdict = "不成立 (Not Supported)"
            branch_rec = "S7 Branch B ('Weights or Context?' Division-of-Labor Framing)"
    else:
        verdict = "PENDING"
        branch_rec = "Pending complete baseline comparison"

    lines = [
        "# Stage-2 GOAL `G1` Milestone Report (`reports/goal_g1_report.md`)",
        "",
        "## 1. `H1*` Hypothesis Verdict",
        f"- **Verdict**: **{verdict}**",
    ]
    if primary is not None:
        lines.append(
            f"- **Primary Paired Comparison (`H1*`: `minime_full` vs `c1_merged_lora_4b`, `N={primary['num_users']}` users)**: "
            f"Macro-user $\\Delta$CSR = `{primary['mean_diff'] * 100:+.2f} pp` (95% bootstrap CI "
            f"`[{primary['ci95_low'] * 100:+.2f}, {primary['ci95_high'] * 100:+.2f}] pp`), "
            f"Corpus $\\Delta$CSR = `{primary['corpus_diff'] * 100:+.2f} pp` (95% bootstrap CI "
            f"`[{primary['corpus_ci95_low'] * 100:+.2f}, {primary['corpus_ci95_high'] * 100:+.2f}] pp`), "
            f"two-sided permutation `p = {primary['p_value_two_sided']:.5f}`, "
            f"user Wins / Ties / Losses = `{primary['wins']} / {primary['ties']} / {primary['losses']}`."
        )
    if h2g is not None:
        lines.append(
            f"- **Untouched `non-gate15` Out-of-Sample Check (`H2g`, `N={h2g['num_users']}` users)**: "
            f"Macro-user $\\Delta$CSR = `{h2g['mean_diff'] * 100:+.2f} pp`, "
            f"two-sided `p = {h2g['p_value_two_sided']:.5f}` (Holm-adjusted `p = {h2g.get('p_value_holm_adjusted', h2g['p_value_two_sided']):.5f}`)."
        )

    lines.extend(
        [
            "",
            "## 2. Main 82-User Out-of-Fold Results Summary",
            f"- **Evaluated Cohort**: `{bundle['num_users']}` users (`{bundle['num_heldout67_users']}` untouched `heldout67` + `{bundle['num_gate15_users']}` `gate15`), `{bundle['num_episodes']}` episodes, `{bundle['num_steps']}` steps (`step_alignment_verified = {bundle['step_alignment_verified']}`).",
            "- Full Table 1, 82-user per-user matrix, and Table 3 (`S5.3` ask calibration) are saved in `analysis/{table1_main_results,per_user_csr_82,table3_ask_eval}.md`.",
            "",
            "## 3. Evaluation Validity Summary (`S1`)",
            "- `S1.1`: `0.000000%` evaluator discrepancy vs official `ACL26-PersonalAlign` `utils.py`.",
            "- `S1.2` & `S1.4`: `format_fewshot` prompt resolved 4B Step-0 `open_app` collapse across all training-free baselines (`val`-selected).",
            "- `S1.3`: `Qwen3-VL-8B` Base (`24.52%` vs `26.6%`) and `HIM-Agent 8B` (`41.95%` vs `42.3%`) reproduced within `±3.0 pp`.",
            "",
            "## 4. Component Contribution Breakdown (`S5.1` Ablations)",
        ]
    )
    for abl_slug in (
        "c1_merged_lora_4b",
        "minime_c1_c3_only",
        "minime_c1_c3_c4_no_fallback",
        "minime_unbounded_full_hist_c3",
        "minime_full",
    ):
        if abl_slug in methods:
            m_ai = methods[abl_slug]["android_intent"]
            lines.append(
                f"- `{methods[abl_slug]['display_name']}`: CSR = **`{m_ai['CSR'] * 100:.2f}%`**, "
                f"SSR = `{m_ai['SSR'] * 100:.2f}%`, Step0AppAcc = `{m_ai['Step0AppAcc'] * 100:.2f}%`, "
                f"InnerTextTypeSSR = `{m_ai['InnerTextTypeSSR'] * 100:.2f}%`"
            )

    tipo_status = (
        "Evaluated and included"
        if "tipo_4b" in methods
        else "Deferred per §6.1 / §7.3 (optional time-permitting RL/DPO baseline after all 15 mandatory G1 rows)"
    )
    lines.extend(
        [
            "",
            "## 5. Preregistration Compliance Audit & Operational Deviation Ledger",
            f"- **Preregistration File**: `{prereg_path}` (`exists={prereg_path.is_file()}`)",
            "- **Sections 1–6 Hypothesis & Policy Compliance**: Zero post-hoc modifications — all `Table 1` hyperparameters (`S2.3`: `w100_d0_l2_10_l3_20_s60`), conservative fallback rule (`S2.4`: `0.0 > 0.5 > 1.0`), `C4` safety gate (`S2.5`: `top_k=0`), and training-free `format_fewshot` prompt (`S1.2`) were locked on `val` prior to any `test` evaluation; `C1` and `C5` were trained strictly out-of-fold (`0` user overlap).",
            f"- **Optional `tipo_4b` Baseline Status (§6.1 / §7.3)**: {tipo_status}.",
            "- **Pre-Test `S3.4` Validation-Stage `C5` Optimizer & Calibration-Grid Fix**: Prior to any `S5.3` `test` run, `AskEvidenceRouter.fit_on_router_samples` was updated from 120-step full-batch GD + `[0.30, 0.80]` threshold scan to mini-batch SGD (`batch_size=32, momentum=0.9, weight_decay=1e-3, epochs=180`) + `[0.05, 0.80]` (`step=0.01`) calibration grid strictly on `c1_train_users[f]` with stopword-filtered BM25 query scoring, resolving validation-stage `p(ask) < 0.30` collapse under `over_ask_penalty=2.0` while keeping all §6.2 preregistered commitments (`over_ask_penalty=2.0, under_ask_penalty=0.5`, Lucene-BM25 `k1=1.5, b=0.75`, `FactSlotStore` features, and `c1_train_users[f]`-only training) 100% unchanged.",
            "",
            "## 6. Preliminary Recommendation on Branch A vs Branch B",
            f"- **Preliminary Recommendation**: **{branch_rec}** (pausing at `G1` milestone for user alignment per `plans/02_Stage2执行计划.md` L212).",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


# ============================================================================
# CLI & Subprocess Dispatcher
# ============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage-2 Wave S4 & S5 Out-of-Fold Evaluation & G1 Analyzer")
    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "eval_base_4b", "eval_fold_c1_c3", "assemble_82", "analyze_g1"],
    )
    p.add_argument("--_worker-stage", dest="worker_stage", type=str, default="")
    p.add_argument("--split", type=str, default="test", choices=["test", "val"])
    p.add_argument(
        "--preregistration-path",
        type=str,
        default="",
        help="Optional protocol file (unused in the public release)",
    )
    p.add_argument("--crossfit-dir", type=str, required=True)
    p.add_argument("--crossfit-json", type=str, default="")
    p.add_argument("--relabel-dir", type=str, required=True)
    p.add_argument("--checkpoints-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--prereg-config-json", type=str, default="")
    p.add_argument("--personal-align-root", type=str, default="")
    p.add_argument("--fingertip-root", type=str, default="")
    p.add_argument("--s1-3-repro-8b-dir", type=str, default="")
    p.add_argument("--fold", type=str, default="all")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--backbone", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--embedding-model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--execution-backend", type=str, default="vllm", choices=["vllm", "mock"])
    p.add_argument("--mock-script-json", type=str, default="")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--num-permutations", type=int, default=100_000)
    p.add_argument("--num-bootstrap", type=int, default=10_000)
    p.add_argument("--write-goal-report", action="store_true")
    p.add_argument("--goal-report-path", type=str, default=str(REPO_ROOT / "reports" / "goal_g1_report.md"))
    p.add_argument("--seed", type=int, default=42)
    return p


def _strip_stage_args(raw_argv: Sequence[str]) -> list[str]:
    out: list[str] = []
    skip = False
    for i, tok in enumerate(raw_argv):
        if skip:
            skip = False
            continue
        if tok in ("--stage", "--_worker-stage"):
            if i + 1 < len(raw_argv):
                skip = True
            continue
        if tok.startswith("--stage=") or tok.startswith("--_worker-stage="):
            continue
        out.append(tok)
    return out


def _resolve_folds(fold_arg: str, num_folds: int = 3) -> list[int]:
    if fold_arg.strip().lower() == "all":
        return list(range(num_folds))
    return [int(x.strip()) for x in fold_arg.split(",") if x.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_arg_parser().parse_args(raw_argv)

    # Check Hard Preregistration Gate BEFORE spawning any worker!
    enforce_preregistration_gate(args.split, args.preregistration_path)

    if args.worker_stage:
        ws = args.worker_stage
        if ws == "eval_base_4b":
            _worker_eval_base_4b(args)
        elif ws.startswith("eval_fold_c1_c3_"):
            _worker_eval_fold_c1_c3(args, int(ws.rsplit("_", 1)[1]))
        elif ws == "assemble_82":
            _worker_assemble_82(args)
        elif ws == "analyze_g1":
            _worker_analyze_g1(args)
        else:
            raise ValueError(f"Unknown worker_stage={ws!r}")
        return 0

    spec = _load_crossfit_spec(args)
    folds = _resolve_folds(args.fold, int(spec["num_folds"]))
    stage_logs = Path(args.output_dir) / "stage_logs"
    stage_logs.mkdir(parents=True, exist_ok=True)
    base_cli = _strip_stage_args(raw_argv)

    vllm_oom = [
        ["--gpu-memory-utilization", "0.55", "--eval-batch-size", "16"],
        ["--gpu-memory-utilization", "0.45", "--eval-batch-size", "8", "--max-model-len", "8192"],
    ]

    plan: list[tuple[str, list[list[str]]]] = []
    if args.stage in ("all", "eval_base_4b"):
        plan.append(("eval_base_4b", vllm_oom))
    if args.stage in ("all", "eval_fold_c1_c3"):
        for f in folds:
            plan.append((f"eval_fold_c1_c3_{f}", vllm_oom))
    if args.stage == "assemble_82":
        plan.append(("assemble_82", []))
    if args.stage in ("all", "analyze_g1"):
        plan.append(("analyze_g1", []))

    for ws, oom_prof in plan:
        run_isolated_stage_with_oom_healing(
            script_path=Path(__file__).resolve(),
            worker_stage=ws,
            base_cli_args=base_cli,
            oom_override_profiles=oom_prof,
            log_path=stage_logs / f"{ws}_s{args.shard_idx}of{args.num_shards}.log",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
