#!/usr/bin/env python3
"""Deliverable 4: Week-3 Stop-Loss Gate Pilot & Empirical History Sweep Runner (`run_gate_pilot.py`).

Supports multi-GPU / multi-node sharding (`--shard-idx` / `--num-shards`) across
multiple GPUs / machines, with isolated CUDA child
subprocesses and automatic OOM self-healing:
  (a) Main Gate comparison on `gate_15_users.json` (`>=15` held-out users) or `all25`:
      - `Zero-shot 4B`, `Full-History`, `RAG top-k`, `HIM-Agent`,
      - `C1 Merged LoRA`, `C1 + RAG` (Critical Gate Comparator),
      - `MiniMe (C1 + C3, r=8)`, `MiniMe (C1 + C3, r=16)`,
      - `MiniMe w/o L_prin/L_replay` (`lambda_2=0, lambda_3=0` calibration ablation),
      plus `AndroidControl` anchor retention evaluation.
  (b) Empirical History-Length Sweep (`H in [10, 25, 50, 100, 150]` episodes/user),
      logging step-level `.jsonl` files (`history_sweep/H<H>/<slug>_steps.jsonl`) with real
      `CSR` and `prompt_tokens / step` for 100% data-driven `plot_motivation_fig.py`.
  (c) Exports `gate_metrics.json`, `gate_summary.md`, and categorized `failure_cases.jsonl`.
"""

from __future__ import annotations

from collections import defaultdict
import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minime.agent.base import MockDeterministicBackend, VLLMMultiLoRABackend
from minime.agent.minime_agent import MiniMeAgent
from minime.agent.schema import GUIAction, RouterDecision, parse_action
from minime.ask.router import AskEvidenceRouter
from minime.baselines import (
    FullHistoryAgent,
    HIMAgent,
    MergedLoRAAgent,
    MergedLoRARAGAgent,
    RAGAgent,
    ZeroMemAgent,
)
from minime.data.schema import UnifiedEpisode, read_steps_jsonl
from minime.eval import evaluate_agent_on_episodes, evaluate_anchor_steps
from minime.eval.android_intent import StepEvalOutcome, compute_android_intent_metrics
from minime.eval.fingertip import (
    FingerTipEpisodeResult,
    aggregate_fingertip_metrics,
    evaluate_fingertip_episode,
    find_opposite_group_reference_episode,
)
from minime.relabel.fact_slots import FactSlotStore
from minime.relabel.hindsight import HindsightRelabelRunner, VLLMTeacherClient
from minime.train.c1_shared_lora import (
    SharedLoRAConfig,
    SharedTaskLoRATrainer,
    merge_lora_adapter_into_backbone,
    verify_zero_user_leakage,
)
from minime.train.c3_user_lora import (
    PerUserLoRATrainer,
    UserLoRAConfig,
    estimate_user_lora_storage_mb,
    load_anchor_samples,
    load_c3_shared_backbone_and_processor,
)
from scripts.pipeline.common import (
    build_deterministic_mock_teacher,
    categorize_failures_from_step_jsonl,
    load_fact_store_if_exists,
    load_materialized_split_dir,
    load_relabeled_episodes,
    relabeled_to_history_records,
    relabeled_to_router_docs,
    run_isolated_stage_with_oom_healing,
    save_relabeled_episodes,
    shard_items,
    unified_to_raw_episode,
)


def _parse_history_buckets(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return sorted(set(v for v in vals if v > 0))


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


def _is_completed_step_jsonl(
    step_log: Path,
    eval_episodes: Sequence[UnifiedEpisode],
) -> list[dict[str, Any]] | None:
    """Return parsed JSONL rows iff `step_log` exists and matches every `(episode_id, step_idx)` in `eval_episodes`."""
    if not step_log.is_file():
        return None
    non_empty_episodes = [ep for ep in eval_episodes if ep.steps]
    expected_keys = [(s.episode_id, s.step_idx) for ep in non_empty_episodes for s in ep.steps]
    if not expected_keys:
        return None

    rows: list[dict[str, Any]] = []
    try:
        with step_log.open("r", encoding="utf-8") as sf:
            for line in sf:
                if not line.strip():
                    continue
                rows.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        return None

    if len(rows) != len(expected_keys):
        return None
    actual_keys = [(str(r.get("episode_id", "")), int(r.get("step_idx", -1))) for r in rows]
    if actual_keys != expected_keys:
        return None
    return rows


def _try_resume_completed_step_log(
    step_log: Path,
    agent_name: str,
    backbone_name: str,
    per_user_storage_mb: float,
    eval_episodes: Sequence[UnifiedEpisode],
    user_history_lengths: dict[str, int] | None = None,
    reference_pool_for_fingertip: Sequence[UnifiedEpisode] | None = None,
) -> dict[str, Any] | None:
    """Reconstruct the exact `evaluate_agent_on_episodes` report dict from an already-complete `*_steps.jsonl`."""
    rows = _is_completed_step_jsonl(step_log, eval_episodes)
    if rows is None:
        return None

    non_empty_episodes = [ep for ep in eval_episodes if ep.steps]
    step_meta = [
        (ep_pos, ep, step, _history_bucket_label((user_history_lengths or {}).get(ep.user_id, 0)))
        for ep_pos, ep in enumerate(non_empty_episodes)
        for step in ep.steps
    ]

    step_outcomes: list[StepEvalOutcome] = []
    ep_pred_map: dict[int, list[GUIAction]] = defaultdict(list)
    bucket_outcomes: dict[str, list[StepEvalOutcome]] = defaultdict(list)
    bucket_tokens: dict[str, list[int]] = defaultdict(list)
    bucket_latencies: dict[str, list[float]] = defaultdict(list)
    router_counts = {d.value: 0 for d in RouterDecision}

    p_toks: list[int] = []
    c_toks: list[int] = []
    t_toks: list[int] = []
    lats: list[float] = []
    vrams: list[float] = []

    for (ep_pos, ep, step, b_label), row in zip(step_meta, rows):
        pred_act = parse_action(row["pred_action"])
        gt_act = parse_action(row["gt_action"])
        ep_pred_map[ep_pos].append(pred_act)

        outcome = StepEvalOutcome(
            episode_id=step.episode_id,
            step_idx=step.step_idx,
            user_id=step.user_id,
            type_match=int(bool(row["type_match"])),
            step_success=int(bool(row["step_success"])),
            pred_action=pred_act,
            gt_action=gt_act,
            intent_class=step.intent_class or ep.intent_class,
            norm_coord_distance=(
                float(row["norm_coord_distance"]) if row.get("norm_coord_distance") is not None else None
            ),
        )
        step_outcomes.append(outcome)
        bucket_outcomes[b_label].append(outcome)

        pt = int(row["prompt_tokens"])
        ct = int(row["completion_tokens"])
        tt = int(row.get("total_tokens", pt + ct))
        lat = float(row["latency_ms"])
        vram = float(row.get("peak_vram_mb", 0.0))
        r_dec = str(row.get("router_decision", RouterDecision.INFER.value))
        if r_dec in router_counts:
            router_counts[r_dec] += 1

        p_toks.append(pt)
        c_toks.append(ct)
        t_toks.append(tt)
        lats.append(lat)
        vrams.append(vram)
        bucket_tokens[b_label].append(tt)
        bucket_latencies[b_label].append(lat)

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

    n = len(step_outcomes)
    ai_metrics = compute_android_intent_metrics(step_outcomes)
    ft_metrics = aggregate_fingertip_metrics(ft_results)
    cost_summary = {
        "agent_name": agent_name,
        "backbone_name": backbone_name,
        "num_steps": n,
        "mean_prompt_tokens": round(sum(p_toks) / n, 2),
        "mean_completion_tokens": round(sum(c_toks) / n, 2),
        "mean_total_tokens": round(sum(t_toks) / n, 2),
        "mean_latency_ms": round(sum(lats) / n, 3),
        "max_peak_vram_mb": round(max(vrams), 2) if vrams else 0.0,
        "per_user_storage_mb": round(per_user_storage_mb, 3),
        "router_counts": router_counts,
    }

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
        "agent_name": agent_name,
        "backbone_name": backbone_name,
        "android_intent": ai_metrics,
        "fingertip": ft_metrics,
        "efficiency": cost_summary,
        "cost_vs_history_curve": curve,
    }


def _worker_relabel(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    bundle, eval_users, _ = load_materialized_split_dir(args.split_dir, user_subset=args.user_subset)
    verify_zero_user_leakage(bundle.c1_train_users, eval_users)

    all_users_ordered = list(bundle.c1_train_users) + list(eval_users)
    my_users = shard_items(all_users_ordered, args.shard_idx, args.num_shards)

    if args.execution_backend == "mock":
        runner = HindsightRelabelRunner(teacher_fn=build_deterministic_mock_teacher)
    else:
        teacher = VLLMTeacherClient(
            model_name_or_path=args.teacher_model,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_tokens=512,
        )
        runner = HindsightRelabelRunner(teacher_fn=teacher, batch_teacher_fn=teacher.generate_batch)

    relabel_root = out_dir / "relabel"
    users_root = relabel_root / "users"
    slots_root = relabel_root / "fact_slots"
    c1_set = set(bundle.c1_train_users)

    for uid in my_users:
        user_json = users_root / f"{uid}.json"
        slot_json = slots_root / f"{uid}_slots.json"
        if user_json.is_file() and slot_json.is_file():
            continue
        hist_eps = sorted(bundle.per_user_splits[uid].history, key=lambda e: (e.ts, e.episode_id))
        # Cap C1 train users ONLY (e.g. 35 eps/user * 57 users = ~2,000 C1 episodes);
        # keep 100% of chronological history for every held-out `eval_user`!
        if uid in c1_set and args.c1_max_episodes_per_user > 0 and len(hist_eps) > args.c1_max_episodes_per_user:
            hist_eps = hist_eps[-args.c1_max_episodes_per_user :]
        raw_eps = [unified_to_raw_episode(e) for e in hist_eps]
        rel_eps, stores = runner.relabel_episodes(raw_eps, induce_principles=True, extract_facts=True)
        save_relabeled_episodes(rel_eps, user_json)
        stores.get(uid, FactSlotStore(user_id=uid)).save_json(slot_json)

    # Assemble combined C1 relabeled file once all C1 user JSONs exist on disk
    if all((users_root / f"{u}.json").is_file() for u in bundle.c1_train_users):
        merged_c1 = []
        for u in bundle.c1_train_users:
            u_rel = sorted(
                load_relabeled_episodes(users_root / f"{u}.json"),
                key=lambda e: (e.timestamp, e.episode_id),
            )
            if args.c1_max_episodes_per_user > 0 and len(u_rel) > args.c1_max_episodes_per_user:
                u_rel = u_rel[-args.c1_max_episodes_per_user :]
            merged_c1.extend(u_rel)
        verify_zero_user_leakage([e.user_id for e in merged_c1], eval_users)
        save_relabeled_episodes(merged_c1, relabel_root / "c1_train_relabeled.json")


def _worker_train_c1(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    bundle, eval_users, _ = load_materialized_split_dir(args.split_dir, user_subset=args.user_subset)
    users_root = out_dir / "relabel" / "users"
    c1_file = out_dir / "relabel" / "c1_train_relabeled.json"
    if all((users_root / f"{u}.json").is_file() for u in bundle.c1_train_users):
        c1_eps = []
        for u in bundle.c1_train_users:
            u_rel = sorted(
                load_relabeled_episodes(users_root / f"{u}.json"),
                key=lambda e: (e.timestamp, e.episode_id),
            )
            if args.c1_max_episodes_per_user > 0 and len(u_rel) > args.c1_max_episodes_per_user:
                u_rel = u_rel[-args.c1_max_episodes_per_user :]
            c1_eps.extend(u_rel)
        save_relabeled_episodes(c1_eps, c1_file)
    elif c1_file.is_file():
        c1_eps = load_relabeled_episodes(c1_file)
    else:
        raise FileNotFoundError(f"Missing C1 relabeled data at {c1_file} and {users_root}")

    verify_zero_user_leakage([e.user_id for e in c1_eps], eval_users)
    c1_dir = out_dir / "checkpoints" / "c1_shared"
    eff_c1_steps = (
        args.max_train_steps
        if args.max_train_steps is not None
        else (args.c1_max_opt_steps if args.c1_max_opt_steps > 0 else None)
    )

    cfg = SharedLoRAConfig(
        backbone_model=args.backbone,
        lora_rank=64,
        lora_alpha=128,
        learning_rate=1e-4,
        warmup_ratio=0.10,
        epochs=args.c1_epochs,
        max_train_steps=eff_c1_steps,
        per_device_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        max_seq_length=args.max_seq_length,
        freeze_vision_tower=True,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    trainer = SharedTaskLoRATrainer(cfg)
    trainer.export_swift_dataset_and_cmd(c1_eps, c1_dir, eval_user_ids=eval_users)

    if (
        args.execution_backend != "mock"
        and (c1_dir / "c1_lora_adapter" / "adapter_config.json").is_file()
        and (c1_dir / "train_summary.json").is_file()
    ):
        print(f"[C1] Resuming from completed adapter at {c1_dir / 'c1_lora_adapter'}", flush=True)
        return

    if args.execution_backend == "mock":
        ad_dir = c1_dir / "c1_lora_adapter"
        ad_dir.mkdir(parents=True, exist_ok=True)
        (ad_dir / "adapter_config.json").write_text(json.dumps({"r": 64}), encoding="utf-8")
        summary = {"adapter_dir": str(ad_dir), "num_records": len(c1_eps), "final_loss": 0.8}
    else:
        summary = trainer.train_peft_gpu(c1_eps, c1_dir, eval_user_ids=eval_users)

    (c1_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _worker_merge_c1(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    adapter_dir = out_dir / "checkpoints" / "c1_shared" / "c1_lora_adapter"
    merged_dir = out_dir / "checkpoints" / "c1_merged_backbone"
    if args.execution_backend != "mock" and (merged_dir / "config.json").is_file():
        print(f"[C1 Merge] Resuming from completed merged backbone at {merged_dir}", flush=True)
        return
    if args.execution_backend == "mock":
        merged_dir.mkdir(parents=True, exist_ok=True)
        (merged_dir / "merged_manifest.json").write_text(json.dumps({"base": args.backbone}), encoding="utf-8")
    else:
        merge_lora_adapter_into_backbone(
            backbone_model=args.backbone,
            adapter_dir=adapter_dir,
            output_merged_dir=merged_dir,
            bf16=True,
        )


def _train_c3_variant_for_users(
    args: argparse.Namespace,
    variant_slug: str,
    rank: int,
    lambda_2: float,
    lambda_3: float,
    user_ids: list[str],
    history_cap: int | None = None,
    preloaded_base_model: Any = None,
    preloaded_processor: Any = None,
) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    merged_backbone = out_dir / "checkpoints" / "c1_merged_backbone"
    variant_dir = out_dir / "checkpoints" / variant_slug
    variant_dir.mkdir(parents=True, exist_ok=True)

    anchors = (
        load_anchor_samples(args.anchor_jsonl)
        if (lambda_3 > 0 and args.anchor_jsonl and Path(args.anchor_jsonl).is_file())
        else []
    )
    eff_c3_steps = (
        args.max_train_steps
        if args.max_train_steps is not None
        else (min(args.c3_max_opt_steps, 60) if args.c3_max_opt_steps > 0 else None)
    )
    c3_batch_size = min(args.per_device_batch_size, 2)
    cfg = UserLoRAConfig(
        c1_merged_backbone=str(merged_backbone) if args.execution_backend != "mock" else args.backbone,
        lora_rank=rank,
        lora_alpha=rank * 2,
        learning_rate=2e-4,
        warmup_ratio=0.10,
        epochs=args.c3_epochs,
        max_train_steps=eff_c3_steps,
        per_device_batch_size=c3_batch_size,
        gradient_accumulation_steps=1,
        max_seq_length=args.max_seq_length,
        lambda_1=0.3,
        lambda_2=lambda_2,
        lambda_3=lambda_3,
        freeze_vision_tower=True,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    trainer = PerUserLoRATrainer(cfg)
    results: dict[str, Any] = {}

    for uid in user_ids:
        summary_file = variant_dir / f"summary_{uid}.json"
        existing_adapter_cfg = variant_dir / f"user_lora_{uid}" / "adapter_config.json"
        if args.execution_backend != "mock" and summary_file.is_file() and existing_adapter_cfg.is_file():
            results[uid] = json.loads(summary_file.read_text(encoding="utf-8"))
            continue

        all_u_eps = sorted(
            load_relabeled_episodes(out_dir / "relabel" / "users" / f"{uid}.json"),
            key=lambda e: (e.timestamp, e.episode_id),
        )
        u_eps = all_u_eps[-history_cap:] if (history_cap is not None and len(all_u_eps) > history_cap) else all_u_eps
        f_store = load_fact_store_if_exists(out_dir / "relabel" / "fact_slots" / f"{uid}_slots.json", uid)

        # Chronological last 10% of user history (>=1 ep when len>=5) as early-stopping validation
        if len(u_eps) >= 5:
            v_cut = max(1, len(u_eps) // 10)
            tr_eps, va_eps = u_eps[:-v_cut], u_eps[-v_cut:]
        else:
            tr_eps, va_eps = u_eps, []

        if args.execution_backend == "mock":
            u_dir = variant_dir / f"user_lora_{uid}"
            u_dir.mkdir(parents=True, exist_ok=True)
            (u_dir / "adapter_model.safetensors").write_bytes(b"mock_c3" * 32)
            results[uid] = {
                "user_id": uid,
                "adapter_dir": str(u_dir),
                "lora_rank": rank,
                "history_episodes_used": len(u_eps),
                "storage_mb_measured": estimate_user_lora_storage_mb(lora_rank=rank),
                "storage_mb_analytical": estimate_user_lora_storage_mb(lora_rank=rank),
                "gpu_minutes": 0.1,
            }
        else:
            res = trainer.train_user_adapter_gpu(
                user_id=uid,
                train_episodes=tr_eps,
                val_episodes=va_eps,
                output_dir=variant_dir,
                anchor_samples=anchors,
                fact_store=f_store,
                preloaded_base_model=preloaded_base_model,
                preloaded_processor=preloaded_processor,
            )
            res["history_episodes_used"] = len(u_eps)
            results[uid] = res

        summary_file.write_text(
            json.dumps(results[uid], ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return results


def _worker_train_c3(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    _, eval_users, _ = load_materialized_split_dir(args.split_dir, user_subset=args.user_subset)
    my_users = shard_items(eval_users, args.shard_idx, args.num_shards)

    preloaded_base_model: Any = None
    preloaded_processor: Any = None
    if args.execution_backend != "mock" and my_users:
        preloaded_base_model, preloaded_processor = load_c3_shared_backbone_and_processor(
            backbone_model=str(out_dir / "checkpoints" / "c1_merged_backbone"),
            bf16=True,
            freeze_vision_tower=True,
            gradient_checkpointing=args.gradient_checkpointing,
        )

    # 1. Primary MiniMe C3 (`r=8`), Rank Ablation (`r=16`), and Loss Calibration Ablation (`w/o L_prin/L_replay`)
    _train_c3_variant_for_users(
        args,
        "c3_r8",
        rank=8,
        lambda_2=0.1,
        lambda_3=0.2,
        user_ids=my_users,
        preloaded_base_model=preloaded_base_model,
        preloaded_processor=preloaded_processor,
    )
    _train_c3_variant_for_users(
        args,
        "c3_r16",
        rank=16,
        lambda_2=0.1,
        lambda_3=0.2,
        user_ids=my_users,
        preloaded_base_model=preloaded_base_model,
        preloaded_processor=preloaded_processor,
    )
    _train_c3_variant_for_users(
        args,
        "c3_r8_no_prin_replay",
        rank=8,
        lambda_2=0.0,
        lambda_3=0.0,
        user_ids=my_users,
        preloaded_base_model=preloaded_base_model,
        preloaded_processor=preloaded_processor,
    )

    # 2. Per-history-budget C3 adapters (`H in [10, 25, 50, 100, 150]`) for empirical Motivation curve
    if not args.skip_history_sweep:
        for h_cap in _parse_history_buckets(args.history_buckets):
            _train_c3_variant_for_users(
                args,
                f"c3_r8_H{h_cap}",
                rank=8,
                lambda_2=0.1,
                lambda_3=0.2,
                user_ids=my_users,
                history_cap=h_cap,
                preloaded_base_model=preloaded_base_model,
                preloaded_processor=preloaded_processor,
            )


def _worker_eval_base(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    bundle, eval_users, _ = load_materialized_split_dir(args.split_dir, user_subset=args.user_subset)
    eval_eps = [ep for uid in eval_users for ep in bundle.per_user_splits[uid].test]
    all_pool = [ep for u in bundle.per_user_splits.values() for ep in (u.history + u.test)]
    hist_lens = {uid: len(bundle.per_user_splits[uid].history) for uid in eval_users}

    full_relabeled = {
        uid: sorted(
            load_relabeled_episodes(out_dir / "relabel" / "users" / f"{uid}.json"),
            key=lambda e: (e.timestamp, e.episode_id),
        )
        for uid in eval_users
    }
    user_histories = {uid: relabeled_to_history_records(eps) for uid, eps in full_relabeled.items()}

    emb_name = None if args.execution_backend == "mock" else args.embedding_model
    backend_holder: dict[str, Any] = {}

    def _get_backend() -> Any:
        if "backend" not in backend_holder:
            if args.execution_backend == "mock":
                backend_holder["backend"] = MockDeterministicBackend(default_action=GUIAction.click(500, 500))
            else:
                backend_holder["backend"] = VLLMMultiLoRABackend(
                    model_name_or_path=args.backbone,
                    enable_lora=False,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                    guided_backend="xgrammar",
                    guided_mode="json",
                )
        return backend_holder["backend"]

    logs_dir = out_dir / "eval_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    partial: dict[str, Any] = {}

    base_specs = [
        ("zero_shot_4b", "Zero-shot 4B"),
        ("full_history", "Full-History"),
        ("rag_topk", "RAG top-k"),
        ("him_agent", "HIM-Agent"),
    ]
    for slug, display_name in base_specs:
        step_log = logs_dir / f"{slug}_steps.jsonl"
        resumed = _try_resume_completed_step_log(
            step_log=step_log,
            agent_name=display_name,
            backbone_name=args.backbone,
            per_user_storage_mb=0.0,
            eval_episodes=eval_eps,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=all_pool,
        )
        if resumed is not None:
            partial[display_name] = {**resumed, "step_log_path": str(step_log)}
            continue

        be = _get_backend()
        if slug == "zero_shot_4b":
            ag: Any = ZeroMemAgent(backbone_name=args.backbone, backend=be)
        elif slug == "full_history":
            ag = FullHistoryAgent(backbone_name=args.backbone, backend=be, user_histories=user_histories)
        elif slug == "rag_topk":
            ag = RAGAgent(backbone_name=args.backbone, backend=be, user_histories=user_histories, top_k=5)
        else:
            ag = HIMAgent(backbone_name=args.backbone, backend=be, embedding_model_name=emb_name)
            for uid, h_recs in user_histories.items():
                ag.build_hierarchical_memory(uid, h_recs)

        ag.agent_name = display_name
        rep = evaluate_agent_on_episodes(
            agent=ag,
            eval_episodes=eval_eps,
            use_ambiguous_instruction=True,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=all_pool,
            output_jsonl_path=step_log,
        )
        partial[display_name] = {**rep, "step_log_path": str(step_log)}

    # Also run base-backbone history-length sweep (`Full-History`, `RAG top-k`, `HIM-Agent`) in same vLLM session!
    if not args.skip_history_sweep:
        for h_cap in _parse_history_buckets(args.history_buckets):
            h_dir = out_dir / "history_sweep" / f"H{h_cap}"
            h_dir.mkdir(parents=True, exist_ok=True)
            sweep_specs = [
                ("full_history", "Full-History"),
                ("rag_topk", "RAG top-k"),
                ("him_agent", "HIM-Agent"),
            ]
            pending_specs = [
                (slug, display_name)
                for slug, display_name in sweep_specs
                if _is_completed_step_jsonl(h_dir / f"{slug}_steps.jsonl", eval_eps) is None
            ]
            if not pending_specs:
                continue

            capped_hist = {uid: recs[-h_cap:] for uid, recs in user_histories.items()}
            capped_lens = {uid: min(len(user_histories[uid]), h_cap) for uid in eval_users}
            be = _get_backend()

            for slug, display_name in pending_specs:
                if slug == "full_history":
                    ag = FullHistoryAgent(backbone_name=args.backbone, backend=be, user_histories=capped_hist)
                elif slug == "rag_topk":
                    ag = RAGAgent(backbone_name=args.backbone, backend=be, user_histories=capped_hist, top_k=5)
                else:
                    ag = HIMAgent(backbone_name=args.backbone, backend=be, embedding_model_name=emb_name)
                    for uid, h_recs in capped_hist.items():
                        ag.build_hierarchical_memory(uid, h_recs)
                ag.agent_name = display_name
                evaluate_agent_on_episodes(
                    agent=ag,
                    eval_episodes=eval_eps,
                    use_ambiguous_instruction=True,
                    user_history_lengths=capped_lens,
                    output_jsonl_path=h_dir / f"{slug}_steps.jsonl",
                )

    (logs_dir / "base_eval_metrics.json").write_text(
        json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _load_variant_avg_storage_mb(variant_dir: Path, eval_users: list[str], fallback_rank: int) -> float:
    vals: list[float] = []
    for uid in eval_users:
        p = variant_dir / f"summary_{uid}.json"
        if p.is_file():
            vals.append(float(json.loads(p.read_text(encoding="utf-8")).get("storage_mb_measured", 0.0)))
    return round(sum(vals) / len(vals), 3) if vals else estimate_user_lora_storage_mb(lora_rank=fallback_rank)


def _worker_eval_c1_and_aggregate(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    bundle, eval_users, manifest = load_materialized_split_dir(args.split_dir, user_subset=args.user_subset)
    eval_eps = [ep for uid in eval_users for ep in bundle.per_user_splits[uid].test]
    all_pool = [ep for u in bundle.per_user_splits.values() for ep in (u.history + u.test)]
    hist_lens = {uid: len(bundle.per_user_splits[uid].history) for uid in eval_users}

    full_relabeled = {
        uid: sorted(
            load_relabeled_episodes(out_dir / "relabel" / "users" / f"{uid}.json"),
            key=lambda e: (e.timestamp, e.episode_id),
        )
        for uid in eval_users
    }
    user_histories = {uid: relabeled_to_history_records(eps) for uid, eps in full_relabeled.items()}
    fact_stores = {
        uid: load_fact_store_if_exists(out_dir / "relabel" / "fact_slots" / f"{uid}_slots.json", uid)
        for uid in eval_users
    }

    merged_backbone = str(out_dir / "checkpoints" / "c1_merged_backbone")
    lora_registry: dict[str, str] = {}
    for variant_slug in ["c3_r8", "c3_r16", "c3_r8_no_prin_replay"]:
        vdir = out_dir / "checkpoints" / variant_slug
        for uid in eval_users:
            lora_registry[f"{variant_slug}::{uid}"] = str(vdir / f"user_lora_{uid}")

    if not args.skip_history_sweep:
        for h_cap in _parse_history_buckets(args.history_buckets):
            vdir = out_dir / "checkpoints" / f"c3_r8_H{h_cap}"
            for uid in eval_users:
                lora_registry[f"c3_r8_H{h_cap}::{uid}"] = str(vdir / f"user_lora_{uid}")

    backend_holder: dict[str, Any] = {}

    def _get_backend() -> Any:
        if "backend" not in backend_holder:
            if args.execution_backend == "mock":
                backend_holder["backend"] = MockDeterministicBackend(default_action=GUIAction.click(500, 500))
            else:
                backend_holder["backend"] = VLLMMultiLoRABackend(
                    model_name_or_path=merged_backbone,
                    enable_lora=True,
                    max_lora_rank=16,
                    max_loras=8,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                    guided_backend="xgrammar",
                    guided_mode="json",
                    lora_path_registry=lora_registry,
                )
        return backend_holder["backend"]

    router = AskEvidenceRouter()
    for uid, eps in full_relabeled.items():
        router.index_user_history(uid, relabeled_to_router_docs(eps))

    def _make_minime_for_variant(variant_slug: str, display_name: str, fallback_rank: int) -> MiniMeAgent:
        mb = _load_variant_avg_storage_mb(out_dir / "checkpoints" / variant_slug, eval_users, fallback_rank)
        ag = MiniMeAgent(
            backbone_name=args.backbone,
            backend=_get_backend(),
            router=router,
            fact_stores=fact_stores,
            per_user_storage_mb=mb,
            use_user_lora=True,
            lora_adapter_prefix=variant_slug,
            allow_ask_short_circuit=False,
        )
        ag.agent_name = display_name
        return ag

    logs_dir = out_dir / "eval_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    base_path = logs_dir / "base_eval_metrics.json"
    all_methods: dict[str, Any] = json.loads(base_path.read_text(encoding="utf-8")) if base_path.is_file() else {}

    # 1. C1 Merged LoRA & C1 + RAG (Critical Gate Comparator)
    for slug, display_name in [
        ("c1_merged_lora", "C1 Merged LoRA"),
        ("c1_plus_rag", "C1 + RAG"),
    ]:
        step_log = logs_dir / f"{slug}_steps.jsonl"
        resumed = _try_resume_completed_step_log(
            step_log=step_log,
            agent_name=display_name,
            backbone_name=args.backbone,
            per_user_storage_mb=0.0,
            eval_episodes=eval_eps,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=all_pool,
        )
        if resumed is not None:
            all_methods[display_name] = {**resumed, "step_log_path": str(step_log)}
            continue

        be = _get_backend()
        if slug == "c1_merged_lora":
            ag: Any = MergedLoRAAgent(backbone_name=args.backbone, backend=be, shared_adapter_id=None)  # type: ignore[arg-type]
        else:
            ag = MergedLoRARAGAgent(
                backbone_name=args.backbone,
                backend=be,
                user_histories=user_histories,
                shared_adapter_id=None,  # type: ignore[arg-type]
                top_k=5,
            )
        ag.agent_name = display_name
        rep = evaluate_agent_on_episodes(
            agent=ag,
            eval_episodes=eval_eps,
            use_ambiguous_instruction=True,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=all_pool,
            output_jsonl_path=step_log,
        )
        all_methods[display_name] = {**rep, "step_log_path": str(step_log)}

    # 2. MiniMe C3 Variants (`r=8`, `r=16`, `w/o L_prin/L_replay`)
    for slug, v_slug, display_name, rk in [
        ("minime_r8", "c3_r8", "MiniMe (C1 + C3, r=8)", 8),
        ("minime_r16", "c3_r16", "MiniMe (C1 + C3, r=16)", 16),
        ("minime_no_prin_replay", "c3_r8_no_prin_replay", "MiniMe w/o L_prin/L_replay", 8),
    ]:
        step_log = logs_dir / f"{slug}_steps.jsonl"
        mb = _load_variant_avg_storage_mb(out_dir / "checkpoints" / v_slug, eval_users, rk)
        resumed = _try_resume_completed_step_log(
            step_log=step_log,
            agent_name=display_name,
            backbone_name=args.backbone,
            per_user_storage_mb=mb,
            eval_episodes=eval_eps,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=all_pool,
        )
        if resumed is not None:
            all_methods[display_name] = {**resumed, "step_log_path": str(step_log)}
            continue

        mm_ag = _make_minime_for_variant(v_slug, display_name, rk)
        rep = evaluate_agent_on_episodes(
            agent=mm_ag,
            eval_episodes=eval_eps,
            use_ambiguous_instruction=True,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=all_pool,
            output_jsonl_path=step_log,
        )
        all_methods[display_name] = {**rep, "step_log_path": str(step_log)}

    # 3. AndroidControl Retention Anchor Check (on primary MiniMe r=8)
    anchor_retention: dict[str, Any] = {}
    ret_cache_path = logs_dir / "anchor_retention.json"
    if args.retention_jsonl and Path(args.retention_jsonl).is_file():
        if ret_cache_path.is_file():
            anchor_retention = json.loads(ret_cache_path.read_text(encoding="utf-8"))
        else:
            ret_steps = read_steps_jsonl(args.retention_jsonl)
            mm_ret = _make_minime_for_variant("c3_r8", "MiniMe (C1 + C3, r=8)", 8)
            anchor_retention = evaluate_anchor_steps(mm_ret, ret_steps)
            ret_cache_path.write_text(json.dumps(anchor_retention, indent=2), encoding="utf-8")

    # 4. C1+RAG & MiniMe Empirical History-Length Sweep (`H in [10, 25, 50, 100, 150]`)
    sweep_curve: dict[str, dict[str, dict[str, Any]]] = {}
    if not args.skip_history_sweep:
        for h_cap in _parse_history_buckets(args.history_buckets):
            capped_hist = {uid: recs[-h_cap:] for uid, recs in user_histories.items()}
            capped_lens = {uid: h_cap for uid in eval_users}
            h_dir = out_dir / "history_sweep" / f"H{h_cap}"
            h_dir.mkdir(parents=True, exist_ok=True)

            c1_rag_log = h_dir / "c1_plus_rag_steps.jsonl"
            if _is_completed_step_jsonl(c1_rag_log, eval_eps) is None:
                c1_rag_h = MergedLoRARAGAgent(
                    backbone_name=args.backbone,
                    backend=_get_backend(),
                    user_histories=capped_hist,
                    shared_adapter_id=None,  # type: ignore[arg-type]
                    top_k=5,
                )
                c1_rag_h.agent_name = "C1 + RAG"
                evaluate_agent_on_episodes(
                    agent=c1_rag_h,
                    eval_episodes=eval_eps,
                    use_ambiguous_instruction=True,
                    user_history_lengths=capped_lens,
                    output_jsonl_path=c1_rag_log,
                )

            mm_h_log = h_dir / "minime_r8_steps.jsonl"
            if _is_completed_step_jsonl(mm_h_log, eval_eps) is None:
                router_h = AskEvidenceRouter()
                for uid, eps in full_relabeled.items():
                    router_h.index_user_history(uid, relabeled_to_router_docs(eps[-h_cap:]))

                mm_h = _make_minime_for_variant(f"c3_r8_H{h_cap}", "MiniMe (C1 + C3, r=8)", 8)
                mm_h.router = router_h
                evaluate_agent_on_episodes(
                    agent=mm_h,
                    eval_episodes=eval_eps,
                    use_ambiguous_instruction=True,
                    user_history_lengths=capped_lens,
                    output_jsonl_path=mm_h_log,
                )

            # Aggregate exact metrics from all step JSONL files in `h_dir`
            bucket_key = str(h_cap)
            sweep_curve[bucket_key] = {}
            for step_f in sorted(h_dir.glob("*_steps.jsonl")):
                outcomes: list[StepEvalOutcome] = []
                p_toks: list[int] = []
                lats: list[float] = []
                m_label = step_f.stem.replace("_steps", "")
                with step_f.open("r", encoding="utf-8") as sf:
                    for line in sf:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        m_label = str(row.get("agent_name") or m_label)
                        outcomes.append(
                            StepEvalOutcome(
                                episode_id=str(row["episode_id"]),
                                step_idx=int(row["step_idx"]),
                                user_id=str(row["user_id"]),
                                type_match=bool(row["type_match"]),
                                step_success=bool(row["step_success"]),
                                pred_action=parse_action(row["pred_action"]),
                                gt_action=parse_action(row["gt_action"]),
                                norm_coord_distance=row.get("norm_coord_distance"),
                            )
                        )
                        p_toks.append(int(row["prompt_tokens"]))
                        lats.append(float(row["latency_ms"]))
                if outcomes:
                    ai = compute_android_intent_metrics(outcomes)
                    sweep_curve[bucket_key][m_label] = {
                        "history_budget_episodes": h_cap,
                        "num_steps": ai["num_steps"],
                        "num_episodes": ai["num_episodes"],
                        "CSR": ai["CSR"],
                        "SSR": ai["SSR"],
                        "mean_prompt_tokens": round(sum(p_toks) / len(p_toks), 2),
                        "mean_latency_ms": round(sum(lats) / len(lats), 3),
                        "step_log_path": str(step_f),
                    }

    # 5. Export `gate_metrics.json`, `gate_summary.md`, and `failure_cases.jsonl`
    compact_methods: dict[str, dict[str, Any]] = {}
    all_failures: list[dict[str, Any]] = []
    for m_name, rep in all_methods.items():
        compact_methods[m_name] = {
            "CSR": rep["android_intent"]["CSR"],
            "SSR": rep["android_intent"]["SSR"],
            "TypeAcc": rep["android_intent"]["TypeAcc"],
            "Sim2": rep["fingertip"]["Sim2"],
            "step_ratio": rep["fingertip"]["step_ratio"],
            "prompt_tokens_per_step": rep["efficiency"]["mean_prompt_tokens"],
            "latency_ms": rep["efficiency"]["mean_latency_ms"],
            "peak_vram_mb": rep["efficiency"]["max_peak_vram_mb"],
            "storage_mb_per_user": rep["efficiency"]["per_user_storage_mb"],
            "step_log_path": rep["step_log_path"],
        }
        all_failures.extend(categorize_failures_from_step_jsonl(Path(rep["step_log_path"]), m_name))

    with (out_dir / "failure_cases.jsonl").open("w", encoding="utf-8") as ff:
        for fail in all_failures:
            ff.write(json.dumps(fail, ensure_ascii=False) + "\n")

    best_minime_csr = max(
        compact_methods.get("MiniMe (C1 + C3, r=8)", {}).get("CSR", 0.0),
        compact_methods.get("MiniMe (C1 + C3, r=16)", {}).get("CSR", 0.0),
    )
    gate_rag_csr = compact_methods.get("C1 + RAG", {}).get("CSR", 0.0)
    csr_delta = round(best_minime_csr - gate_rag_csr, 4)

    gate_payload = {
        "pipeline": "stage1_week3_gate_pilot",
        "is_synthetic": args.execution_backend == "mock",
        "execution_backend": args.execution_backend,
        "backbone": args.backbone,
        "user_subset": args.user_subset,
        "num_eval_users": len(eval_users),
        "eval_user_ids": eval_users,
        "zero_user_leakage_verified": True,
        "gate_verdict": {
            "best_minime_CSR": best_minime_csr,
            "c1_plus_rag_CSR": gate_rag_csr,
            "csr_delta": csr_delta,
            "decision": "GO_FULL_MINIME" if csr_delta > 0.02 else "ANALYTICAL_SUBSTRATE_COMPARISON",
        },
        "anchor_retention": anchor_retention,
        "methods": compact_methods,
        "history_sweep_curve": sweep_curve,
        "failure_case_count": len(all_failures),
        "split_manifest": manifest,
    }
    (out_dir / "gate_metrics.json").write_text(
        json.dumps(gate_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Stage-1 Kill-Switch Gate Pilot Results",
        "",
        f"- **Backbone**: `{args.backbone}` | **Eval Users**: `{len(eval_users)}` (`{args.user_subset}`)",
        f"- **Gate Delta (`MiniMe` - `C1 + RAG` CSR)**: `{csr_delta * 100:+.2f}%` -> **`{gate_payload['gate_verdict']['decision']}`**",
        "",
        "| Method | CSR (%) | SSR (%) | Sim2 | Prompt Tok/Step | Latency (ms) | Storage/User (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m_name, row in compact_methods.items():
        md_lines.append(
            f"| {m_name} | {row['CSR'] * 100:.2f} | {row['SSR'] * 100:.2f} | "
            f"{row['Sim2']:.3f} | {row['prompt_tokens_per_step']:.1f} | "
            f"{row['latency_ms']:.1f} | {row['storage_mb_per_user']:.2f} |"
        )
    (out_dir / "gate_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Deliverable 4: Stage-1 Week-3 Gate Pilot Runner")
    p.add_argument("--split-dir", type=str, required=True, help="Path to materialized `gate_v1/`")
    p.add_argument("--anchor-jsonl", type=str, default="", help="Path to `anchor_replay_2000.jsonl`")
    p.add_argument("--retention-jsonl", type=str, default="", help="Path to `retention_eval_500.jsonl`")
    p.add_argument("--backbone", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--teacher-model", type=str, default="QuantTrio/Qwen3-VL-32B-Instruct-AWQ")
    p.add_argument("--embedding-model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--user-subset", type=str, default="gate15", choices=["gate15", "all25", "auto"])
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--history-buckets", type=str, default="10,25,50,100,150")
    p.add_argument("--skip-history-sweep", action="store_true")
    p.add_argument("--c1-epochs", type=int, default=2)
    p.add_argument("--c3-epochs", type=int, default=3)
    p.add_argument(
        "--c1-max-episodes-per-user",
        type=int,
        default=35,
        help="Cap episodes per C1 train user (35 * 57 = ~2,000 C1 eps); NEVER caps held-out eval users!",
    )
    p.add_argument(
        "--c1-max-opt-steps",
        type=int,
        default=300,
        help="Max optimizer updates for C1 shared LoRA (overridden if --max-train-steps is set).",
    )
    p.add_argument(
        "--c3-max-opt-steps",
        type=int,
        default=120,
        help="Max optimizer updates per C3 user LoRA (overridden if --max-train-steps is set).",
    )
    p.add_argument("--max-train-steps", type=int, default=None)
    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "relabel", "train_c1", "merge_c1", "train_c3", "eval_base", "eval_c1"],
    )
    p.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    p.add_argument("--per-device-batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--execution-backend", type=str, default="vllm", choices=["vllm", "mock"])
    p.add_argument("--_worker-stage", type=str, default="", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args._worker_stage:
        dispatch = {
            "relabel": _worker_relabel,
            "train_c1": _worker_train_c1,
            "merge_c1": _worker_merge_c1,
            "train_c3": _worker_train_c3,
            "eval_base": _worker_eval_base,
            "eval_c1": _worker_eval_c1_and_aggregate,
        }
        dispatch[args._worker_stage](args)
        return 0

    out_dir = Path(args.output_dir)
    logs_dir = out_dir / "stage_logs"
    script_file = Path(__file__).resolve()

    base_args = [
        "--split-dir",
        args.split_dir,
        "--anchor-jsonl",
        args.anchor_jsonl,
        "--retention-jsonl",
        args.retention_jsonl,
        "--backbone",
        args.backbone,
        "--teacher-model",
        args.teacher_model,
        "--embedding-model",
        args.embedding_model,
        "--output-dir",
        args.output_dir,
        "--user-subset",
        args.user_subset,
        "--shard-idx",
        str(args.shard_idx),
        "--num-shards",
        str(args.num_shards),
        "--history-buckets",
        args.history_buckets,
        "--c1-epochs",
        str(args.c1_epochs),
        "--c3-epochs",
        str(args.c3_epochs),
        "--c1-max-episodes-per-user",
        str(args.c1_max_episodes_per_user),
        "--c1-max-opt-steps",
        str(args.c1_max_opt_steps),
        "--c3-max-opt-steps",
        str(args.c3_max_opt_steps),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--per-device-batch-size",
        str(args.per_device_batch_size),
        "--grad-accum-steps",
        str(args.grad_accum_steps),
        "--max-seq-length",
        str(args.max_seq_length),
        "--execution-backend",
        args.execution_backend,
    ]
    if args.max_train_steps is not None:
        base_args.extend(["--max-train-steps", str(args.max_train_steps)])
    if args.skip_history_sweep:
        base_args.append("--skip-history-sweep")
    if args.gradient_checkpointing:
        base_args.append("--gradient-checkpointing")

    vllm_oom_fallbacks = [
        ["--gpu-memory-utilization", "0.60"],
        ["--gpu-memory-utilization", "0.45"],
        ["--gpu-memory-utilization", "0.35"],
    ]
    train_oom_fallbacks = [
        ["--per-device-batch-size", "1", "--grad-accum-steps", "8", "--gradient-checkpointing"],
        [
            "--per-device-batch-size",
            "1",
            "--grad-accum-steps",
            "8",
            "--max-seq-length",
            "1536",
            "--gradient-checkpointing",
        ],
    ]

    stages = (
        ["relabel", "train_c1", "merge_c1", "train_c3", "eval_base", "eval_c1"]
        if args.stage == "all"
        else [args.stage]
    )
    records = []
    for st in stages:
        fallbacks = vllm_oom_fallbacks if st in ("relabel", "eval_base", "eval_c1") else train_oom_fallbacks
        records.append(
            run_isolated_stage_with_oom_healing(
                script_path=script_file,
                worker_stage=st,
                base_cli_args=base_args,
                oom_override_profiles=fallbacks,
                log_path=logs_dir / f"{st}_shard{args.shard_idx}of{args.num_shards}.log",
            )
        )
    (out_dir / f"stage_manifest_shard{args.shard_idx}.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
