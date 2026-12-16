#!/usr/bin/env python3
"""Stage-2 Wave S3 Full 82-User 3-Fold Training Pipeline (`scripts/pipeline/run_s3_full82_train.py`).

Implements `S3.1 - S3.4` (`plans/02_Stage2执行计划.md` L148-169) with strict cross-fold and temporal
zero-leakage guarantees (`test_episodes.jsonl` is NEVER read anywhere in `S3`!):
  1. `S3.1` (`--stage relabel_full82`, shardable via `--shard-idx` / `--num-shards`):
     - Reuses existing Stage-1 `gate_pilot/relabel` episodes via `--seed-relabel-dirs`, backfills
       exact `raw_instruction` (`instruction_orig`) from `train_hist_episodes.jsonl`, and runs
       `QuantTrio/Qwen3-VL-32B-Instruct-AWQ` + `SlotLeakageVerifier` ONLY on missing `train_hist`
       and `val` episodes across all `82` users.
     - Builds strict `train_hist`-only C4 `FactSlotStore`s (`forbidden_episode_ids = val | test`),
       audits `>= 99%` per-user coverage, and records residual slot-leakage rate.
  2. `S3.2` (`--stage train_c1_folds`, `--fold {0,1,2,all}`):
     - Trains 3 fold-specific `C1` Shared LoRAs (`r=64`, `300` opt steps, Stage-1 Gate hyperparams)
       strictly on `c1_train_users[fold]`'s `train_hist` episodes (`0` overlap with `eval_users[fold]`),
       exports `<checkpoints_dir>/c1/fold<f>/c1_merged_backbone`, and evaluates `C1` on `eval_users[f]`'s
       `val` segment in a separate isolated subprocess.
  3. `S3.3` (`--stage train_c3_and_val_fallback`, `--fold {0,1,2,all}`, `--shard-idx` / `--num-shards`):
     - Reads `s2_selected_prereg_config.json`, trains per-user `main_locked`, `unbounded_wall` (`W=all`
       for `S5.1`), and `oppu_raw` (`L_act(x^orig)` only without C2/C4/C5 for `S4.1` OPPU-style) in a
       single warm-ViT `train_multi_configs_for_user_gpu` pass per user (`NaN`-guarded with auto-retry),
       creates zero-copy `s=0.5` scaled LoRA views, distills `32`-token `TAP-PER` prefixes (`S4.1`),
       and selects per-user `val` fallback scales `s_u in {0.0, 0.5, 1.0}` strictly on `val`!
  4. `S3.4` (`--stage train_c5_folds`, `--fold {0,1,2,all}`):
     - Trains 3 fold-specific C5 `AskEvidenceRouter` checkpoints strictly on `c1_train_users[fold]`
       `6:2:2` evidence-deletion counterfactuals (`AsymmetricRouterLoss`), evaluates `val` precision /
       recall / over-asking rate / ECE, and writes `checkpoints/c5/fold{0,1,2}/` + `reports/c5_train.md`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minime.agent.base import MockDeterministicBackend, VLLMMultiLoRABackend
from minime.agent.minime_agent import (
    CANDIDATE_FALLBACK_SCALES,
    MiniMeAgent,
    create_scaled_lora_adapter_view,
    format_lora_scale_tag,
    select_per_user_fallback_scale,
)
from minime.agent.schema import GUIAction, RouterDecision, parse_action
from minime.ask.counterfactual import CounterfactualAskDatasetBuilder, RouterSample
from minime.ask.router import AskEvidenceRouter, compute_ask_calibration_metrics
from minime.baselines import MergedLoRAAgent, distill_tap_per_user_prefix
from minime.data.schema import UnifiedEpisode, UnifiedStep
from minime.data.splits import DataLeakageError, assert_zero_crossfit_leakage
from minime.eval import evaluate_agent_on_episodes
from minime.relabel.fact_slots import FactSlotStore, build_fact_store_from_relabeled_episodes
from minime.relabel.hindsight import (
    HindsightRelabelRunner,
    RelabeledEpisode,
    SlotLeakageVerifier,
    VLLMTeacherClient,
)
from minime.train.c1_shared_lora import (
    SharedLoRAConfig,
    SharedTaskLoRATrainer,
    merge_lora_adapter_into_backbone,
    verify_zero_user_leakage,
)
from minime.train.c3_user_lora import (
    AnchorStepSample,
    UserLoRAConfig,
    estimate_user_lora_storage_mb,
    load_anchor_samples,
    load_c3_shared_backbone_and_processor,
    select_and_weight_user_episodes,
    train_multi_configs_for_user_gpu,
)
from scripts.pipeline.common import (
    build_deterministic_mock_teacher,
    load_episodes_jsonl,
    load_relabeled_episodes,
    run_isolated_stage_with_oom_healing,
    save_relabeled_episodes,
    shard_items,
    unified_to_raw_episode,
)
from scripts.pipeline.run_gate_pilot import _try_resume_completed_step_log


def _user_sort_key(uid: str) -> tuple[int, int | str]:
    s = str(uid).strip()
    return (0, int(s)) if s.isdigit() else (1, s)


def _resolve_folds(fold_arg: str, num_folds: int = 3) -> list[int]:
    if fold_arg.strip().lower() == "all":
        return list(range(num_folds))
    vals = [int(x.strip()) for x in fold_arg.split(",") if x.strip()]
    for v in vals:
        if not (0 <= v < num_folds):
            raise ValueError(f"Fold index {v} out of range [0, {num_folds - 1}]")
    return vals


def _load_crossfit_spec(args: argparse.Namespace) -> dict[str, Any]:
    cf_dir = Path(args.crossfit_dir)
    cf_json = Path(args.crossfit_json) if args.crossfit_json else (cf_dir / "crossfit_v1.json")
    if not cf_json.is_file():
        raise FileNotFoundError(f"crossfit_v1.json not found at {cf_json}")
    spec = json.loads(cf_json.read_text(encoding="utf-8"))
    assert_zero_crossfit_leakage(spec)
    return spec


def _load_user_train_hist_and_val(
    cf_dir: Path,
    spec: dict[str, Any],
    uid: str,
) -> tuple[list[UnifiedEpisode], list[UnifiedEpisode], set[str], set[str], set[str]]:
    """Load ONLY `train_hist_episodes.jsonl` and `val_episodes.jsonl` for `uid` (NEVER `test`!)."""
    u_meta = spec["users"][uid]
    th_ids = set(str(x) for x in u_meta["train_hist_episode_ids"])
    va_ids = set(str(x) for x in u_meta["val_episode_ids"])
    te_ids = set(str(x) for x in u_meta["test_episode_ids"])
    if (th_ids & va_ids) or (th_ids & te_ids) or (va_ids & te_ids):
        raise DataLeakageError(f"Episode overlap in crossfit_v1.json for user {uid}")

    u_dir = cf_dir / "per_user" / uid
    th_eps = load_episodes_jsonl(u_dir / "train_hist_episodes.jsonl")
    va_eps = load_episodes_jsonl(u_dir / "val_episodes.jsonl")
    if {e.episode_id for e in th_eps} != th_ids or {e.episode_id for e in va_eps} != va_ids:
        raise DataLeakageError(f"Materialized train_hist/val mismatch vs crossfit_v1.json for user {uid}")
    return th_eps, va_eps, th_ids, va_ids, te_ids


def _enrich_val_with_vague_instructions(
    val_eps: Sequence[UnifiedEpisode],
    rel_by_id: dict[str, RelabeledEpisode],
) -> list[UnifiedEpisode]:
    enriched: list[UnifiedEpisode] = []
    for v_ep in val_eps:
        rel = rel_by_id.get(v_ep.episode_id)
        vague_q = rel.vague_instruction.strip() if (rel and rel.vague_instruction.strip()) else None
        if not vague_q:
            enriched.append(v_ep)
            continue
        new_steps = [
            UnifiedStep(
                user_id=st.user_id,
                episode_id=st.episode_id,
                step_idx=st.step_idx,
                ts=st.ts,
                app=st.app,
                screenshot=st.screenshot,
                a11y_tree=st.a11y_tree,
                action=st.action,
                instruction_orig=st.instruction_orig,
                instruction_ambiguous=vague_q,
                instruction_explicit=None,
                scenario=st.scenario,
                intent_class=st.intent_class,
                screen_width=st.screen_width,
                screen_height=st.screen_height,
                metadata=dict(st.metadata),
            )
            for st in v_ep.steps
        ]
        enriched.append(
            UnifiedEpisode(
                user_id=v_ep.user_id,
                episode_id=v_ep.episode_id,
                ts=v_ep.ts,
                app=v_ep.app,
                instruction_orig=v_ep.instruction_orig,
                steps=new_steps,
                instruction_ambiguous=vague_q,
                scenario=v_ep.scenario,
                intent_class=v_ep.intent_class,
                user_profile=v_ep.user_profile,
                metadata=dict(v_ep.metadata),
            )
        )
    return enriched


def _build_eval_backend(
    args: argparse.Namespace,
    model_path: str,
    lora_registry: dict[str, str] | None = None,
    max_lora_rank: int = 16,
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
        enable_lora=bool(reg),
        max_lora_rank=max_lora_rank,
        max_loras=8,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        guided_backend="xgrammar",
        guided_mode="json",
        lora_path_registry=reg,
    )


def _symlink_or_copy_dir(src_dir: Path, dst_dir: Path) -> None:
    if dst_dir.is_symlink():
        dst_dir.unlink()
    elif dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst_dir.symlink_to(src_dir.resolve())
    except OSError:
        shutil.copytree(src_dir, dst_dir)


# ============================================================================
# S3.1: Full 82-User Relabeling Completion & Residual Slot-Leakage Audit
# ============================================================================


def _worker_relabel_full82(args: argparse.Namespace) -> None:
    cf_dir = Path(args.crossfit_dir)
    spec = _load_crossfit_spec(args)
    all_users = sorted([str(u) for u in spec["all_users"]], key=_user_sort_key)
    my_users = shard_items(all_users, args.shard_idx, args.num_shards)

    relabel_out = Path(args.relabel_dir)
    users_out = relabel_out / "users"
    slots_out = relabel_out / "fact_slots"
    users_out.mkdir(parents=True, exist_ok=True)
    slots_out.mkdir(parents=True, exist_ok=True)

    seed_dirs = [Path(p.strip()) for p in args.seed_relabel_dirs.split(",") if p.strip()]
    runner_holder: dict[str, HindsightRelabelRunner] = {}

    def _get_runner() -> HindsightRelabelRunner:
        if "r" not in runner_holder:
            if args.execution_backend == "mock":
                runner_holder["r"] = HindsightRelabelRunner(teacher_fn=build_deterministic_mock_teacher)
            else:
                teacher = VLLMTeacherClient(
                    model_name_or_path=args.teacher_model,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                    max_tokens=512,
                )
                runner_holder["r"] = HindsightRelabelRunner(
                    teacher_fn=teacher, batch_teacher_fn=teacher.generate_batch
                )
        return runner_holder["r"]

    for uid in my_users:
        th_eps, va_eps, th_ids, va_ids, te_ids = _load_user_train_hist_and_val(cf_dir, spec, uid)
        orig_by_id = {e.episode_id: e.instruction_orig for e in (th_eps + va_eps)}
        target_ids = th_ids | va_ids

        # 1. Gather existing relabeled episodes from output dir + seed relabel dirs
        existing_by_id: dict[str, RelabeledEpisode] = {}
        for sdir in [relabel_out, *seed_dirs]:
            for cand in (sdir / "users" / f"{uid}.json", sdir / f"{uid}.json"):
                if cand.is_file():
                    for rep in load_relabeled_episodes(cand):
                        if rep.episode_id in target_ids and rep.episode_id not in existing_by_id:
                            existing_by_id[rep.episode_id] = rep

        missing_th = [e for e in th_eps if e.episode_id not in existing_by_id]
        missing_va = [e for e in va_eps if e.episode_id not in existing_by_id]

        if missing_th:
            new_th, _ = _get_runner().relabel_episodes(
                [unified_to_raw_episode(e) for e in missing_th],
                induce_principles=True,
                extract_facts=True,
            )
            for rep in new_th:
                existing_by_id[rep.episode_id] = rep

        if missing_va:
            # `val` episodes ONLY need de-leaked `vague_instruction` (never C4 facts or C3 principles!)
            new_va, _ = _get_runner().relabel_episodes(
                [unified_to_raw_episode(e) for e in missing_va],
                induce_principles=False,
                extract_facts=False,
            )
            for rep in new_va:
                existing_by_id[rep.episode_id] = rep

        # Backfill exact `raw_instruction` (`instruction_orig`) and propagate `train_hist` principles cleanly
        th_principles: list[str] = []
        for e in th_eps:
            rep = existing_by_id.get(e.episode_id)
            if rep and rep.principle_statements:
                for p in rep.principle_statements:
                    if p not in th_principles:
                        th_principles.append(p)

        final_eps: list[RelabeledEpisode] = []
        for idx_ord, e in enumerate(th_eps + va_eps):
            rep = existing_by_id.get(e.episode_id)
            if rep is None:
                continue
            rep.raw_instruction = orig_by_id.get(e.episode_id, rep.raw_instruction)
            if rep.timestamp <= 0.0:
                digits = "".join(ch for ch in e.ts if ch.isdigit())
                rep.timestamp = float(digits[:14]) if digits else float(idx_ord + 1)
            if e.episode_id in th_ids and not rep.principle_statements and th_principles:
                rep.principle_statements = list(th_principles[:5])
            if e.episode_id in va_ids:
                # Guarantee zero `val` fact/principle payloads on disk
                rep.extracted_facts = []
                rep.principle_statements = []
            # Re-verify lexical slot leakage flag deterministically
            rep.leakage_passed = (
                len(
                    SlotLeakageVerifier.detect_lexical_leakage(
                        rep.vague_instruction, rep.preference_slots_omitted
                    )
                )
                == 0
            )
            final_eps.append(rep)

        save_relabeled_episodes(final_eps, users_out / f"{uid}.json")

        rel_th_only = [r for r in final_eps if r.episode_id in th_ids]
        f_store = build_fact_store_from_relabeled_episodes(
            user_id=uid,
            train_hist_episodes=rel_th_only,
            forbidden_episode_ids=va_ids | te_ids,
        )
        f_store.save_json(slots_out / f"{uid}_slots.json")

    # If all 82 users now exist on disk, emit the unified S3.1 coverage & residual leakage audit!
    if all((users_out / f"{u}.json").is_file() for u in all_users):
        _write_s3_1_relabel_audit(cf_dir, spec, relabel_out, Path(args.reports_dir))


def _write_s3_1_relabel_audit(
    cf_dir: Path,
    spec: dict[str, Any],
    relabel_out: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    all_users = sorted([str(u) for u in spec["all_users"]], key=_user_sort_key)
    per_user_stats: dict[str, Any] = {}
    total_expected = 0
    total_covered = 0
    total_leaked = 0

    for uid in all_users:
        th_eps, va_eps, th_ids, va_ids, _ = _load_user_train_hist_and_val(cf_dir, spec, uid)
        expected_ids = th_ids | va_ids
        reps = load_relabeled_episodes(relabel_out / "users" / f"{uid}.json")
        rep_by_id = {r.episode_id: r for r in reps if r.episode_id in expected_ids}

        covered = len(rep_by_id)
        exp_n = len(expected_ids)
        cov_ratio = covered / float(max(1, exp_n))
        if cov_ratio < 0.99:
            raise RuntimeError(
                f"S3.1 coverage check failed for user {uid}: {cov_ratio:.2%} ({covered}/{exp_n}) < 99.0%"
            )

        leaked_n = sum(
            1
            for r in rep_by_id.values()
            if SlotLeakageVerifier.detect_lexical_leakage(r.vague_instruction, r.preference_slots_omitted)
        )
        total_expected += exp_n
        total_covered += covered
        total_leaked += leaked_n
        per_user_stats[uid] = {
            "expected_episodes": exp_n,
            "covered_episodes": covered,
            "coverage_ratio": round(cov_ratio, 4),
            "residual_leaked_episodes": leaked_n,
            "residual_leakage_rate": round(leaked_n / float(max(1, covered)), 4),
        }

    audit = {
        "num_users": len(all_users),
        "total_expected_episodes": total_expected,
        "total_covered_episodes": total_covered,
        "overall_coverage_ratio": round(total_covered / float(max(1, total_expected)), 5),
        "min_user_coverage_ratio": round(min(v["coverage_ratio"] for v in per_user_stats.values()), 5),
        "total_residual_leaked_episodes": total_leaked,
        "overall_residual_leakage_rate": round(total_leaked / float(max(1, total_covered)), 5),
        "per_user": per_user_stats,
    }
    (relabel_out / "s3_1_relabel_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    md_lines = [
        "# Stage-2 `S3.1` 82-User Relabeling Coverage & Leakage Audit",
        "",
        f"- **Users Audited**: `{audit['num_users']}` (`crossfit_v1` `train_hist + val`, `0` `test` episodes touched)",
        f"- **Overall Coverage**: `{audit['total_covered_episodes']} / {audit['total_expected_episodes']}` (`{audit['overall_coverage_ratio'] * 100:.2f}%`, min user = `{audit['min_user_coverage_ratio'] * 100:.2f}%` >= `99.0%`)",
        f"- **Residual Lexical Slot-Leakage Rate After Self-Verification**: `{audit['total_residual_leaked_episodes']} / {audit['total_covered_episodes']}` (`{audit['overall_residual_leakage_rate'] * 100:.3f}%`)",
        "",
    ]
    (reports_dir / "s3_1_relabel_audit.md").write_text("\n".join(md_lines), encoding="utf-8")
    return audit


# ============================================================================
# S3.2: Fold-Specific C1 Shared Task LoRA Training, Merging, & Val Check
# ============================================================================


def _get_fold_spec(spec: dict[str, Any], fold_idx: int) -> dict[str, Any]:
    for f in spec["folds"]:
        if int(f["fold_idx"]) == fold_idx:
            return f
    raise ValueError(f"Fold {fold_idx} not found in crossfit_v1.json")


def _worker_train_c1_fold(args: argparse.Namespace, fold_idx: int) -> None:
    cf_dir = Path(args.crossfit_dir)
    spec = _load_crossfit_spec(args)
    fspec = _get_fold_spec(spec, fold_idx)
    c1_users = [str(u) for u in fspec["c1_train_users"]]
    eval_users = [str(u) for u in fspec["eval_users"]]
    verify_zero_user_leakage(c1_users, eval_users)

    relabel_out = Path(args.relabel_dir)
    fold_c1_dir = Path(args.checkpoints_dir) / "c1" / f"fold{fold_idx}"
    fold_c1_dir.mkdir(parents=True, exist_ok=True)

    c1_train_eps: list[RelabeledEpisode] = []
    for uid in c1_users:
        _, _, th_ids, _, _ = _load_user_train_hist_and_val(cf_dir, spec, uid)
        u_reps = [
            r
            for r in load_relabeled_episodes(relabel_out / "users" / f"{uid}.json")
            if r.episode_id in th_ids
        ]
        u_reps.sort(key=lambda r: (float(r.timestamp), str(r.episode_id)))
        if args.c1_max_episodes_per_user > 0 and len(u_reps) > args.c1_max_episodes_per_user:
            u_reps = u_reps[-args.c1_max_episodes_per_user :]
        c1_train_eps.extend(u_reps)

    verify_zero_user_leakage([e.user_id for e in c1_train_eps], eval_users)

    cfg = SharedLoRAConfig(
        backbone_model=args.backbone,
        lora_rank=64,
        lora_alpha=128,
        learning_rate=1e-4,
        warmup_ratio=0.10,
        epochs=args.c1_epochs,
        max_train_steps=args.c1_max_opt_steps if args.c1_max_opt_steps > 0 else None,
        per_device_batch_size=args.c1_batch_size,
        gradient_accumulation_steps=args.c1_grad_accum,
        max_seq_length=2048,
        freeze_vision_tower=True,
        gradient_checkpointing=args.gradient_checkpointing,
        seed=args.seed + fold_idx,
    )
    trainer = SharedTaskLoRATrainer(cfg)
    trainer.export_swift_dataset_and_cmd(c1_train_eps, fold_c1_dir, eval_user_ids=eval_users)

    ad_dir = fold_c1_dir / "c1_lora_adapter"
    sum_path = fold_c1_dir / "train_summary.json"
    if args.execution_backend != "mock" and (ad_dir / "adapter_config.json").is_file() and sum_path.is_file():
        return

    if args.execution_backend == "mock":
        ad_dir.mkdir(parents=True, exist_ok=True)
        (ad_dir / "adapter_config.json").write_text(json.dumps({"r": 64, "lora_alpha": 128}), encoding="utf-8")
        summary = {
            "fold_idx": fold_idx,
            "adapter_dir": str(ad_dir),
            "num_c1_train_users": len(c1_users),
            "num_episodes": len(c1_train_eps),
            "optimizer_steps": args.c1_max_opt_steps,
            "final_loss": 0.72,
        }
    else:
        summary = trainer.train_peft_gpu(c1_train_eps, fold_c1_dir, eval_user_ids=eval_users)
        summary["fold_idx"] = fold_idx
        summary["num_c1_train_users"] = len(c1_users)
        if math.isnan(float(summary.get("final_loss", 0.0))):
            raise RuntimeError(f"NaN loss encountered during C1 training on fold {fold_idx}!")

    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def _worker_merge_c1_fold(args: argparse.Namespace, fold_idx: int) -> None:
    fold_c1_dir = Path(args.checkpoints_dir) / "c1" / f"fold{fold_idx}"
    ad_dir = fold_c1_dir / "c1_lora_adapter"
    merged_dir = fold_c1_dir / "c1_merged_backbone"

    if args.execution_backend == "mock":
        merged_dir.mkdir(parents=True, exist_ok=True)
        (merged_dir / "merged_manifest.json").write_text(
            json.dumps({"fold_idx": fold_idx, "base": args.backbone}), encoding="utf-8"
        )
        return

    if (merged_dir / "config.json").is_file():
        return
    merge_lora_adapter_into_backbone(
        backbone_model=args.backbone,
        adapter_dir=ad_dir,
        output_merged_dir=merged_dir,
        bf16=True,
    )


def _worker_eval_c1_val_fold(args: argparse.Namespace, fold_idx: int) -> None:
    cf_dir = Path(args.crossfit_dir)
    spec = _load_crossfit_spec(args)
    fspec = _get_fold_spec(spec, fold_idx)
    eval_users = sorted([str(u) for u in fspec["eval_users"]], key=_user_sort_key)
    verify_zero_user_leakage([str(u) for u in fspec["c1_train_users"]], eval_users)

    relabel_out = Path(args.relabel_dir)
    fold_c1_dir = Path(args.checkpoints_dir) / "c1" / f"fold{fold_idx}"
    merged_dir = fold_c1_dir / "c1_merged_backbone"
    step_log = fold_c1_dir / "c1_val_steps.jsonl"

    val_eps_all: list[UnifiedEpisode] = []
    hist_lens: dict[str, int] = {}
    for uid in eval_users:
        th_eps, va_eps, _, _, _ = _load_user_train_hist_and_val(cf_dir, spec, uid)
        reps = load_relabeled_episodes(relabel_out / "users" / f"{uid}.json")
        rel_by_id = {r.episode_id: r for r in reps}
        val_eps_all.extend(_enrich_val_with_vague_instructions(va_eps, rel_by_id))
        hist_lens[uid] = len(th_eps)

    resumed = _try_resume_completed_step_log(
        step_log=step_log,
        agent_name=f"C1 Merged LoRA (fold{fold_idx})",
        backbone_name=args.backbone,
        per_user_storage_mb=0.0,
        eval_episodes=val_eps_all,
        user_history_lengths=hist_lens,
        reference_pool_for_fingertip=None,
    )
    if resumed is None:
        be = _build_eval_backend(args, model_path=str(merged_dir), lora_registry=None)
        ag = MergedLoRAAgent(backbone_name=args.backbone, backend=be, shared_adapter_id=None)
        ag.agent_name = f"C1 Merged LoRA (fold{fold_idx})"
        resumed = evaluate_agent_on_episodes(
            agent=ag,
            eval_episodes=val_eps_all,
            use_ambiguous_instruction=True,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=None,
            output_jsonl_path=step_log,
            eval_batch_size=args.eval_batch_size,
        )

    (fold_c1_dir / "val_eval_metrics.json").write_text(
        json.dumps(resumed["android_intent"], ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ============================================================================
# S3.3: 82-User C3 (`main_locked`, `unbounded_wall`, `oppu_raw`) + TAP-PER + Val Fallback
# ============================================================================


def _load_locked_c3_params(args: argparse.Namespace) -> dict[str, Any]:
    if args.prereg_config_json and Path(args.prereg_config_json).is_file():
        raw = json.loads(Path(args.prereg_config_json).read_text(encoding="utf-8"))
        return dict(raw["selected_c3_config"])
    return {
        "slug": "w100_d0_l2_10_l3_20_s60",
        "history_window": 100,
        "recency_decay": False,
        "recency_decay_rate": 0.015,
        "lambda_1": 0.30,
        "lambda_2": 0.10,
        "lambda_3": 0.20,
        "opt_steps": 60,
        "lora_rank": 8,
        "lora_alpha": 16,
    }


def _create_mock_peft_adapter(adapter_dir: Path, lora_rank: int = 8, lora_alpha: int = 16) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "r": lora_rank,
                "lora_alpha": lora_alpha,
                "lora_dropout": 0.05,
                "bias": "none",
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"mock_c3_weights_" * 16)


def _worker_train_c3_fold(args: argparse.Namespace, fold_idx: int) -> None:
    cf_dir = Path(args.crossfit_dir)
    spec = _load_crossfit_spec(args)
    fspec = _get_fold_spec(spec, fold_idx)
    eval_users = sorted([str(u) for u in fspec["eval_users"]], key=_user_sort_key)
    verify_zero_user_leakage([str(u) for u in fspec["c1_train_users"]], eval_users)
    my_users = shard_items(eval_users, args.shard_idx, args.num_shards)
    if not my_users:
        return

    locked = _load_locked_c3_params(args)
    hw_raw = locked.get("history_window")
    locked_hw = int(hw_raw) if hw_raw is not None else None
    locked_decay = bool(locked.get("recency_decay", False))
    locked_rate = float(locked.get("recency_decay_rate", 0.015))
    locked_l1 = float(locked.get("lambda_1", 0.30))
    locked_l2 = float(locked.get("lambda_2", 0.10))
    locked_l3 = float(locked.get("lambda_3", 0.20))
    locked_steps = int(locked.get("opt_steps", 60))
    locked_rank = int(locked.get("lora_rank", 8))
    locked_alpha = int(locked.get("lora_alpha", locked_rank * 2))

    ckpts_root = Path(args.checkpoints_dir)
    merged_backbone = str(ckpts_root / "c1" / f"fold{fold_idx}" / "c1_merged_backbone")
    fold_c3_dir = ckpts_root / "c3" / f"fold{fold_idx}"
    fold_tap_dir = ckpts_root / "tap_per" / f"fold{fold_idx}"
    fold_c3_dir.mkdir(parents=True, exist_ok=True)
    fold_tap_dir.mkdir(parents=True, exist_ok=True)

    anchors: list[AnchorStepSample] = []
    if args.anchor_jsonl and Path(args.anchor_jsonl).is_file():
        anchors = load_anchor_samples(args.anchor_jsonl)

    configs_by_slug: dict[str, UserLoRAConfig] = {
        "main_locked": UserLoRAConfig(
            c1_merged_backbone=merged_backbone,
            lora_rank=locked_rank,
            lora_alpha=locked_alpha,
            learning_rate=args.c3_learning_rate,
            warmup_ratio=0.10,
            epochs=3,
            max_train_steps=locked_steps,
            per_device_batch_size=args.c3_batch_size,
            gradient_accumulation_steps=args.c3_grad_accum,
            history_window=locked_hw,
            recency_decay=locked_decay,
            recency_decay_rate=locked_rate,
            instruction_source="vague",
            lambda_1=locked_l1,
            lambda_2=locked_l2,
            lambda_3=locked_l3,
            freeze_vision_tower=True,
            gradient_checkpointing=args.gradient_checkpointing,
            seed=args.seed,
        ),
        # OPPU-style published comparator (`S4.1` Row 2): raw `x^orig` SFT ONLY (same `W` & `steps`, no C2/C4/C5/replay/principles)
        "oppu_raw": UserLoRAConfig(
            c1_merged_backbone=merged_backbone,
            lora_rank=locked_rank,
            lora_alpha=locked_alpha,
            learning_rate=args.c3_learning_rate,
            warmup_ratio=0.10,
            epochs=3,
            max_train_steps=locked_steps,
            per_device_batch_size=args.c3_batch_size,
            gradient_accumulation_steps=args.c3_grad_accum,
            history_window=locked_hw,
            recency_decay=False,
            instruction_source="raw_orig",
            max_slot_tokens=0,
            lambda_1=0.0,
            lambda_2=0.0,
            lambda_3=0.0,
            freeze_vision_tower=True,
            gradient_checkpointing=args.gradient_checkpointing,
            seed=args.seed,
        ),
    }
    if locked_hw is not None:
        configs_by_slug["unbounded_wall"] = UserLoRAConfig(
            c1_merged_backbone=merged_backbone,
            lora_rank=locked_rank,
            lora_alpha=locked_alpha,
            learning_rate=args.c3_learning_rate,
            warmup_ratio=0.10,
            epochs=3,
            max_train_steps=locked_steps,
            per_device_batch_size=args.c3_batch_size,
            gradient_accumulation_steps=args.c3_grad_accum,
            history_window=None,
            recency_decay=locked_decay,
            recency_decay_rate=locked_rate,
            instruction_source="vague",
            lambda_1=locked_l1,
            lambda_2=locked_l2,
            lambda_3=locked_l3,
            freeze_vision_tower=True,
            gradient_checkpointing=args.gradient_checkpointing,
            seed=args.seed,
        )

    relabel_out = Path(args.relabel_dir)
    s05_tag = format_lora_scale_tag(0.5)

    preloaded_base_model: Any = None
    preloaded_processor: Any = None
    if args.execution_backend != "mock":
        preloaded_base_model, preloaded_processor = load_c3_shared_backbone_and_processor(
            backbone_model=merged_backbone,
            bf16=True,
            freeze_vision_tower=True,
            gradient_checkpointing=args.gradient_checkpointing,
        )

    for uid in my_users:
        th_eps, _, th_ids, va_ids, te_ids = _load_user_train_hist_and_val(cf_dir, spec, uid)
        orig_map = {e.episode_id: e.instruction_orig for e in th_eps}
        u_reps = [
            r
            for r in load_relabeled_episodes(relabel_out / "users" / f"{uid}.json")
            if r.episode_id in th_ids
        ]
        for r in u_reps:
            if not r.raw_instruction:
                r.raw_instruction = orig_map.get(r.episode_id, r.explicit_instruction)

        # 1. Distill strict `train_hist`-only 32-token TAP-PER prefix (`S4.1` Row 4)
        tap_info = distill_tap_per_user_prefix(
            user_id=uid,
            train_hist_episodes=u_reps,
            num_prefix_tokens=32,
            forbidden_episode_ids=va_ids | te_ids,
        )
        (fold_tap_dir / f"prefix_{uid}.json").write_text(
            json.dumps(tap_info, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # 2. Train C3 adapters (`main_locked`, `oppu_raw`, and `unbounded_wall`) with NaN auto-retry
        if args.execution_backend == "mock":
            for slug, cfg in configs_by_slug.items():
                retained, _ = select_and_weight_user_episodes(
                    u_reps, uid, cfg.history_window, cfg.recency_decay, cfg.recency_decay_rate
                )
                u_dir = fold_c3_dir / slug / f"user_lora_{uid}"
                _create_mock_peft_adapter(u_dir, lora_rank=locked_rank, lora_alpha=locked_alpha)
                (fold_c3_dir / slug / f"summary_{uid}.json").write_text(
                    json.dumps(
                        {
                            "user_id": uid,
                            "config_slug": slug,
                            "adapter_dir": str(u_dir),
                            "lora_rank": locked_rank,
                            "lora_alpha": locked_alpha,
                            "num_retained_episodes": len(retained),
                            "optimizer_steps": locked_steps,
                            "best_val_loss": 0.65,
                            "storage_mb_measured": estimate_user_lora_storage_mb(lora_rank=locked_rank),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
        else:
            for retry_idx in range(2):
                res_map = train_multi_configs_for_user_gpu(
                    user_id=uid,
                    train_episodes=u_reps,
                    configs_by_slug=configs_by_slug,
                    output_root=fold_c3_dir,
                    anchor_samples=anchors,
                    fact_store=None,
                    preloaded_base_model=preloaded_base_model,
                    preloaded_processor=preloaded_processor,
                    resume=(retry_idx == 0),
                )
                nan_slugs = [
                    sl
                    for sl, rdict in res_map.items()
                    if math.isnan(float(rdict.get("best_val_loss", 0.0)))
                ]
                if not nan_slugs:
                    break
                for sl in nan_slugs:
                    bad_sum = fold_c3_dir / sl / f"summary_{uid}.json"
                    if bad_sum.is_file():
                        bad_sum.unlink()
                if retry_idx == 1:
                    raise RuntimeError(f"NaN loss persisted after retry for user {uid}: {nan_slugs}")

        # If `locked_hw is None`, alias `unbounded_wall` directly to `main_locked` (0 duplicate training!)
        if locked_hw is None:
            _symlink_or_copy_dir(
                fold_c3_dir / "main_locked" / f"user_lora_{uid}",
                fold_c3_dir / "unbounded_wall" / f"user_lora_{uid}",
            )
            shutil.copy2(
                fold_c3_dir / "main_locked" / f"summary_{uid}.json",
                fold_c3_dir / "unbounded_wall" / f"summary_{uid}.json",
            )

        # 3. Create zero-copy `s=0.5` scaled LoRA views (`lora_alpha: 16 -> 8`) for `main_locked` & `unbounded_wall`
        for base_slug in ("main_locked", "unbounded_wall"):
            create_scaled_lora_adapter_view(
                src_adapter_dir=fold_c3_dir / base_slug / f"user_lora_{uid}",
                dst_adapter_dir=fold_c3_dir / f"{base_slug}_{s05_tag}" / f"user_lora_{uid}",
                scale=0.5,
            )


def _worker_select_val_fallback_fold(args: argparse.Namespace, fold_idx: int) -> None:
    """Select per-user `s_u in {0.0, 0.5, 1.0}` strictly on `eval_users[fold]`'s `val` segment!"""
    cf_dir = Path(args.crossfit_dir)
    spec = _load_crossfit_spec(args)
    fspec = _get_fold_spec(spec, fold_idx)
    eval_users = sorted([str(u) for u in fspec["eval_users"]], key=_user_sort_key)
    relabel_out = Path(args.relabel_dir)
    ckpts_root = Path(args.checkpoints_dir)
    merged_backbone = str(ckpts_root / "c1" / f"fold{fold_idx}" / "c1_merged_backbone")
    fold_c3_dir = ckpts_root / "c3" / f"fold{fold_idx}"
    val_logs_dir = fold_c3_dir / "val_logs"
    val_logs_dir.mkdir(parents=True, exist_ok=True)

    val_eps_all: list[UnifiedEpisode] = []
    hist_lens: dict[str, int] = {}
    for uid in eval_users:
        th_eps, va_eps, _, _, _ = _load_user_train_hist_and_val(cf_dir, spec, uid)
        reps = load_relabeled_episodes(relabel_out / "users" / f"{uid}.json")
        val_eps_all.extend(_enrich_val_with_vague_instructions(va_eps, {r.episode_id: r for r in reps}))
        hist_lens[uid] = len(th_eps)

    s05_tag = format_lora_scale_tag(0.5)
    lora_registry: dict[str, str] = {}
    for slug in ("main_locked", "unbounded_wall"):
        for uid in eval_users:
            src_u = fold_c3_dir / slug / f"user_lora_{uid}"
            dst_s05 = fold_c3_dir / f"{slug}_{s05_tag}" / f"user_lora_{uid}"
            if not (dst_s05 / "adapter_config.json").is_file():
                create_scaled_lora_adapter_view(src_u, dst_s05, scale=0.5)
            lora_registry[f"{slug}::{uid}"] = str(src_u)
            lora_registry[f"{slug}_{s05_tag}::{uid}"] = str(dst_s05)

    be_holder: dict[str, Any] = {}

    def _get_be() -> Any:
        if "be" not in be_holder:
            be_holder["be"] = _build_eval_backend(args, model_path=merged_backbone, lora_registry=lora_registry)
        return be_holder["be"]

    def _eval_scale(prefix: str, scale: float, step_log: Path) -> dict[str, Any]:
        resumed = _try_resume_completed_step_log(
            step_log=step_log,
            agent_name=f"{prefix}_s={scale}",
            backbone_name=args.backbone,
            per_user_storage_mb=0.0 if scale == 0.0 else estimate_user_lora_storage_mb(8),
            eval_episodes=val_eps_all,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=None,
        )
        if resumed is not None:
            return resumed
        ag = MiniMeAgent(
            backbone_name=args.backbone,
            backend=_get_be(),
            router=None,
            fact_stores=None,
            top_k_slots=0,
            use_user_lora=True,
            lora_adapter_prefix=prefix,
            fallback_policy="none",
            default_lora_scale=scale,
            c1_fallback_adapter_id=None,
            allow_ask_short_circuit=False,
        )
        return evaluate_agent_on_episodes(
            agent=ag,
            eval_episodes=val_eps_all,
            use_ambiguous_instruction=True,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=None,
            output_jsonl_path=step_log,
            eval_batch_size=args.eval_batch_size,
        )

    s00_rep = _eval_scale("main_locked", 0.0, val_logs_dir / "s00_c1_val_steps.jsonl")
    out_scales: dict[str, Any] = {"fold_idx": fold_idx, "eval_users": eval_users, "variants": {}}

    for slug in ("main_locked", "unbounded_wall"):
        s05_rep = _eval_scale(slug, 0.5, val_logs_dir / f"{slug}_s05_val_steps.jsonl")
        s10_rep = _eval_scale(slug, 1.0, val_logs_dir / f"{slug}_s10_val_steps.jsonl")
        user_scales: dict[str, float] = {}
        per_user_csrs: dict[str, dict[str, float]] = {}
        for uid in eval_users:
            csrs = {
                0.0: float(s00_rep["android_intent"]["by_user"].get(uid, {}).get("CSR", 0.0)),
                0.5: float(s05_rep["android_intent"]["by_user"].get(uid, {}).get("CSR", 0.0)),
                1.0: float(s10_rep["android_intent"]["by_user"].get(uid, {}).get("CSR", 0.0)),
            }
            sel = select_per_user_fallback_scale(csrs, candidate_scales=CANDIDATE_FALLBACK_SCALES)
            user_scales[uid] = sel
            per_user_csrs[uid] = {
                "csr_s00": csrs[0.0],
                "csr_s05": csrs[0.5],
                "csr_s10": csrs[1.0],
                "selected_scale": sel,
            }
        out_scales["variants"][slug] = {
            "user_lora_scales": user_scales,
            "per_user_val_csr": per_user_csrs,
        }

    (fold_c3_dir / "val_fallback_scales.json").write_text(
        json.dumps(out_scales, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ============================================================================
# S3.4: 3-Fold C5 Ask Evidence Router Training (`c1_train_users` ONLY!)
# ============================================================================


def _evaluate_router_on_samples(
    router: AskEvidenceRouter,
    samples: Sequence[RouterSample],
) -> dict[str, Any]:
    ask_probs: list[float] = []
    gold_ask: list[bool] = []
    three_way_hits = 0
    over_ask_cnt = 0
    non_ask_total = 0

    for s in samples:
        pred = router.predict_router_sample(s)
        p_ask = float(pred.probs.get("ask", 0.0))
        ask_probs.append(p_ask)
        is_gold_ask = s.label == RouterDecision.ASK
        gold_ask.append(is_gold_ask)
        if pred.decision == s.label:
            three_way_hits += 1
        if not is_gold_ask:
            non_ask_total += 1
            if pred.decision == RouterDecision.ASK:
                over_ask_cnt += 1

    cal = compute_ask_calibration_metrics(ask_probs, gold_ask, threshold=router.ask_prob_threshold)
    return {
        "num_samples": len(samples),
        "ask_precision": cal["precision"],
        "ask_recall": cal["recall"],
        "ask_f1": cal["f1"],
        "binary_accuracy": cal["accuracy"],
        "three_way_accuracy": round(three_way_hits / float(max(1, len(samples))), 4),
        "over_ask_rate": round(over_ask_cnt / float(max(1, non_ask_total)), 4),
        "ece": cal["ece"],
    }


def _worker_train_c5_folds(args: argparse.Namespace) -> None:
    cf_dir = Path(args.crossfit_dir)
    spec = _load_crossfit_spec(args)
    relabel_out = Path(args.relabel_dir)
    ckpts_root = Path(args.checkpoints_dir)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    folds_to_run = _resolve_folds(args.fold, int(spec["num_folds"]))
    fold_reports: dict[str, Any] = {}

    for fold_idx in folds_to_run:
        fspec = _get_fold_spec(spec, fold_idx)
        c1_users = sorted([str(u) for u in fspec["c1_train_users"]], key=_user_sort_key)
        eval_users = sorted([str(u) for u in fspec["eval_users"]], key=_user_sort_key)
        verify_zero_user_leakage(c1_users, eval_users)

        # Build training counterfactuals STRICTLY from `c1_train_users` `train_hist`!
        c1_train_eps: list[RelabeledEpisode] = []
        c1_fact_stores: dict[str, FactSlotStore] = {}
        for uid in c1_users:
            _, _, th_ids, va_ids, te_ids = _load_user_train_hist_and_val(cf_dir, spec, uid)
            u_reps = [
                r
                for r in load_relabeled_episodes(relabel_out / "users" / f"{uid}.json")
                if r.episode_id in th_ids
            ]
            c1_train_eps.extend(u_reps)
            slot_p = relabel_out / "fact_slots" / f"{uid}_slots.json"
            c1_fact_stores[uid] = (
                FactSlotStore.load_json(slot_p)
                if slot_p.is_file()
                else build_fact_store_from_relabeled_episodes(uid, u_reps, va_ids | te_ids)
            )

        verify_zero_user_leakage([e.user_id for e in c1_train_eps], eval_users)
        builder = CounterfactualAskDatasetBuilder(target_ratio=(6, 2, 2), seed=args.seed + fold_idx)
        if len(c1_users) >= 4:
            in_fold_rng = random.Random(args.seed + 700 + fold_idx)
            shuffled_c1 = list(c1_users)
            in_fold_rng.shuffle(shuffled_c1)
            n_cal_u = max(1, int(round(len(shuffled_c1) * 0.15)))
            cal_user_set = set(shuffled_c1[:n_cal_u])
            tr_c1_eps = [e for e in c1_train_eps if e.user_id not in cal_user_set]
            cal_c1_eps = [e for e in c1_train_eps if e.user_id in cal_user_set]
            tr_samples = builder.build_dataset(
                episodes=tr_c1_eps,
                fact_stores=c1_fact_stores,
                samples_per_user=20,
            )
            in_fold_calib_samples = builder.build_dataset(
                episodes=cal_c1_eps,
                fact_stores=c1_fact_stores,
                samples_per_user=20,
            )
        else:
            all_c1_samples = builder.build_dataset(
                episodes=c1_train_eps,
                fact_stores=c1_fact_stores,
                samples_per_user=20,
            )
            split_cut = max(1, int(len(all_c1_samples) * 0.85))
            tr_samples = all_c1_samples[:split_cut]
            in_fold_calib_samples = all_c1_samples[split_cut:] or tr_samples

        router = AskEvidenceRouter()
        fit_summary = router.fit_on_router_samples(
            train_samples=tr_samples,
            val_samples=in_fold_calib_samples,
            epochs=180,
            learning_rate=0.05,
            batch_size=32,
            over_ask_penalty=2.0,
            under_ask_penalty=0.5,
            seed=args.seed + fold_idx,
        )

        # Out-of-fold validation audit on `eval_users[fold]`'s `train_hist` counterfactuals (0 `test` reads!)
        eval_val_eps: list[RelabeledEpisode] = []
        eval_fact_stores: dict[str, FactSlotStore] = {}
        for uid in eval_users:
            _, _, th_ids, va_ids, te_ids = _load_user_train_hist_and_val(cf_dir, spec, uid)
            u_reps = [
                r
                for r in load_relabeled_episodes(relabel_out / "users" / f"{uid}.json")
                if r.episode_id in th_ids
            ]
            eval_val_eps.extend(u_reps)
            slot_p = relabel_out / "fact_slots" / f"{uid}_slots.json"
            eval_fact_stores[uid] = (
                FactSlotStore.load_json(slot_p)
                if slot_p.is_file()
                else build_fact_store_from_relabeled_episodes(uid, u_reps, va_ids | te_ids)
            )

        oof_val_samples = CounterfactualAskDatasetBuilder(
            target_ratio=(6, 2, 2), seed=args.seed + 100 + fold_idx
        ).build_dataset(episodes=eval_val_eps, fact_stores=eval_fact_stores, samples_per_user=10)
        oof_metrics = _evaluate_router_on_samples(router, oof_val_samples)

        c5_fold_dir = ckpts_root / "c5" / f"fold{fold_idx}"
        ckpt_path = router.save_checkpoint(
            c5_fold_dir,
            extra_metadata={
                "fold_idx": fold_idx,
                "c1_train_users": c1_users,
                "eval_users_held_out": eval_users,
                "fit_summary": fit_summary,
                "oof_val_metrics": oof_metrics,
            },
        )
        fold_reports[f"fold{fold_idx}"] = {
            "fold_idx": fold_idx,
            "checkpoint_path": str(ckpt_path),
            "num_c1_train_users": len(c1_users),
            "num_heldout_eval_users": len(eval_users),
            "fit_summary": fit_summary,
            "oof_val_metrics": oof_metrics,
        }

    # Merge with any previously saved fold metrics so per-fold invocations accumulate cleanly
    all_c5_json = ckpts_root / "c5" / "c5_train_metrics.json"
    all_c5_json.parent.mkdir(parents=True, exist_ok=True)
    merged_reports: dict[str, Any] = (
        json.loads(all_c5_json.read_text(encoding="utf-8")).get("folds", {})
        if all_c5_json.is_file()
        else {}
    )
    merged_reports.update(fold_reports)
    all_c5_json.write_text(
        json.dumps({"folds": merged_reports}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Stage-2 `S3.4` C5 Ask Evidence Router Training Report (`reports/c5_train.md`)",
        "",
        "- **Zero User-Leakage Guarantee**: Each fold's router is trained **exclusively** on `c1_train_users[fold]` (`0` overlap with `eval_users[fold]`) using `6:2:2` (`infer:slot:ask`) personal-evidence-deletion counterfactuals and `AsymmetricRouterLoss(over_ask_penalty=2.0)`.",
        "",
        "| Fold | C1 Train Users | Held-Out Users | Train Loss (Init -> Final) | Threshold | Held-Out Ask Precision (%) | Held-Out Ask Recall (%) | Held-Out Ask F1 (%) | Over-Ask Rate (%) | 3-Way Acc (%) | ECE |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for fk in sorted(merged_reports.keys()):
        fr = merged_reports[fk]
        fs = fr["fit_summary"]
        om = fr["oof_val_metrics"]
        lines.append(
            f"| `{fk}` | {fr['num_c1_train_users']} | {fr['num_heldout_eval_users']} | "
            f"{fs['initial_loss']:.4f} -> {fs['final_loss']:.4f} | {fs['ask_prob_threshold']:.2f} | "
            f"{om['ask_precision'] * 100:.2f} | {om['ask_recall'] * 100:.2f} | {om['ask_f1'] * 100:.2f} | "
            f"{om['over_ask_rate'] * 100:.2f} | {om['three_way_accuracy'] * 100:.2f} | {om['ece']:.4f} |"
        )
    lines.append("")
    (reports_dir / "c5_train.md").write_text("\n".join(lines), encoding="utf-8")


# ============================================================================
# CLI & Isolated Subprocess Stage Dispatcher
# ============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage-2 Wave S3 Full 82-User 3-Fold Training Runner")
    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=[
            "all",
            "relabel_full82",
            "train_c1_folds",
            "train_c3_and_val_fallback",
            "train_c3_only",
            "select_val_fallback_only",
            "train_c5_folds",
        ],
    )
    p.add_argument("--_worker-stage", dest="worker_stage", type=str, default="")
    p.add_argument("--crossfit-dir", type=str, required=True)
    p.add_argument("--crossfit-json", type=str, default="")
    p.add_argument("--relabel-dir", type=str, required=True, help="Target full82 relabel directory")
    p.add_argument("--seed-relabel-dirs", type=str, default="", help="Comma-separated existing relabel dirs to reuse")
    p.add_argument("--checkpoints-dir", type=str, required=True, help="Root checkpoints directory (c1/, c3/, c5/, tap_per/)")
    p.add_argument("--reports-dir", type=str, default=str(REPO_ROOT / "reports"))
    p.add_argument("--prereg-config-json", type=str, default="", help="Path to s2_selected_prereg_config.json")
    p.add_argument("--anchor-jsonl", type=str, default="")
    p.add_argument("--fold", type=str, default="all", help="Fold index 0, 1, 2, comma-list, or 'all'")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--backbone", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--teacher-model", type=str, default="QuantTrio/Qwen3-VL-32B-Instruct-AWQ")
    p.add_argument("--execution-backend", type=str, default="vllm", choices=["vllm", "mock"])
    p.add_argument("--mock-script-json", type=str, default="")
    p.add_argument("--c1-max-episodes-per-user", type=int, default=35)
    p.add_argument("--c1-epochs", type=int, default=1)
    p.add_argument("--c1-max-opt-steps", type=int, default=300)
    p.add_argument("--c1-batch-size", type=int, default=1)
    p.add_argument("--c1-grad-accum", type=int, default=8)
    p.add_argument("--c3-learning-rate", type=float, default=2e-4)
    p.add_argument("--c3-batch-size", type=int, default=2)
    p.add_argument("--c3-grad-accum", type=int, default=1)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--eval-batch-size", type=int, default=32)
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


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_arg_parser().parse_args(raw_argv)

    if args.worker_stage:
        ws = args.worker_stage
        if ws == "relabel_full82":
            _worker_relabel_full82(args)
        elif ws.startswith("train_c1_fold_"):
            _worker_train_c1_fold(args, int(ws.rsplit("_", 1)[1]))
        elif ws.startswith("merge_c1_fold_"):
            _worker_merge_c1_fold(args, int(ws.rsplit("_", 1)[1]))
        elif ws.startswith("eval_c1_val_fold_"):
            _worker_eval_c1_val_fold(args, int(ws.rsplit("_", 1)[1]))
        elif ws.startswith("train_c3_fold_"):
            _worker_train_c3_fold(args, int(ws.rsplit("_", 1)[1]))
        elif ws.startswith("select_val_fallback_fold_"):
            _worker_select_val_fallback_fold(args, int(ws.rsplit("_", 1)[1]))
        elif ws == "train_c5_folds":
            _worker_train_c5_folds(args)
        else:
            raise ValueError(f"Unknown worker_stage={ws!r}")
        return 0

    spec = _load_crossfit_spec(args)
    folds = _resolve_folds(args.fold, int(spec["num_folds"]))
    stage_logs = Path(args.checkpoints_dir) / "stage_logs"
    stage_logs.mkdir(parents=True, exist_ok=True)
    base_cli = _strip_stage_args(raw_argv)

    c1_oom = [
        ["--c1-batch-size", "1", "--c1-grad-accum", "8", "--gradient-checkpointing"],
        ["--c1-batch-size", "1", "--c1-grad-accum", "4", "--gradient-checkpointing"],
    ]
    c3_oom = [
        ["--c3-batch-size", "1", "--c3-grad-accum", "2"],
        ["--c3-batch-size", "1", "--c3-grad-accum", "2", "--gradient-checkpointing"],
    ]
    vllm_oom = [
        ["--gpu-memory-utilization", "0.55", "--eval-batch-size", "16"],
        ["--gpu-memory-utilization", "0.45", "--eval-batch-size", "8", "--max-model-len", "8192"],
    ]

    plan: list[tuple[str, list[list[str]]]] = []
    if args.stage in ("all", "relabel_full82"):
        plan.append(("relabel_full82", vllm_oom))
    if args.stage in ("all", "train_c1_folds"):
        for f in folds:
            plan.append((f"train_c1_fold_{f}", c1_oom))
            plan.append((f"merge_c1_fold_{f}", []))
            plan.append((f"eval_c1_val_fold_{f}", vllm_oom))
    if args.stage in ("all", "train_c3_and_val_fallback", "train_c3_only"):
        for f in folds:
            plan.append((f"train_c3_fold_{f}", c3_oom))
    if args.stage in ("all", "train_c3_and_val_fallback", "select_val_fallback_only"):
        if args.num_shards == 1 or args.stage == "select_val_fallback_only":
            for f in folds:
                plan.append((f"select_val_fallback_fold_{f}", vllm_oom))
    if args.stage in ("all", "train_c5_folds"):
        plan.append(("train_c5_folds", []))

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
