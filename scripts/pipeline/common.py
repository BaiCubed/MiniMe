"""Shared Subprocess Isolation, OOM Self-Healing, Sharding, & Split Helpers (`scripts.pipeline.common`).

Enforces two hard production invariants on shared 4x A40 GPU servers:
  1. PyTorch/PEFT training and vLLM multi-LoRA serving NEVER coexist in the same OS process;
     every GPU stage runs inside an isolated child `subprocess.run(...)`.
  2. Automatic OOM self-healing detects CUDA/vLLM memory allocation errors and retries the
     isolated child process with progressive memory-safe fallbacks (`gpu_memory_utilization`,
     `per_device_batch_size=1`, `gradient_checkpointing=True`, `max_seq_length`).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from minime.agent.schema import GUIAction, parse_action
from minime.baselines.context_agents import HistoricalEpisodeRecord
from minime.data.schema import UnifiedEpisode
from minime.data.splits import (
    BenchmarkSplitBundle,
    UserChronologicalSplit,
    assert_zero_user_leakage,
)
from minime.relabel.fact_slots import FactSlotStore
from minime.relabel.hindsight import RawUserEpisode, RelabeledEpisode
from minime.train.c1_shared_lora import verify_zero_user_leakage

OOM_SIGNATURES: tuple[str, ...] = (
    "cuda out of memory",
    "outofmemoryerror",
    "torch.cuda.outofmemoryerror",
    "no available memory for the cache blocks",
    "free memory on device",
    "desired gpu memory utilization",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "failed to allocate",
    "kv cache",
)


def is_oom_failure(output_text: str) -> bool:
    lowered = output_text.lower()
    return any(sig in lowered for sig in OOM_SIGNATURES)


def shard_items(items: list[Any], shard_idx: int, num_shards: int) -> list[Any]:
    """Deterministically partition `items` across `num_shards` workers (`0 <= shard_idx < num_shards`)."""
    if num_shards <= 0:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"shard_idx={shard_idx} out of range for num_shards={num_shards}")
    return [it for i, it in enumerate(items) if (i % num_shards) == shard_idx]


def run_isolated_stage_with_oom_healing(
    script_path: str | Path,
    worker_stage: str,
    base_cli_args: list[str],
    oom_override_profiles: list[list[str]] | None = None,
    log_path: str | Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute a single GPU stage inside an isolated child Python process with OOM self-healing."""
    profiles: list[list[str]] = [[]] + list(oom_override_profiles or [])
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    # Ensure repo root is always importable in child subprocesses
    repo_root = str(Path(__file__).resolve().parents[2])
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing_py}" if existing_py else repo_root
    if extra_env:
        env.update(extra_env)

    last_err = ""
    t0 = time.perf_counter()

    for attempt_idx, override_args in enumerate(profiles):
        cmd = [
            sys.executable,
            str(script_path),
            "--_worker-stage",
            worker_stage,
            *base_cli_args,
            *override_args,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        combined_log = (
            f"=== Stage `{worker_stage}` Attempt {attempt_idx + 1}/{len(profiles)} ===\n"
            f"CMD: {' '.join(cmd)}\n"
            f"EXIT_CODE: {proc.returncode}\n"
            f"--- STDOUT ---\n{proc.stdout}\n"
            f"--- STDERR ---\n{proc.stderr}\n"
        )
        if log_path is not None:
            lp = Path(log_path)
            lp.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if attempt_idx > 0 else "w"
            with lp.open(mode, encoding="utf-8") as f:
                f.write(combined_log)

        if proc.returncode == 0:
            return {
                "stage": worker_stage,
                "attempts": attempt_idx + 1,
                "oom_recovered": attempt_idx > 0,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "applied_overrides": override_args,
            }

        last_err = combined_log
        if attempt_idx + 1 < len(profiles) and is_oom_failure(proc.stdout + "\n" + proc.stderr):
            continue
        break

    raise RuntimeError(f"Subprocess stage `{worker_stage}` failed:\n{last_err[-4000:]}")


def load_episodes_jsonl(path: Path) -> list[UnifiedEpisode]:
    if not path.is_file():
        return []
    out: list[UnifiedEpisode] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(UnifiedEpisode.from_dict(json.loads(s)))
    return out


def load_materialized_split_dir(
    split_dir: str | Path,
    user_subset: str = "auto",
) -> tuple[BenchmarkSplitBundle, list[str], dict[str, Any]]:
    """Load `smoke_2plus2/` or `gate_v1/` from disk and enforce zero user-ID & temporal leakage."""
    sdir = Path(split_dir)
    manifest_path = sdir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    c1_users = [str(u) for u in manifest["c1_train_users"]]
    heldout_users = [str(u) for u in manifest["heldout_personal_users"]]
    verify_zero_user_leakage(c1_users, heldout_users)

    per_user_splits: dict[str, UserChronologicalSplit] = {}
    for uid in c1_users + heldout_users:
        u_dir = sdir / "per_user" / uid
        hist_eps = load_episodes_jsonl(u_dir / "history_episodes.jsonl")
        test_eps = load_episodes_jsonl(u_dir / "test_episodes.jsonl")
        per_user_splits[uid] = UserChronologicalSplit(
            user_id=uid,
            history=hist_eps,
            val=[],
            test=test_eps,
        )

    c1_shared_eps = load_episodes_jsonl(sdir / "c1_shared_train_episodes.jsonl")
    if not c1_shared_eps:
        c1_shared_eps = [ep for uid in c1_users for ep in per_user_splits[uid].history]

    bundle = BenchmarkSplitBundle(
        benchmark_name=str(manifest.get("bundle_name", sdir.name)),
        c1_train_users=c1_users,
        heldout_personal_users=heldout_users,
        per_user_splits=per_user_splits,
        c1_shared_train_episodes=c1_shared_eps,
        c1_shared_val_episodes=[],
        seed=int(manifest.get("seed", 42)),
    )
    assert_zero_user_leakage(bundle)

    # Resolve target evaluation user IDs (`gate15` vs `all25` vs `smoke_2plus2`)
    gate15_path = sdir / "gate_15_users.json"
    if user_subset == "gate15" or (user_subset == "auto" and gate15_path.is_file()):
        if gate15_path.is_file():
            g15 = json.loads(gate15_path.read_text(encoding="utf-8"))
            target_eval_users = [str(u) for u in g15["gate_15_user_ids"]]
        else:
            target_eval_users = list(heldout_users)
    else:
        target_eval_users = list(heldout_users)

    verify_zero_user_leakage(c1_users, target_eval_users)
    return bundle, target_eval_users, manifest


def unified_to_raw_episode(ep: UnifiedEpisode) -> RawUserEpisode:
    ts_float = 0.0
    digits = "".join(ch for ch in ep.ts if ch.isdigit())
    if digits:
        try:
            ts_float = float(digits[:14])
        except ValueError:
            ts_float = 0.0
    return RawUserEpisode(
        user_id=ep.user_id,
        episode_id=ep.episode_id,
        app_name=ep.app,
        actions=[st.action for st in ep.steps],
        screenshots=[st.screenshot for st in ep.steps],
        instruction_orig=ep.instruction_orig,
        timestamp=ts_float,
        metadata={"intent_class": ep.intent_class, "scenario": ep.scenario},
    )


def build_deterministic_mock_teacher(prompt: str) -> str:
    """Deterministic teacher used ONLY when `--execution-backend mock` is passed in CPU tests."""
    if "Generate the relabeled JSON object:" in prompt:
        app_line = "App"
        for ln in prompt.splitlines():
            if ln.startswith("App:"):
                app_line = ln.split(":", 1)[1].strip() or "App"
        return json.dumps(
            {
                "vague_instruction": "Help me complete my usual routine task",
                "explicit_instruction": f"Open {app_line} and execute my preferred routine",
                "preference_slots_omitted": [app_line],
                "preference_category": "process_habit",
            },
            ensure_ascii=False,
        )
    if "Candidate Vague Instruction:" in prompt:
        return json.dumps(
            {
                "leaked": False,
                "leaked_terms": [],
                "rewritten_vague_instruction": "Help me complete my usual routine task",
            }
        )
    if "Extract explicit static or semi-static personal facts" in prompt:
        return json.dumps(
            {"facts": [{"key": "preferred_app", "value": "Meituan", "category": "app", "confidence": 0.9}]}
        )
    if "inducting concise, generalizable user habit principles" in prompt:
        return json.dumps({"principles": ["Consistently uses preferred default app and lowest-fee option"]})
    return "{}"


def save_relabeled_episodes(episodes: list[RelabeledEpisode], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([e.to_dict() for e in episodes], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_relabeled_episodes(path: Path) -> list[RelabeledEpisode]:
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        RelabeledEpisode(
            user_id=str(it["user_id"]),
            episode_id=str(it["episode_id"]),
            app_name=str(it.get("app_name", "")),
            vague_instruction=str(it["vague_instruction"]),
            explicit_instruction=str(it["explicit_instruction"]),
            preference_slots_omitted=list(it.get("preference_slots_omitted", [])),
            preference_category=str(it.get("preference_category", "process_habit")),
            ground_truth_actions=[GUIAction.from_dict(a) for a in it["ground_truth_actions"]],
            screenshots=list(it.get("screenshots", [])),
            principle_statements=list(it.get("principle_statements", [])),
            extracted_facts=list(it.get("extracted_facts", [])),
            leakage_passed=bool(it.get("leakage_passed", True)),
            rewrite_attempts=int(it.get("rewrite_attempts", 0)),
            timestamp=float(it.get("timestamp", 0.0)),
            raw_instruction=str(it.get("raw_instruction", "")),
        )
        for it in raw
    ]


def relabeled_to_history_records(episodes: list[RelabeledEpisode]) -> list[HistoricalEpisodeRecord]:
    records: list[HistoricalEpisodeRecord] = []
    for ep in sorted(episodes, key=lambda e: (e.timestamp, e.episode_id)):
        act_str = " -> ".join(a.to_compact_str() for a in ep.ground_truth_actions)
        pref_note = "; ".join(ep.principle_statements[:2]) if ep.principle_statements else ep.explicit_instruction
        records.append(
            HistoricalEpisodeRecord(
                episode_id=ep.episode_id,
                user_id=ep.user_id,
                app_name=ep.app_name,
                instruction=ep.explicit_instruction or ep.vague_instruction,
                action_summary=act_str,
                timestamp=ep.timestamp,
                preference_note=pref_note,
            )
        )
    return records


def relabeled_to_router_docs(episodes: list[RelabeledEpisode]) -> list[str]:
    """Build C5 router BM25 documents combining relabeled `vague_instruction`, `explicit_instruction`,
    and inducted `principle_statements` so vague test queries match historical vague intents."""
    docs: list[str] = []
    for ep in episodes:
        prins = "; ".join(ep.principle_statements[:2])
        docs.append(
            f"[{ep.app_name}] vague={ep.vague_instruction} | explicit={ep.explicit_instruction} | {prins}"
        )
    return docs


def load_fact_store_if_exists(path: Path, user_id: str) -> FactSlotStore:
    if path.is_file():
        return FactSlotStore.load_json(path)
    return FactSlotStore(user_id=user_id)


def categorize_failures_from_step_jsonl(
    step_jsonl_path: Path,
    method_name: str,
) -> list[dict[str, Any]]:
    """Classify failed evaluation steps into actionable failure modes for `failure_cases.jsonl`."""
    if not step_jsonl_path.is_file():
        return []
    failures: list[dict[str, Any]] = []
    with step_jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            if bool(row.get("step_success")):
                continue
            raw_pred = row.get("pred_action") or row.get("predicted_action")
            if raw_pred is None:
                continue
            pred = parse_action(raw_pred)
            gt = parse_action(row["gt_action"])
            dist = row.get("norm_coord_distance")

            if pred.action_type == "finish" and gt.action_type != "finish":
                category = "premature_finish"
            elif pred.action_type != "finish" and gt.action_type == "finish":
                category = "missed_finish"
            elif bool(row.get("type_match")) and pred.action_type in ("click", "long_press"):
                category = "coordinate_miss"
            elif pred.action_type in ("open_app", "type", "ask_user") and (
                pred.action_type == gt.action_type or pred.action_type == "ask_user"
            ):
                category = "missing_preference_or_wrong_slot"
            else:
                category = "wrong_app_or_element"

            failures.append(
                {
                    "method": method_name,
                    "category": category,
                    "user_id": row.get("user_id"),
                    "episode_id": row.get("episode_id"),
                    "step_idx": row.get("step_idx"),
                    "instruction": row.get("instruction"),
                    "predicted_action": pred.to_dict(),
                    "gt_action": gt.to_dict(),
                    "norm_coord_distance": round(float(dist), 2) if isinstance(dist, (int, float)) and not math.isnan(dist) else None,
                }
            )
    return failures
