"""Benchmark Dataset Loaders & AndroidControl Anchor Builder (`minime.data.loaders`).

Provides production loaders for:
  1. `ACL26-PersonalAlign` (`AndroidIntent`): 775 preference episodes (7,915 GUI steps),
     215 routine proactive episodes, 83 user profiles, and 20,000 longitudinal history records.
  2. `FingerTip-20K`: 20,000 real-user episodes across 83 users (`total.csv`, `train_set.csv`,
     `test_execution.csv`, `<uid>/<time>/action.jsonl`, `Screenshots_<time>/`).
  3. `PrefDiag-Bench`: 53 Basic + 265 Stage-1 + 265 Stage-2 behavioral-log tasks (`data/*.jsonl`).
  4. `AndroidControl` (`smolagents/android-control`): ~2,000 general GUI anchor steps for C3/C6
     anti-forgetting replay + 500 held-out general retention evaluation steps.
"""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path
import random
import struct
from typing import Any

from minime.agent.schema import ActionValidationError
from minime.data.normalizer import (
    fast_read_image_size,
    normalize_fingertip_or_android_intent_action,
    normalize_structured_action_dict,
)
from minime.data.schema import (
    UnifiedEpisode,
    UnifiedStep,
    group_steps_into_episodes,
    write_steps_jsonl,
)


def load_user_profiles_csv(csv_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load `user_profile.csv` (83 users in `FingerTip-20K` / `ACL26-PersonalAlign`)."""
    p = Path(csv_path)
    profiles: dict[str, dict[str, Any]] = {}
    if not p.is_file():
        return profiles
    with p.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            uid = str(row.get("user_id", "")).strip()
            if not uid:
                continue
            profiles[uid] = {
                "user_id": uid,
                "sex": row.get("sex", ""),
                "age": int(row["age"]) if str(row.get("age", "")).isdigit() else row.get("age", ""),
                "occupation": row.get("occupation", ""),
                "address": row.get("address", ""),
                "family": row.get("family", ""),
                "phone_brand": row.get("phone_brand", ""),
            }
    return profiles


def resolve_fingertip_episode_dir(
    fingertip_root: str | Path | None,
    user_id: str,
    ts: str,
) -> Path | None:
    """Resolve an episode directory across both `<root>/<uid>/<uid>/<ts>` and `<root>/<uid>/<ts>` layouts."""
    if not fingertip_root:
        return None
    base = Path(fingertip_root)
    candidates = [
        base / str(user_id) / str(user_id) / str(ts),
        base / str(user_id) / str(ts),
        base / "Fingertip" / str(user_id) / str(user_id) / str(ts),
        base / "Fingertip" / str(user_id) / str(ts),
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def resolve_personal_align_screenshot(
    raw_img_path: str,
    personal_align_root: Path,
    fingertip_root: Path | None = None,
) -> Path:
    """Resolve a screenshot path referenced in `ACL26-PersonalAlign/data/personal_execution/personal_execution.json`."""
    clean_rel = raw_img_path.strip()
    if clean_rel.startswith("./"):
        clean_rel = clean_rel[2:]

    direct = personal_align_root / clean_rel
    if direct.is_file() or fingertip_root is None:
        return direct

    # Map `data/Fingertip/<uid>/<uid>/<ts>/Screenshots_<ts>/<img.jpg>` onto `fingertip_root`
    prefix = "data/Fingertip/"
    if clean_rel.startswith(prefix):
        tail = clean_rel[len(prefix) :]
        parts = tail.split("/")
        # Candidate 1: exact tail under fingertip_root (`<uid>/<uid>/<ts>/...`)
        cand1 = fingertip_root / tail
        if cand1.is_file():
            return cand1
        # Candidate 2: deduplicated `<uid>/<ts>/...` layout
        if len(parts) >= 4 and parts[0] == parts[1]:
            cand2 = fingertip_root / "/".join(parts[1:])
            if cand2.is_file():
                return cand2
            # Candidate 3: `screenshots/<img.jpg>` lowercase folder variant
            cand3 = fingertip_root / parts[1] / parts[2] / "screenshots" / parts[-1]
            if cand3.is_file():
                return cand3
        return cand1

    return direct


def load_android_intent_eval_episodes(
    personal_align_root: str | Path,
    fingertip_root: str | Path | None = None,
    default_screen_size: tuple[int, int] = (1080, 2400),
) -> list[UnifiedEpisode]:
    """Load all 775 annotated preference episodes (7,915 GUI steps) from `ACL26-PersonalAlign`."""
    pa_root = Path(personal_align_root)
    ft_root = Path(fingertip_root) if fingertip_root else None

    exec_json = pa_root / "data" / "personal_execution" / "personal_execution.json"
    samples_json = pa_root / "data" / "personal_execution" / "personal_samples.json"
    profiles = load_user_profiles_csv(pa_root / "samples" / "user_profile.csv")

    sample_meta_by_ep: dict[str, dict[str, Any]] = {}
    if samples_json.is_file():
        with samples_json.open("r", encoding="utf-8") as f:
            for item in json.load(f):
                uid = str(item["user_id"]).strip()
                ts = str(item["time"]).strip()
                sample_meta_by_ep[f"{uid}_{ts}"] = item

    with exec_json.open("r", encoding="utf-8") as f:
        raw_steps = json.load(f)

    size_cache: dict[str, tuple[int, int]] = {}
    unified_steps: list[UnifiedStep] = []

    for rec in raw_steps:
        uid = str(rec["user_id"]).strip()
        raw_step_id = str(rec["id"]).strip()
        if "_" in raw_step_id:
            ep_id, idx_str = raw_step_id.rsplit("_", 1)
            step_idx = int(idx_str) if idx_str.isdigit() else 0
        else:
            ep_id, step_idx = raw_step_id, 0

        ts = ep_id.split("_", 1)[1] if "_" in ep_id else ""
        ep_meta = sample_meta_by_ep.get(ep_id, {})

        resolved_img = resolve_personal_align_screenshot(
            rec.get("img_path", ""), pa_root, ft_root
        )
        img_str = str(resolved_img)
        if img_str not in size_cache:
            size_cache[img_str] = fast_read_image_size(resolved_img, default_size=default_screen_size)
        w, h = size_cache[img_str]

        gui_action, act_meta = normalize_fingertip_or_android_intent_action(
            rec["answer"],
            screen_width=w,
            screen_height=h,
        )

        app_name = str(rec.get("app_name") or ep_meta.get("app_name") or ep_meta.get("app") or "")
        unified_steps.append(
            UnifiedStep(
                user_id=uid,
                episode_id=ep_id,
                step_idx=step_idx,
                ts=ts,
                app=app_name,
                screenshot=img_str,
                a11y_tree=None,
                action=gui_action,
                instruction_orig=str(rec.get("instruction", "")),
                instruction_ambiguous=str(rec.get("ambiguous_instruction", "")) or None,
                instruction_explicit=str(rec.get("instruction", "")) or None,
                scenario=ep_meta.get("scenario"),
                intent_class=ep_meta.get("intentClass"),
                screen_width=w,
                screen_height=h,
                metadata={
                    "raw_id": raw_step_id,
                    "raw_answer": rec["answer"],
                    "raw_img_path": rec.get("img_path", ""),
                    "package_name": ep_meta.get("app", ""),
                    **act_meta,
                },
            )
        )

    episodes = group_steps_into_episodes(unified_steps)
    for ep in episodes:
        if ep.user_id in profiles:
            ep.user_profile = profiles[ep.user_id]
    return episodes


def load_fingertip_episodes(
    fingertip_repo_root: str | Path,
    fingertip_data_root: str | Path | None = None,
    csv_filename: str = "total.csv",
    user_filter: set[str] | None = None,
    max_episodes_per_user: int | None = None,
    require_extracted_actions: bool = False,
    default_screen_size: tuple[int, int] = (1080, 2400),
) -> list[UnifiedEpisode]:
    """Load `FingerTip-20K` episodes from CSV index (`total.csv` / `train_set.csv` / `test_execution.csv`)
    and link step-level `action.jsonl` + screenshots when `fingertip_data_root` is available on disk.
    """
    repo_root = Path(fingertip_repo_root)
    csv_path = repo_root / csv_filename
    if not csv_path.is_file():
        # Also allow `ACL26-PersonalAlign/samples/total.csv`
        alt = repo_root / "samples" / csv_filename
        if alt.is_file():
            csv_path = alt
        else:
            raise FileNotFoundError(f"Could not find {csv_filename} in {repo_root}")

    profiles_path = repo_root / "user_profile.csv"
    if not profiles_path.is_file():
        profiles_path = repo_root / "samples" / "user_profile.csv"
    profiles = load_user_profiles_csv(profiles_path)

    episodes: list[UnifiedEpisode] = []
    per_user_counts: dict[str, int] = {}
    size_cache: dict[str, tuple[int, int]] = {}

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            uid = str(row["user_id"]).strip()
            if user_filter is not None and uid not in user_filter:
                continue
            if max_episodes_per_user is not None and per_user_counts.get(uid, 0) >= max_episodes_per_user:
                continue

            ts = str(row["time"]).strip()
            ep_id = f"{uid}_{ts}"
            app_pkg = str(row.get("app", "")).strip()
            intent = str(row.get("intentDescription") or row.get("originalInstruction") or "").strip()
            ambig = row.get("ambiguousInstruction")
            scenario = row.get("scenario")
            intent_class = row.get("intentClass")

            ep_dir = resolve_fingertip_episode_dir(fingertip_data_root, uid, ts)
            steps: list[UnifiedStep] = []

            if ep_dir is not None and (ep_dir / "action.jsonl").is_file():
                screenshots_dir = ep_dir / f"Screenshots_{ts}"
                if not screenshots_dir.is_dir():
                    screenshots_dir = ep_dir / "screenshots"

                with (ep_dir / "action.jsonl").open("r", encoding="utf-8") as af:
                    step_idx = 0
                    for line in af:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        raw_dict = json.loads(stripped)
                        img_name = next(iter(raw_dict.keys()))
                        raw_act_str = next(iter(raw_dict.values()))
                        img_file = screenshots_dir / img_name
                        img_key = str(img_file)
                        if img_key not in size_cache:
                            size_cache[img_key] = fast_read_image_size(
                                img_file, default_size=default_screen_size
                            )
                        w, h = size_cache[img_key]
                        xml_candidate = screenshots_dir / f"tree_{Path(img_name).stem}.xml"
                        if not xml_candidate.is_file():
                            xml_candidate = screenshots_dir / (Path(img_name).stem + ".xml")
                        a11y_path = str(xml_candidate) if xml_candidate.is_file() else None

                        gui_act, act_meta = normalize_fingertip_or_android_intent_action(
                            raw_act_str, screen_width=w, screen_height=h
                        )
                        steps.append(
                            UnifiedStep(
                                user_id=uid,
                                episode_id=ep_id,
                                step_idx=step_idx,
                                ts=ts,
                                app=app_pkg,
                                screenshot=img_key,
                                a11y_tree=a11y_path,
                                action=gui_act,
                                instruction_orig=intent,
                                instruction_ambiguous=ambig,
                                scenario=scenario,
                                intent_class=intent_class,
                                screen_width=w,
                                screen_height=h,
                                metadata={"raw_answer": raw_act_str, **act_meta},
                            )
                        )
                        step_idx += 1
            elif require_extracted_actions:
                continue

            episodes.append(
                UnifiedEpisode(
                    user_id=uid,
                    episode_id=ep_id,
                    ts=ts,
                    app=app_pkg,
                    instruction_orig=intent,
                    steps=steps,
                    instruction_ambiguous=ambig,
                    scenario=scenario,
                    intent_class=intent_class,
                    user_profile=profiles.get(uid),
                    metadata={
                        "action_length_csv": int(row["action_length"])
                        if str(row.get("action_length", "")).isdigit()
                        else None,
                    },
                )
            )
            per_user_counts[uid] = per_user_counts.get(uid, 0) + 1

    episodes.sort(key=lambda e: (e.user_id, e.ts, e.episode_id))
    return episodes


def load_prefdiag_tasks(
    prefdiag_root: str | Path,
    stage: str = "stage2",
) -> list[dict[str, Any]]:
    """Load `PrefDiag-Bench` JSONL inputs (`basic`, `stage1`, or `stage2`) merged with `task_catalog.jsonl`."""
    root = Path(prefdiag_root)
    stage_norm = stage.strip().lower()
    if stage_norm not in {"basic", "stage1", "stage2"}:
        raise ValueError(f"stage must be one of basic/stage1/stage2, got {stage!r}")

    catalog_by_id: dict[str, dict[str, Any]] = {}
    cat_path = root / "data" / "task_catalog.jsonl"
    if cat_path.is_file():
        with cat_path.open("r", encoding="utf-8") as cf:
            for line in cf:
                if line.strip():
                    item = json.loads(line)
                    catalog_by_id[item["task_id"]] = item

    stage_path = root / "data" / f"{stage_norm}.jsonl"
    records: list[dict[str, Any]] = []
    with stage_path.open("r", encoding="utf-8") as sf:
        for line in sf:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = catalog_by_id.get(row["task_id"], {})
            records.append({**meta, **row})
    return records


def _image_bytes_dimensions(img_bytes: bytes, default_size: tuple[int, int] = (1080, 2400)) -> tuple[int, int]:
    """Extract `(width, height)` directly from raw PNG/JPEG bytes."""
    if len(img_bytes) < 24:
        return default_size
    if img_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        w, h = struct.unpack(">II", img_bytes[16:24])
        if w > 0 and h > 0:
            return int(w), int(h)
    if img_bytes[:2] == b"\xff\xd8":
        idx = 2
        n = len(img_bytes)
        while idx < n - 8:
            if img_bytes[idx] != 0xFF:
                idx += 1
                continue
            while idx < n and img_bytes[idx] == 0xFF:
                idx += 1
            if idx >= n:
                break
            m = img_bytes[idx]
            idx += 1
            if m in (0xD8, 0xD9) or (0xD0 <= m <= 0xD7):
                continue
            if idx + 2 > n:
                break
            seg_len = struct.unpack(">H", img_bytes[idx : idx + 2])[0]
            if seg_len < 2 or idx + seg_len > n:
                break
            if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
                if idx + 7 <= n:
                    _, h, w = struct.unpack(">BHH", img_bytes[idx + 2 : idx + 7])
                    if w > 0 and h > 0:
                        return int(w), int(h)
                break
            idx += seg_len
    return default_size


def build_android_control_anchor_set(
    parquet_dir: str | Path,
    output_dir: str | Path,
    num_anchor_steps: int = 2000,
    num_eval_steps: int = 500,
    save_images: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract ~2,000 general GUI replay anchor steps + 500 retention evaluation steps
    from `smolagents/android-control` parquet shards into unified JSONL + image files.
    """
    import pyarrow.parquet as pq  # type: ignore

    p_dir = Path(parquet_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "screenshots"
    if save_images:
        img_dir.mkdir(parents=True, exist_ok=True)

    def _collect_from_shards(shard_paths: list[Path], target_steps: int, split_tag: str) -> list[UnifiedStep]:
        pool: list[tuple[dict[str, Any], bytes | None, tuple[int, int]]] = []
        max_pool = max(target_steps * 2, target_steps + 500)
        for sp in sorted(shard_paths):
            table = pq.read_table(sp)
            rows = table.to_pylist()
            for row in rows:
                ep_id = str(row.get("episode_id", ""))
                goal = str(row.get("goal", "")).strip()
                actions = row.get("actions") or []
                b64_list = row.get("screenshots_b64") or []
                step_insts = row.get("step_instructions") or []
                n_steps = min(len(actions), len(b64_list)) if b64_list else len(actions)
                for s_idx in range(n_steps):
                    raw_act = actions[s_idx]
                    if not isinstance(raw_act, dict):
                        continue
                    img_bytes: bytes | None = None
                    w, h = 1080, 2400
                    if s_idx < len(b64_list) and b64_list[s_idx]:
                        b64_str = b64_list[s_idx]
                        if "," in b64_str[:64]:
                            b64_str = b64_str.split(",", 1)[1]
                        try:
                            img_bytes = base64.b64decode(b64_str)
                            w, h = _image_bytes_dimensions(img_bytes)
                        except Exception:
                            img_bytes = None
                    try:
                        gui_act, act_meta = normalize_structured_action_dict(
                            raw_act, screen_width=w, screen_height=h
                        )
                    except ActionValidationError:
                        continue

                    step_inst = (
                        str(step_insts[s_idx]).strip()
                        if s_idx < len(step_insts) and step_insts[s_idx]
                        else ""
                    )
                    rec_meta = {
                        "episode_id": f"ac_{split_tag}_{ep_id}",
                        "step_idx": s_idx,
                        "goal": goal,
                        "step_instruction": step_inst,
                        "action": gui_act,
                        "app_name": str(raw_act.get("app_name") or ""),
                        "act_meta": act_meta,
                    }
                    pool.append((rec_meta, img_bytes, (w, h)))
                if len(pool) >= max_pool:
                    break
            if len(pool) >= max_pool:
                break

        rng = random.Random(seed)
        if len(pool) > target_steps:
            chosen = rng.sample(pool, target_steps)
        else:
            chosen = pool

        steps_out: list[UnifiedStep] = []
        for idx, (rm, ibytes, (w, h)) in enumerate(chosen):
            scr_path = ""
            if save_images and ibytes:
                ext = ".png" if ibytes.startswith(b"\x89PNG") else ".jpg"
                img_file = img_dir / f"{rm['episode_id']}_{rm['step_idx']}{ext}"
                if not img_file.exists():
                    img_file.write_bytes(ibytes)
                scr_path = str(img_file)

            steps_out.append(
                UnifiedStep(
                    user_id="android_control_anchor",
                    episode_id=rm["episode_id"],
                    step_idx=rm["step_idx"],
                    ts=f"20250101_{idx:06d}",
                    app=rm["app_name"],
                    screenshot=scr_path,
                    a11y_tree=None,
                    action=rm["action"],
                    instruction_orig=rm["goal"] or rm["step_instruction"] or "Complete the GUI task",
                    instruction_explicit=rm["step_instruction"] or rm["goal"],
                    screen_width=w,
                    screen_height=h,
                    metadata={"step_instruction": rm["step_instruction"], **rm["act_meta"]},
                )
            )
        return steps_out

    train_shards = sorted(p_dir.glob("train-*.parquet"))
    test_shards = sorted(p_dir.glob("test-*.parquet"))

    anchor_steps = _collect_from_shards(train_shards, num_anchor_steps, "train") if train_shards else []
    eval_steps = _collect_from_shards(test_shards, num_eval_steps, "test") if test_shards else []

    anchor_jsonl = out_dir / f"anchor_replay_{len(anchor_steps)}.jsonl"
    eval_jsonl = out_dir / f"retention_eval_{len(eval_steps)}.jsonl"
    if anchor_steps:
        write_steps_jsonl(anchor_steps, anchor_jsonl)
    if eval_steps:
        write_steps_jsonl(eval_steps, eval_jsonl)

    summary = {
        "anchor_steps": len(anchor_steps),
        "eval_steps": len(eval_steps),
        "anchor_jsonl": str(anchor_jsonl),
        "eval_jsonl": str(eval_jsonl),
        "screenshots_dir": str(img_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
