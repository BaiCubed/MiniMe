"""Materialize Verified, Screenshot-Checked Split Bundles (`smoke_2plus2/` & `gate_v1/`) (`minime.data.build_splits`).

Builds the two canonical Stage-1 dataset bundles on disk:
  1. `gate_v1/`:
     - Strict per-user chronological split FIRST (80% `total.csv` history / 20% official `AndroidIntent` test)
     - Deterministic 70/30 user-ID split SECOND across all 82 `AndroidIntent` users
       (`57` C1 shared-adapter train users, `25` held-out personalization test users)
     - `gate_15_users.json`: deterministic manifest of 15 representative held-out test users with
       `>= 150` history episodes each (supporting history-length curve buckets `10 / 25 / 50 / 100 / 150+`
       for `reports/motivation_fig.png`), while keeping all 25 held-out test users materialized and ready.
     - Enforces `assert_zero_user_leakage()` and verifies 100% screenshot file existence & valid image headers.
  2. `smoke_2plus2/`:
     - Deterministic `2 C1 train + 2 held-out test` user subset (`10` chronological history episodes +
       official `AndroidIntent` test episodes per user), leak-checked and screenshot-verified for Deliverable 3.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import re
from typing import Any

from minime.agent.schema import GUIAction
from minime.data.loaders import (
    load_android_intent_eval_episodes,
    load_user_profiles_csv,
    resolve_fingertip_episode_dir,
)
from minime.data.normalizer import (
    fast_read_image_size,
    normalize_fingertip_or_android_intent_action,
)
from minime.data.schema import (
    UnifiedEpisode,
    UnifiedStep,
    write_steps_jsonl,
)
from minime.data.splits import (
    BenchmarkSplitBundle,
    CrossFitFoldSpec,
    CrossFitSplitBundle,
    DataLeakageError,
    UserChronologicalSplit,
    assert_zero_crossfit_leakage,
    assert_zero_user_leakage,
    build_crossfit_v1_splits,
    split_users_for_c1_and_personalization,
)

_OPEN_APP_INTENT_RE = re.compile(
    r"^(?:打开|进入|使用|在|去|启动)\s*([A-Za-z0-9\u4e00-\u9fff·\-_]{1,16}?)(?:App|APP|客户端|软件|小程序|应用|里|中|上|内|查看|搜索|点|看|发|听|买|查|设置|，|,| )",
    re.UNICODE,
)

_COMMON_PACKAGE_TO_CN_APP: dict[str, str] = {
    "com.tencent.mm": "微信",
    "com.tencent.mobileqq": "QQ",
    "com.tencent.wework": "企业微信",
    "com.tencent.qqmusic": "QQ音乐",
    "tv.danmaku.bili": "哔哩哔哩",
    "com.xingin.xhs": "小红书",
    "com.ss.android.ugc.aweme": "抖音",
    "com.sankuai.meituan": "美团",
    "me.ele": "饿了么",
    "com.eg.android.AlipayGphone": "支付宝",
    "com.taobao.taobao": "淘宝",
    "com.jingdong.app.mall": "京东",
    "com.xunmeng.pinduoduo": "拼多多",
    "com.autonavi.minimap": "高德地图",
    "com.baidu.BaiduMap": "百度地图",
    "com.netease.cloudmusic": "网易云音乐",
    "com.zhihu.android": "知乎",
    "com.sina.weibo": "微博",
    "ctrip.android.view": "携程旅行",
    "com.MobileTicket": "铁路12306",
    "com.cainiao.wireless": "菜鸟",
    "com.alibaba.android.rimet": "钉钉",
}


def build_package_to_app_name_map(personal_samples_path: Path) -> dict[str, str]:
    """Build modal `package -> human-readable app_name` lookup from `personal_samples.json` + defaults."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    if personal_samples_path.is_file():
        with personal_samples_path.open("r", encoding="utf-8") as f:
            for item in json.load(f):
                pkg = str(item.get("app") or "").strip()
                name = str(item.get("app_name") or "").strip()
                if pkg and name and "launcher" not in pkg.lower():
                    counts[pkg][name] += 1

    mapping = dict(_COMMON_PACKAGE_TO_CN_APP)
    for pkg, ctr in counts.items():
        mapping[pkg] = ctr.most_common(1)[0][0]
    return mapping


def infer_human_app_name(
    package_name: str,
    intent_description: str,
    pkg_map: dict[str, str],
) -> str:
    """Infer clean Chinese/display `app_name` for Step 0 `open_app(app_name)` on `desktop.jpg`."""
    m = _OPEN_APP_INTENT_RE.search(intent_description.strip())
    if m:
        cand = m.group(1).strip()
        if cand and cand not in {"手机", "桌面", "屏幕", "系统"}:
            return cand
    if package_name in pkg_map:
        return pkg_map[package_name]
    if "." in package_name:
        leaf = package_name.rsplit(".", 1)[-1].strip()
        if leaf and leaf.lower() not in {"launcher", "android", "app", "view", "activity"}:
            return leaf
    return package_name or "应用"


def verify_screenshot_file(
    screenshot_path: str | Path,
    size_cache: dict[str, tuple[int, int]],
) -> tuple[int, int]:
    """Verify a screenshot file exists, is non-empty, and has valid PNG/JPEG header dimensions."""
    s_key = str(screenshot_path)
    if s_key in size_cache:
        return size_cache[s_key]

    p = Path(screenshot_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing screenshot file on disk: {p}")
    sz = p.stat().st_size
    if sz <= 0:
        raise ValueError(f"Empty (0-byte) screenshot file on disk: {p}")

    w, h = fast_read_image_size(p, default_size=(-1, -1))
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid or unreadable PNG/JPEG header in screenshot: {p} (size={sz} bytes)")

    size_cache[s_key] = (w, h)
    return w, h


def _write_episodes_jsonl(episodes: list[UnifiedEpisode], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(ep.to_json(ensure_ascii=False) + "\n")
    return len(episodes)


def load_full_android_intent_corpus_with_history(
    personal_align_root: str | Path,
    fingertip_root: str | Path,
    verify_screenshots: bool = True,
    prepend_desktop_open_app: bool = True,
) -> tuple[dict[str, UserChronologicalSplit], dict[str, Any]]:
    """Build per-user chronological `80% history / 20% official AndroidIntent test` splits
    across all 82 `AndroidIntent` users, linking every history episode's `action.jsonl` + screenshots.
    """
    pa_root = Path(personal_align_root)
    ft_root = Path(fingertip_root)
    desktop_img = pa_root / "samples" / "desktop.jpg"
    pkg_map = build_package_to_app_name_map(
        pa_root / "data" / "personal_execution" / "personal_samples.json"
    )
    profiles = load_user_profiles_csv(pa_root / "samples" / "user_profile.csv")

    size_cache: dict[str, tuple[int, int]] = {}
    if verify_screenshots:
        desktop_w, desktop_h = verify_screenshot_file(desktop_img, size_cache)
    else:
        desktop_w, desktop_h = fast_read_image_size(desktop_img, default_size=(1080, 2400))

    # 1. Load official 775 evaluation episodes (7,915 steps across 82 users)
    eval_episodes = load_android_intent_eval_episodes(pa_root, ft_root)
    eval_by_user: dict[str, list[UnifiedEpisode]] = defaultdict(list)
    eval_ep_ids: set[str] = set()
    verified_eval_steps = 0

    for ep in eval_episodes:
        if verify_screenshots:
            for st in ep.steps:
                verify_screenshot_file(st.screenshot, size_cache)
                verified_eval_steps += 1
        eval_by_user[ep.user_id].append(ep)
        eval_ep_ids.add(ep.episode_id)

    for uid in eval_by_user:
        eval_by_user[uid].sort(key=lambda e: e.sort_key)

    target_users = sorted(eval_by_user.keys(), key=lambda u: int(u) if u.isdigit() else u)

    # 2. Load longitudinal `total.csv` records and take strict chronological first 80% per user
    total_csv = pa_root / "samples" / "total.csv"
    rows_by_user: dict[str, list[dict[str, str]]] = defaultdict(list)
    with total_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uid = str(row["user_id"]).strip()
            if uid in eval_by_user:
                rows_by_user[uid].append(row)

    per_user_splits: dict[str, UserChronologicalSplit] = {}
    verified_hist_steps = 0
    actionless_hist_episodes = 0
    upstream_missing_step_imgs = 0

    for uid in target_users:
        u_rows = sorted(rows_by_user[uid], key=lambda r: str(r["time"]).strip())
        cutoff = int(len(u_rows) * 0.80)
        hist_rows = u_rows[:cutoff]

        hist_episodes: list[UnifiedEpisode] = []
        for r in hist_rows:
            ts = str(r["time"]).strip()
            ep_id = f"{uid}_{ts}"
            if ep_id in eval_ep_ids:
                raise DataLeakageError(
                    f"Official eval episode {ep_id} unexpectedly appeared in chronological first 80%!"
                )

            ep_dir = resolve_fingertip_episode_dir(ft_root, uid, ts)
            if ep_dir is None:
                if verify_screenshots:
                    raise FileNotFoundError(
                        f"Missing extracted FingerTip episode directory for {ep_id} under {ft_root}"
                    )
                continue

            if not (ep_dir / "action.jsonl").is_file():
                # Upstream FingerTip-20K archive has 19,564/20,000 action.jsonl files (436 survey-only episodes)
                actionless_hist_episodes += 1
                continue

            scr_dir = ep_dir / f"Screenshots_{ts}"
            if not scr_dir.is_dir():
                scr_dir = ep_dir / "screenshots"

            pkg_name = str(r.get("app") or "").strip()
            intent_orig = str(r.get("intentDescription") or "").strip()
            scenario = r.get("scenario")
            intent_class = r.get("intentClass")
            app_display = infer_human_app_name(pkg_name, intent_orig, pkg_map)

            raw_step_entries: list[tuple[Path, str, str | None, tuple[int, int]]] = []
            with (ep_dir / "action.jsonl").open("r", encoding="utf-8") as af:
                for line in af:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    d = json.loads(stripped)
                    img_name = next(iter(d.keys()))
                    raw_act_str = next(iter(d.values()))
                    img_path = scr_dir / img_name
                    if not img_path.is_file():
                        # Matches `ACL26-PersonalAlign/data/sample_data.py` line 32 upstream filter
                        upstream_missing_step_imgs += 1
                        continue
                    if verify_screenshots:
                        w, h = verify_screenshot_file(img_path, size_cache)
                    else:
                        w, h = fast_read_image_size(img_path, default_size=(1080, 2400))

                    xml_cand = scr_dir / f"tree_{Path(img_name).stem}.xml"
                    if not xml_cand.is_file():
                        xml_cand = scr_dir / (Path(img_name).stem + ".xml")
                    a11y_str = str(xml_cand) if xml_cand.is_file() else None
                    raw_step_entries.append((img_path, raw_act_str, a11y_str, (w, h)))

            if not raw_step_entries:
                actionless_hist_episodes += 1
                continue

            steps: list[UnifiedStep] = []
            next_idx = 0
            if prepend_desktop_open_app:
                steps.append(
                    UnifiedStep(
                        user_id=uid,
                        episode_id=ep_id,
                        step_idx=0,
                        ts=ts,
                        app=app_display,
                        screenshot=str(desktop_img),
                        a11y_tree=None,
                        action=GUIAction.open_app(app_display),
                        instruction_orig=intent_orig,
                        scenario=scenario,
                        intent_class=intent_class,
                        screen_width=desktop_w,
                        screen_height=desktop_h,
                        metadata={"package_name": pkg_name, "synthetic_step0_open_app": True},
                    )
                )
                if verify_screenshots:
                    verified_hist_steps += 1
                next_idx = 1

            for img_path, raw_act_str, a11y_str, (w, h) in raw_step_entries:
                try:
                    gui_act, act_meta = normalize_fingertip_or_android_intent_action(
                        raw_act_str, screen_width=w, screen_height=h
                    )
                except Exception:
                    continue
                if verify_screenshots:
                    verified_hist_steps += 1
                steps.append(
                    UnifiedStep(
                        user_id=uid,
                        episode_id=ep_id,
                        step_idx=next_idx,
                        ts=ts,
                        app=app_display,
                        screenshot=str(img_path),
                        a11y_tree=a11y_str,
                        action=gui_act,
                        instruction_orig=intent_orig,
                        scenario=scenario,
                        intent_class=intent_class,
                        screen_width=w,
                        screen_height=h,
                        metadata={"package_name": pkg_name, "raw_answer": raw_act_str, **act_meta},
                    )
                )
                next_idx += 1

            if steps:
                hist_episodes.append(
                    UnifiedEpisode(
                        user_id=uid,
                        episode_id=ep_id,
                        ts=ts,
                        app=app_display,
                        instruction_orig=intent_orig,
                        steps=steps,
                        scenario=scenario,
                        intent_class=intent_class,
                        user_profile=profiles.get(uid),
                        metadata={"package_name": pkg_name},
                    )
                )

        per_user_splits[uid] = UserChronologicalSplit(
            user_id=uid,
            history=hist_episodes,
            val=[],
            test=eval_by_user[uid],
        )

    stats = {
        "num_android_intent_users": len(per_user_splits),
        "verified_history_steps": verified_hist_steps,
        "verified_eval_steps": verified_eval_steps,
        "unique_verified_images": len(size_cache),
        "actionless_history_episodes_skipped": actionless_hist_episodes,
        "upstream_missing_step_imgs_skipped": upstream_missing_step_imgs,
    }
    return per_user_splits, stats


def select_gate_15_representative_users(
    bundle: BenchmarkSplitBundle,
    min_history_episodes: int = 150,
    target_count: int = 15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically select 15 representative held-out test users with `>= 150` history episodes
    so every selected user supports full subsampling across `10 / 25 / 50 / 100 / 150+` history-length
    buckets for Figure 2 (`reports/motivation_fig.png`).
    """
    candidates: list[dict[str, Any]] = []
    for uid in bundle.heldout_personal_users:
        usplit = bundle.per_user_splits[uid]
        hist_n = len(usplit.history)
        test_n = len(usplit.test)
        test_steps = sum(e.num_steps for e in usplit.test)
        intent_classes = sorted({e.intent_class or "" for e in usplit.test if e.intent_class})
        candidates.append(
            {
                "user_id": uid,
                "history_episodes": hist_n,
                "history_steps": sum(e.num_steps for e in usplit.history),
                "test_episodes": test_n,
                "test_steps": test_steps,
                "num_intent_classes": len(intent_classes),
                "intent_classes": intent_classes,
            }
        )

    rich = [c for c in candidates if c["history_episodes"] >= min_history_episodes and c["test_episodes"] >= 1]
    fallback = [c for c in candidates if c not in rich and c["test_episodes"] >= 1]

    # Sort deterministically by (test_episodes desc, num_intent_classes desc, history_episodes desc, user_id)
    # and stratify evenly across history-length quantiles when len(rich) > target_count
    rich.sort(
        key=lambda c: (
            c["history_episodes"],
            c["test_episodes"],
            int(c["user_id"]) if str(c["user_id"]).isdigit() else 0,
        )
    )
    if len(rich) >= target_count:
        # Even quantile spacing across the >=150-history held-out users (covers ~150 up to ~400+ episodes!)
        chosen = []
        used_idx: set[int] = set()
        for k in range(target_count):
            idx = int(round(k * (len(rich) - 1) / max(1, target_count - 1)))
            while idx in used_idx and idx + 1 < len(rich):
                idx += 1
            used_idx.add(idx)
            chosen.append(rich[idx])
    else:
        rng = random.Random(seed)
        fallback_copy = list(fallback)
        rng.shuffle(fallback_copy)
        fallback_copy.sort(key=lambda c: -c["history_episodes"])
        chosen = rich + fallback_copy[: max(0, target_count - len(rich))]

    chosen.sort(key=lambda c: int(c["user_id"]) if str(c["user_id"]).isdigit() else c["user_id"])
    return chosen


def materialize_split_bundles(
    personal_align_root: str | Path,
    fingertip_root: str | Path,
    output_root: str | Path,
    c1_train_user_ratio: float = 0.70,
    smoke_history_episodes: int = 10,
    verify_screenshots: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Materialize both `gate_v1/` (57 train + 25 test users + `gate_15_users.json`) and
    `smoke_2plus2/` (2 train + 2 test users, 10 history episodes + official test episodes each)
    under `output_root`, running strict zero-leakage and screenshot assertions.
    """
    out_root = Path(output_root)
    per_user_splits, load_stats = load_full_android_intent_corpus_with_history(
        personal_align_root=personal_align_root,
        fingertip_root=fingertip_root,
        verify_screenshots=verify_screenshots,
    )

    c1_users, heldout_users = split_users_for_c1_and_personalization(
        per_user_splits.keys(),
        c1_train_user_ratio=c1_train_user_ratio,
        seed=seed,
    )
    c1_train_eps = [ep for uid in c1_users for ep in per_user_splits[uid].history]
    gate_bundle = BenchmarkSplitBundle(
        benchmark_name="android_intent_gate_v1",
        c1_train_users=c1_users,
        heldout_personal_users=heldout_users,
        per_user_splits=per_user_splits,
        c1_shared_train_episodes=c1_train_eps,
        c1_shared_val_episodes=[],
        seed=seed,
    )
    assert_zero_user_leakage(gate_bundle)

    # --- 1. Materialize `gate_v1/` ---
    gate_dir = out_root / "gate_v1"
    gate_dir.mkdir(parents=True, exist_ok=True)

    c1_steps_count = write_steps_jsonl(
        gate_bundle.c1_shared_train_steps, gate_dir / "c1_shared_train_steps.jsonl"
    )
    _write_episodes_jsonl(
        gate_bundle.c1_shared_train_episodes, gate_dir / "c1_shared_train_episodes.jsonl"
    )

    all25_eval_steps = [st for uid in heldout_users for ep in per_user_splits[uid].test for st in ep.steps]
    write_steps_jsonl(all25_eval_steps, gate_dir / "heldout_eval_steps_all25.jsonl")
    _write_episodes_jsonl(
        [ep for uid in heldout_users for ep in per_user_splits[uid].test],
        gate_dir / "heldout_eval_episodes_all25.jsonl",
    )

    for uid in c1_users + heldout_users:
        u_dir = gate_dir / "per_user" / uid
        usplit = per_user_splits[uid]
        _write_episodes_jsonl(usplit.history, u_dir / "history_episodes.jsonl")
        write_steps_jsonl([s for e in usplit.history for s in e.steps], u_dir / "history_steps.jsonl")
        _write_episodes_jsonl(usplit.test, u_dir / "test_episodes.jsonl")
        write_steps_jsonl([s for e in usplit.test for s in e.steps], u_dir / "test_steps.jsonl")

    gate_15_list = select_gate_15_representative_users(
        gate_bundle, min_history_episodes=150, target_count=15, seed=seed
    )
    gate_15_ids = [item["user_id"] for item in gate_15_list]
    gate_15_eval_steps = [
        st for uid in gate_15_ids for ep in per_user_splits[uid].test for st in ep.steps
    ]
    write_steps_jsonl(gate_15_eval_steps, gate_dir / "heldout_eval_steps_gate15.jsonl")
    _write_episodes_jsonl(
        [ep for uid in gate_15_ids for ep in per_user_splits[uid].test],
        gate_dir / "heldout_eval_episodes_gate15.jsonl",
    )

    gate_15_payload = {
        "benchmark": "android_intent_gate_v1",
        "seed": seed,
        "selection_rule": "15 representative held-out test users with >=150 chronological history episodes spanning full quantile range for history-length buckets [10, 25, 50, 100, 150+]",
        "history_buckets": [10, 25, 50, 100, 150],
        "gate_15_user_ids": gate_15_ids,
        "all_25_heldout_user_ids": heldout_users,
        "users": gate_15_list,
    }
    (gate_dir / "gate_15_users.json").write_text(
        json.dumps(gate_15_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    gate_manifest = {
        "bundle_name": "gate_v1",
        "seed": seed,
        "zero_user_leakage_verified": True,
        "screenshots_100pct_verified": verify_screenshots,
        "c1_train_users_count": len(c1_users),
        "heldout_personal_users_count": len(heldout_users),
        "gate_15_users_count": len(gate_15_ids),
        "c1_train_users": c1_users,
        "heldout_personal_users": heldout_users,
        "gate_15_user_ids": gate_15_ids,
        "c1_shared_train_episodes": len(gate_bundle.c1_shared_train_episodes),
        "c1_shared_train_steps": c1_steps_count,
        "heldout_all25_eval_episodes": sum(len(per_user_splits[u].test) for u in heldout_users),
        "heldout_all25_eval_steps": len(all25_eval_steps),
        "heldout_gate15_eval_episodes": sum(len(per_user_splits[u].test) for u in gate_15_ids),
        "heldout_gate15_eval_steps": len(gate_15_eval_steps),
        **load_stats,
    }
    (gate_dir / "manifest.json").write_text(
        json.dumps(gate_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # --- 2. Materialize `smoke_2plus2/` (2 train + 2 test users, 10 history eps + official test eps each) ---
    eligible_smoke_c1 = [
        u for u in c1_users if len(per_user_splits[u].history) >= smoke_history_episodes
    ]
    eligible_smoke_test = [
        u
        for u in (gate_15_ids if len(gate_15_ids) >= 2 else heldout_users)
        if len(per_user_splits[u].history) >= smoke_history_episodes and len(per_user_splits[u].test) >= 1
    ]
    rng = random.Random(seed)
    smoke_c1_users = sorted(
        rng.sample(eligible_smoke_c1, 2), key=lambda u: int(u) if u.isdigit() else u
    )
    smoke_test_users = sorted(
        rng.sample(eligible_smoke_test, 2), key=lambda u: int(u) if u.isdigit() else u
    )

    smoke_per_user: dict[str, UserChronologicalSplit] = {}
    for uid in smoke_c1_users + smoke_test_users:
        orig = per_user_splits[uid]
        smoke_per_user[uid] = UserChronologicalSplit(
            user_id=uid,
            history=list(orig.history[-smoke_history_episodes:]),
            val=[],
            test=list(orig.test),
        )

    smoke_c1_eps = [ep for uid in smoke_c1_users for ep in smoke_per_user[uid].history]
    smoke_bundle = BenchmarkSplitBundle(
        benchmark_name="android_intent_smoke_2plus2",
        c1_train_users=smoke_c1_users,
        heldout_personal_users=smoke_test_users,
        per_user_splits=smoke_per_user,
        c1_shared_train_episodes=smoke_c1_eps,
        c1_shared_val_episodes=[],
        seed=seed,
    )
    assert_zero_user_leakage(smoke_bundle)

    smoke_dir = out_root / "smoke_2plus2"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_c1_steps_n = write_steps_jsonl(
        smoke_bundle.c1_shared_train_steps, smoke_dir / "c1_shared_train_steps.jsonl"
    )
    _write_episodes_jsonl(smoke_c1_eps, smoke_dir / "c1_shared_train_episodes.jsonl")

    smoke_eval_steps = [
        st for uid in smoke_test_users for ep in smoke_per_user[uid].test for st in ep.steps
    ]
    write_steps_jsonl(smoke_eval_steps, smoke_dir / "heldout_eval_steps.jsonl")
    _write_episodes_jsonl(
        [ep for uid in smoke_test_users for ep in smoke_per_user[uid].test],
        smoke_dir / "heldout_eval_episodes.jsonl",
    )

    for uid in smoke_c1_users + smoke_test_users:
        u_dir = smoke_dir / "per_user" / uid
        usplit = smoke_per_user[uid]
        _write_episodes_jsonl(usplit.history, u_dir / "history_episodes.jsonl")
        write_steps_jsonl([s for e in usplit.history for s in e.steps], u_dir / "history_steps.jsonl")
        _write_episodes_jsonl(usplit.test, u_dir / "test_episodes.jsonl")
        write_steps_jsonl([s for e in usplit.test for s in e.steps], u_dir / "test_steps.jsonl")

    smoke_manifest = {
        "bundle_name": "smoke_2plus2",
        "seed": seed,
        "zero_user_leakage_verified": True,
        "screenshots_100pct_verified": verify_screenshots,
        "c1_train_users": smoke_c1_users,
        "heldout_personal_users": smoke_test_users,
        "history_episodes_per_user": {u: len(smoke_per_user[u].history) for u in smoke_c1_users + smoke_test_users},
        "test_episodes_per_user": {u: len(smoke_per_user[u].test) for u in smoke_c1_users + smoke_test_users},
        "c1_shared_train_episodes": len(smoke_c1_eps),
        "c1_shared_train_steps": smoke_c1_steps_n,
        "heldout_eval_episodes": sum(len(smoke_per_user[u].test) for u in smoke_test_users),
        "heldout_eval_steps": len(smoke_eval_steps),
    }
    (smoke_dir / "manifest.json").write_text(
        json.dumps(smoke_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "gate_v1": gate_manifest,
        "smoke_2plus2": smoke_manifest,
    }


def _read_episodes_jsonl(path: Path) -> list[UnifiedEpisode]:
    if not path.is_file():
        return []
    episodes: list[UnifiedEpisode] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                episodes.append(UnifiedEpisode.from_dict(json.loads(s)))
    return episodes


def _load_raw_80_20_from_gate_v1_dir(
    gate_v1_dir: Path,
    verify_screenshots: bool = True,
) -> tuple[dict[str, UserChronologicalSplit], list[str], dict[str, Any]]:
    manifest = json.loads((gate_v1_dir / "manifest.json").read_text(encoding="utf-8"))
    all_users = sorted(
        [str(u) for u in manifest["c1_train_users"]] + [str(u) for u in manifest["heldout_personal_users"]],
        key=lambda u: int(u) if u.isdigit() else u,
    )
    gate15_ids: list[str] = []
    g15_path = gate_v1_dir / "gate_15_users.json"
    if g15_path.is_file():
        gate15_ids = [str(u) for u in json.loads(g15_path.read_text(encoding="utf-8"))["gate_15_user_ids"]]

    size_cache: dict[str, tuple[int, int]] = {}
    per_user: dict[str, UserChronologicalSplit] = {}
    verified_hist_steps = 0
    verified_eval_steps = 0

    for uid in all_users:
        u_dir = gate_v1_dir / "per_user" / uid
        hist_eps = _read_episodes_jsonl(u_dir / "history_episodes.jsonl")
        test_eps = _read_episodes_jsonl(u_dir / "test_episodes.jsonl")
        if verify_screenshots:
            for ep in hist_eps:
                for st in ep.steps:
                    verify_screenshot_file(st.screenshot, size_cache)
                    verified_hist_steps += 1
            for ep in test_eps:
                for st in ep.steps:
                    verify_screenshot_file(st.screenshot, size_cache)
                    verified_eval_steps += 1
        per_user[uid] = UserChronologicalSplit(user_id=uid, history=hist_eps, val=[], test=test_eps)

    stats = {
        "num_android_intent_users": len(per_user),
        "verified_history_steps": verified_hist_steps,
        "verified_eval_steps": verified_eval_steps,
        "unique_verified_images": len(size_cache),
    }
    return per_user, gate15_ids, stats


def materialize_crossfit_v1_bundle(
    output_root: str | Path,
    personal_align_root: str | Path | None = None,
    fingertip_root: str | Path | None = None,
    source_gate_v1_dir: str | Path | None = None,
    compact_spec_output_path: str | Path | None = None,
    num_folds: int = 3,
    val_ratio_within_history: float = 0.10,
    verify_screenshots: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Materialize Stage-2 `crossfit_v1/` (`S2.1` 3-fold stratified user split + `S2.2` per-user `val` slice).

    Can build either directly from raw `ACL26-PersonalAlign` + `FingerTip-20K` or from an already
    materialized `gate_v1/` directory, verifying zero user/temporal leakage and 100% screenshots.
    """
    out_root = Path(output_root)
    gate_cand = Path(source_gate_v1_dir) if source_gate_v1_dir else (out_root / "gate_v1")

    if gate_cand.is_dir() and (gate_cand / "manifest.json").is_file():
        per_user_80_20, gate15_ids, load_stats = _load_raw_80_20_from_gate_v1_dir(
            gate_cand, verify_screenshots=verify_screenshots
        )
    else:
        if personal_align_root is None or fingertip_root is None:
            raise ValueError(
                "Either source_gate_v1_dir must exist or both personal_align_root and fingertip_root must be set"
            )
        per_user_80_20, load_stats = load_full_android_intent_corpus_with_history(
            personal_align_root=personal_align_root,
            fingertip_root=fingertip_root,
            verify_screenshots=verify_screenshots,
        )
        c1_u, held_u = split_users_for_c1_and_personalization(
            per_user_80_20.keys(), c1_train_user_ratio=0.70, seed=seed
        )
        tmp_gate = BenchmarkSplitBundle(
            benchmark_name="tmp_gate15_lookup",
            c1_train_users=c1_u,
            heldout_personal_users=held_u,
            per_user_splits=per_user_80_20,
            c1_shared_train_episodes=[ep for u in c1_u for ep in per_user_80_20[u].history],
            c1_shared_val_episodes=[],
            seed=seed,
        )
        gate15_ids = [
            item["user_id"]
            for item in select_gate_15_representative_users(
                tmp_gate, min_history_episodes=150, target_count=15, seed=seed
            )
        ]

    crossfit = build_crossfit_v1_splits(
        per_user_80_20=per_user_80_20,
        gate15_users=gate15_ids,
        num_folds=num_folds,
        val_ratio_within_history=val_ratio_within_history,
        seed=seed,
        split_name="crossfit_v1",
    )
    assert_zero_crossfit_leakage(crossfit, expected_num_users=len(per_user_80_20))

    compact_spec = crossfit.to_compact_spec_dict()
    assert_zero_crossfit_leakage(compact_spec, expected_num_users=len(per_user_80_20))

    cf_dir = out_root / "crossfit_v1"
    cf_dir.mkdir(parents=True, exist_ok=True)
    spec_json_str = json.dumps(compact_spec, ensure_ascii=False, indent=2) + "\n"
    (cf_dir / "crossfit_v1.json").write_text(spec_json_str, encoding="utf-8")

    if compact_spec_output_path is not None:
        cp = Path(compact_spec_output_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(spec_json_str, encoding="utf-8")

    # Materialize per-user `train_hist`, `val`, `test` (plus `history_*` alias = `train_hist_*` for safety)
    for uid in crossfit.all_users:
        u_dir = cf_dir / "per_user" / uid
        usplit = crossfit.per_user_splits[uid]
        th_steps = [s for e in usplit.train_hist for s in e.steps]
        va_steps = [s for e in usplit.val for s in e.steps]
        te_steps = [s for e in usplit.test for s in e.steps]

        _write_episodes_jsonl(usplit.train_hist, u_dir / "train_hist_episodes.jsonl")
        write_steps_jsonl(th_steps, u_dir / "train_hist_steps.jsonl")
        # Keep `history_episodes.jsonl` == `train_hist_episodes.jsonl` so legacy loaders never leak `val`!
        _write_episodes_jsonl(usplit.train_hist, u_dir / "history_episodes.jsonl")
        write_steps_jsonl(th_steps, u_dir / "history_steps.jsonl")

        _write_episodes_jsonl(usplit.val, u_dir / "val_episodes.jsonl")
        write_steps_jsonl(va_steps, u_dir / "val_steps.jsonl")

        _write_episodes_jsonl(usplit.test, u_dir / "test_episodes.jsonl")
        write_steps_jsonl(te_steps, u_dir / "test_steps.jsonl")

        _write_episodes_jsonl(
            usplit.train_hist + usplit.val, u_dir / "full_history_80pct_episodes.jsonl"
        )

    u2f = crossfit.user_to_fold()
    gate15_entries = [
        {
            "user_id": uid,
            "assigned_fold": u2f[uid],
            "train_hist_episodes": len(crossfit.per_user_splits[uid].train_hist),
            "val_episodes": len(crossfit.per_user_splits[uid].val),
            "test_episodes": len(crossfit.per_user_splits[uid].test),
        }
        for uid in crossfit.gate15_users
    ]
    (cf_dir / "gate_15_users.json").write_text(
        json.dumps(
            {
                "benchmark": "android_intent_crossfit_v1",
                "seed": seed,
                "gate_15_user_ids": crossfit.gate15_users,
                "users": gate15_entries,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Materialize per-fold directories (`folds/fold{0,1,2}/`) compatible with `load_materialized_split_dir`
    fold_manifests: list[dict[str, Any]] = []
    for fspec in crossfit.folds:
        fbundle = crossfit.get_fold_bundle(fspec.fold_idx)
        fdir = cf_dir / "folds" / fspec.fold_name
        fdir.mkdir(parents=True, exist_ok=True)

        link_path = fdir / "per_user"
        if link_path.is_symlink() or link_path.exists():
            if link_path.is_symlink():
                link_path.unlink()
        if not link_path.exists():
            link_path.symlink_to(Path("../../per_user"))

        c1_train_steps_n = write_steps_jsonl(
            fbundle.c1_shared_train_steps, fdir / "c1_shared_train_steps.jsonl"
        )
        _write_episodes_jsonl(
            fbundle.c1_shared_train_episodes, fdir / "c1_shared_train_episodes.jsonl"
        )
        c1_val_steps = [s for e in fbundle.c1_shared_val_episodes for s in e.steps]
        write_steps_jsonl(c1_val_steps, fdir / "c1_shared_val_steps.jsonl")
        _write_episodes_jsonl(
            fbundle.c1_shared_val_episodes, fdir / "c1_shared_val_episodes.jsonl"
        )

        eval_val_eps = [ep for uid in fspec.eval_users for ep in crossfit.per_user_splits[uid].val]
        eval_val_steps = [s for e in eval_val_eps for s in e.steps]
        _write_episodes_jsonl(eval_val_eps, fdir / "eval_val_episodes.jsonl")
        write_steps_jsonl(eval_val_steps, fdir / "eval_val_steps.jsonl")

        eval_test_eps = fbundle.heldout_eval_episodes
        eval_test_steps = [s for e in eval_test_eps for s in e.steps]
        _write_episodes_jsonl(eval_test_eps, fdir / "heldout_eval_episodes.jsonl")
        write_steps_jsonl(eval_test_steps, fdir / "heldout_eval_steps.jsonl")

        (fdir / "gate_15_users.json").write_text(
            json.dumps(
                {
                    "benchmark": f"android_intent_crossfit_v1_{fspec.fold_name}",
                    "fold_idx": fspec.fold_idx,
                    "gate_15_user_ids": fspec.eval_gate15_users,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        f_manifest = {
            "bundle_name": f"crossfit_v1_{fspec.fold_name}",
            "split_name": "crossfit_v1",
            "fold_idx": fspec.fold_idx,
            "fold_name": fspec.fold_name,
            "seed": seed,
            "zero_user_leakage_verified": True,
            "screenshots_100pct_verified": verify_screenshots,
            "c1_train_users_count": len(fspec.c1_train_users),
            "heldout_personal_users_count": len(fspec.eval_users),
            "c1_train_users": fspec.c1_train_users,
            "heldout_personal_users": fspec.eval_users,
            "eval_users": fspec.eval_users,
            "eval_gate15_users": fspec.eval_gate15_users,
            "eval_non_gate15_users": fspec.eval_non_gate15_users,
            "c1_shared_train_episodes": len(fbundle.c1_shared_train_episodes),
            "c1_shared_train_steps": c1_train_steps_n,
            "c1_shared_val_episodes": len(fbundle.c1_shared_val_episodes),
            "c1_shared_val_steps": len(c1_val_steps),
            "eval_val_episodes": len(eval_val_eps),
            "eval_val_steps": len(eval_val_steps),
            "heldout_eval_episodes": len(eval_test_eps),
            "heldout_eval_steps": len(eval_test_steps),
        }
        (fdir / "manifest.json").write_text(
            json.dumps(f_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        fold_manifests.append(f_manifest)

    top_manifest = {
        "bundle_name": "crossfit_v1",
        "seed": seed,
        "num_folds": num_folds,
        "val_ratio_within_history": val_ratio_within_history,
        "zero_user_leakage_verified": True,
        "zero_temporal_leakage_verified": True,
        "screenshots_100pct_verified": verify_screenshots,
        "num_users": len(crossfit.all_users),
        "all_users": crossfit.all_users,
        "gate15_users": crossfit.gate15_users,
        "totals": compact_spec["totals"],
        "folds": fold_manifests,
        **load_stats,
    }
    (cf_dir / "manifest.json").write_text(
        json.dumps(top_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return top_manifest


def load_materialized_crossfit_dir(crossfit_dir: str | Path) -> CrossFitSplitBundle:
    """Load a materialized `crossfit_v1/` directory from disk and enforce all zero-leakage assertions."""
    cdir = Path(crossfit_dir)
    spec = json.loads((cdir / "crossfit_v1.json").read_text(encoding="utf-8"))
    all_users = [str(u) for u in spec["all_users"]]
    per_user: dict[str, UserChronologicalSplit] = {}
    for uid in all_users:
        u_dir = cdir / "per_user" / uid
        th = _read_episodes_jsonl(u_dir / "train_hist_episodes.jsonl")
        va = _read_episodes_jsonl(u_dir / "val_episodes.jsonl")
        te = _read_episodes_jsonl(u_dir / "test_episodes.jsonl")
        per_user[uid] = UserChronologicalSplit(user_id=uid, history=th, val=va, test=te)

    bundle = CrossFitSplitBundle(
        split_name=str(spec.get("split_name", "crossfit_v1")),
        seed=int(spec.get("seed", 42)),
        num_folds=int(spec.get("num_folds", 3)),
        val_ratio_within_history=float(spec.get("val_ratio_within_history", 0.10)),
        all_users=all_users,
        gate15_users=[str(u) for u in spec.get("gate15_users", [])],
        folds=[CrossFitFoldSpec.from_dict(f) for f in spec["folds"]],
        per_user_splits=per_user,
    )
    assert_zero_crossfit_leakage(bundle, expected_num_users=len(all_users))
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize leak-free, screenshot-verified gate_v1, smoke_2plus2, and/or crossfit_v1 split bundles."
    )
    parser.add_argument(
        "--mode",
        choices=("gate_and_smoke", "crossfit_v1", "all"),
        default="gate_and_smoke",
    )
    parser.add_argument(
        "--personal-align-root",
        type=Path,
        default=Path("data/repos/ACL26-PersonalAlign"),
    )
    parser.add_argument(
        "--fingertip-root",
        type=Path,
        default=Path("data/repos/ACL26-PersonalAlign/data/Fingertip"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/datasets/splits"),
    )
    parser.add_argument("--source-gate-v1-dir", type=Path, default=None)
    parser.add_argument("--compact-spec-output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-history-episodes", type=int, default=10)
    args = parser.parse_args()

    report: dict[str, Any] = {}
    if args.mode in ("gate_and_smoke", "all"):
        report.update(
            materialize_split_bundles(
                personal_align_root=args.personal_align_root,
                fingertip_root=args.fingertip_root,
                output_root=args.output_root,
                smoke_history_episodes=args.smoke_history_episodes,
                verify_screenshots=True,
                seed=args.seed,
            )
        )
    if args.mode in ("crossfit_v1", "all"):
        report["crossfit_v1"] = materialize_crossfit_v1_bundle(
            output_root=args.output_root,
            personal_align_root=args.personal_align_root,
            fingertip_root=args.fingertip_root,
            source_gate_v1_dir=args.source_gate_v1_dir,
            compact_spec_output_path=args.compact_spec_output,
            verify_screenshots=True,
            seed=args.seed,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
