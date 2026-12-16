"""Official `ACL26-PersonalAlign` (`AndroidIntent`) Metric Parity Verifier (`minime.eval.parity`).

Implements S1.1 side-by-side episode-by-episode parity verification between:
  1. Official `ACL26-PersonalAlign/src/eval_execution/utils.py` (`eval_action`, `make_weights`, `compute_CSR`)
     operating on raw pixel-space `personal_execution.json` ground truth `(label, width, height)`
  2. `minime.eval.android_intent` (`eval_step_android_intent`, `make_csr_weights`, `compute_csr_from_outcomes`)
     operating on unified `[0, 1000]` `GUIAction` structs.

Can run either with an imported official `ACL26-PersonalAlign` `utils.py` module (when `--personal-align-root`
is supplied) or against its faithful reference replica for standalone CI/unit testing.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
from difflib import SequenceMatcher
import importlib.util
import io
import json
import math
from pathlib import Path
import re
from typing import Any

from minime.agent.schema import GUIAction
from minime.data.normalizer import denormalize_to_android_intent_str, fast_read_image_size
from minime.eval.android_intent import (
    StepEvalOutcome,
    compute_android_intent_metrics,
    compute_csr_from_outcomes,
    eval_step_android_intent,
    make_csr_weights,
)


def official_reference_eval_action(
    action: str | None,
    label: str,
    width: int,
    height: int,
) -> tuple[int, int]:
    """Exact line-for-line replica of `ACL26-PersonalAlign/src/eval_execution/utils.py:eval_action` (L214-287)."""
    if action is None:
        return 0, 0

    if label == "finished()":
        return (1, 1) if "finished" in action else (0, 0)

    if label in ("press_back()", "press_home()", "wait()"):
        if label == action:
            return 1, 1

    elif label.startswith("open_app"):
        if not action.startswith("open_app"):
            return 0, 0
        label_match = re.search(r"app_name='(.*?)'", label)
        action_match = re.search(r"app_name='(.*?)'", action)
        if not label_match or not action_match:
            return 1, 0
        label_app = label_match.group(1)
        action_app = action_match.group(1)
        return (1, 1) if (label_app in action_app or action_app in label_app) else (1, 0)

    elif label.startswith("scroll"):
        if not action.startswith("scroll"):
            return 0, 0
        label_dir_match = re.search(r"direction='(.*?)'", label)
        direction_label = label_dir_match.group(1) if label_dir_match else None
        action_dir_match = re.search(r"direction='(.*?)'", action)
        direction_action = action_dir_match.group(1) if action_dir_match else None
        return (1, 1) if direction_label == direction_action else (1, 0)

    elif label.startswith("click") or label.startswith("long_click"):
        if not action.startswith("click") and not action.startswith("long_click"):
            return 0, 0
        label_match = re.search(r"\((\d+),\s*(\d+)\)", label)
        action_match = re.search(r"\((\d+),(\d+)\)", action)
        if not label_match or not action_match:
            return 1, 0
        x1, y1 = map(int, label_match.groups())
        x1 = int(x1 / width * 1000)
        y1 = int(y1 / height * 1000)
        x2, y2 = map(int, action_match.groups())
        x2 = int(x2 / width * 1000)
        y2 = int(y2 / height * 1000)
        distance = math.hypot(x1 - x2, y1 - y2)
        return (1, 1) if (distance / 1000.0) < 0.14 else (1, 0)

    elif label.startswith("type"):
        if not action.startswith("type"):
            return 0, 0
        return (1, 1) if SequenceMatcher(None, action, label).ratio() >= 0.70 else (1, 0)

    return 0, 0


def _load_official_utils_module(personal_align_root: Path | None) -> Any | None:
    if personal_align_root is None:
        return None
    utils_py = personal_align_root / "src" / "eval_execution" / "utils.py"
    if not utils_py.is_file():
        return None
    spec = importlib.util.spec_from_file_location("personalalign_official_utils", utils_py)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare_step_jsonl_parity(
    steps_jsonl_path: str | Path,
    personal_align_root: str | Path | None = None,
) -> dict[str, Any]:
    """Compare a step-prediction JSONL file episode-by-episode between official `ACL26-PersonalAlign`
    and `minime.eval.android_intent`.
    """
    jsonl_p = Path(steps_jsonl_path)
    rows = [
        json.loads(line)
        for line in jsonl_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    pa_root = Path(personal_align_root) if personal_align_root else None
    off_mod = _load_official_utils_module(pa_root)
    raw_by_step_id: dict[str, dict[str, Any]] = {}
    wh_cache: dict[str, tuple[int, int]] = {}

    if pa_root is not None and (pa_root / "data/personal_execution/personal_execution.json").is_file():
        raw_pe = json.loads(
            (pa_root / "data/personal_execution/personal_execution.json").read_text(encoding="utf-8")
        )
        raw_by_step_id = {str(x["id"]): x for x in raw_pe}

    official_items: list[dict[str, Any]] = []
    minime_outcomes: list[StepEvalOutcome] = []
    off_outcomes: list[StepEvalOutcome] = []
    step_discrepancies: list[dict[str, Any]] = []
    ep_off_steps: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    ep_mm_steps: dict[str, list[tuple[int, int, int]]] = defaultdict(list)

    for r in rows:
        ep_id = str(r["episode_id"])
        s_idx = int(r["step_idx"])
        uid = str(r["user_id"])
        full_id = f"{ep_id}_{s_idx}"

        pred_act = GUIAction.from_dict(r["pred_action"])
        gt_act = GUIAction.from_dict(r["gt_action"])

        if full_id in raw_by_step_id and pa_root is not None:
            raw_gt = raw_by_step_id[full_id]
            img_rel = str(raw_gt["img_path"])
            if img_rel not in wh_cache:
                wh_cache[img_rel] = fast_read_image_size(
                    pa_root / img_rel.lstrip("./"), default_size=(1000, 1000)
                )
            w, h = wh_cache[img_rel]
            raw_label = str(raw_gt["answer"])
        else:
            w, h = 1000, 1000
            raw_label = denormalize_to_android_intent_str(gt_act, screen_width=w, screen_height=h)

        pred_dsl_px = denormalize_to_android_intent_str(pred_act, screen_width=w, screen_height=h)
        if off_mod is not None:
            off_type, off_sr = off_mod.eval_action(pred_dsl_px, raw_label, w, h)
        else:
            off_type, off_sr = official_reference_eval_action(pred_dsl_px, raw_label, w, h)

        mm_type, mm_sr, mm_dist = eval_step_android_intent(pred_act, gt_act)

        official_items.append(
            {
                "episode_id": full_id,
                "answer": raw_label,
                "output": pred_dsl_px,
                "result": f"Type: {off_type}, SR: {off_sr}",
            }
        )
        off_outcomes.append(
            StepEvalOutcome(
                episode_id=ep_id,
                step_idx=s_idx,
                user_id=uid,
                type_match=int(off_type),
                step_success=int(off_sr),
                pred_action=pred_act,
                gt_action=gt_act,
            )
        )
        minime_outcomes.append(
            StepEvalOutcome(
                episode_id=ep_id,
                step_idx=s_idx,
                user_id=uid,
                type_match=mm_type,
                step_success=mm_sr,
                pred_action=pred_act,
                gt_action=gt_act,
                norm_coord_distance=mm_dist,
            )
        )
        ep_off_steps[ep_id].append((s_idx, int(off_sr), int(off_type)))
        ep_mm_steps[ep_id].append((s_idx, int(mm_sr), int(mm_type)))

        if (int(off_type), int(off_sr)) != (int(mm_type), int(mm_sr)):
            step_discrepancies.append(
                {
                    "step_id": full_id,
                    "screen_wh": [w, h],
                    "raw_label": raw_label,
                    "pred_dsl_px": pred_dsl_px,
                    "gt_action": r["gt_action"],
                    "pred_action": r["pred_action"],
                    "official_type_sr": [int(off_type), int(off_sr)],
                    "minime_type_sr": [int(mm_type), int(mm_sr)],
                    "minime_norm_dist": mm_dist,
                }
            )

    if off_mod is not None and official_items:
        with contextlib.redirect_stdout(io.StringIO()):
            off_csr = float(off_mod.compute_CSR(official_items, mode="exp", alpha=0.6))
    else:
        off_csr = compute_csr_from_outcomes(off_outcomes, mode="exp", alpha=0.6)

    off_summary = compute_android_intent_metrics(off_outcomes, mode="exp", alpha=0.6)
    n_steps = max(1, len(official_items))
    off_ssr = sum(s[1] for steps in ep_off_steps.values() for s in steps) / float(n_steps)
    off_type_acc = sum(s[2] for steps in ep_off_steps.values() for s in steps) / float(n_steps)

    mm_csr = compute_csr_from_outcomes(minime_outcomes, mode="exp", alpha=0.6)
    mm_ssr = sum(o.step_success for o in minime_outcomes) / float(n_steps)
    mm_type_acc = sum(o.type_match for o in minime_outcomes) / float(n_steps)
    mm_summary = compute_android_intent_metrics(minime_outcomes, mode="exp", alpha=0.6)

    episode_discrepancies: list[dict[str, Any]] = []
    for ep_id in sorted(ep_off_steps.keys()):
        o_s = sorted(ep_off_steps[ep_id], key=lambda x: x[0])
        m_s = sorted(ep_mm_steps[ep_id], key=lambda x: x[0])
        L = len(o_s)
        weights = make_csr_weights(L, mode="exp", alpha=0.6)
        c_off = sum(sr * w for (_, sr, _), w in zip(o_s, weights)) / float(L)
        c_mm = sum(sr * w for (_, sr, _), w in zip(m_s, weights)) / float(L)
        if abs(c_off - c_mm) > 1e-12:
            episode_discrepancies.append(
                {
                    "episode_id": ep_id,
                    "length": L,
                    "official_ep_csr": round(c_off, 6),
                    "minime_ep_csr": round(c_mm, 6),
                    "delta": round(c_mm - c_off, 6),
                }
            )

    return {
        "file": jsonl_p.name,
        "used_official_repo_module": off_mod is not None,
        "num_steps": len(rows),
        "num_episodes": len(ep_off_steps),
        "official": {
            "CSR": round(off_csr, 6),
            "SSR": round(off_ssr, 6),
            "TypeAcc": round(off_type_acc, 6),
            "by_user": off_summary["by_user"],
        },
        "minime": {
            "CSR": round(mm_csr, 6),
            "SSR": round(mm_ssr, 6),
            "TypeAcc": round(mm_type_acc, 6),
            "Step0OpenAppRate": mm_summary["Step0OpenAppRate"],
            "Step0AppAcc": mm_summary["Step0AppAcc"],
            "InnerTextTypeSSR": mm_summary["InnerTextTypeSSR"],
            "by_user": mm_summary["by_user"],
        },
        "abs_diff": {
            "CSR": round(abs(mm_csr - off_csr), 8),
            "SSR": round(abs(mm_ssr - off_ssr), 8),
            "TypeAcc": round(abs(mm_type_acc - off_type_acc), 8),
        },
        "num_step_discrepancies": len(step_discrepancies),
        "num_episode_discrepancies": len(episode_discrepancies),
        "step_discrepancies": step_discrepancies,
        "episode_discrepancies": episode_discrepancies,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify episode-by-episode metric parity against official ACL26-PersonalAlign."
    )
    parser.add_argument("--steps-jsonl", type=Path, nargs="+", required=True)
    parser.add_argument("--personal-align-root", type=Path, default=None)
    args = parser.parse_args()

    reports = [
        compare_step_jsonl_parity(p, personal_align_root=args.personal_align_root)
        for p in args.steps_jsonl
    ]
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
