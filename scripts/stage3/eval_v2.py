#!/usr/bin/env python3
"""Stage-3 MiniMe-v2 evaluation for one fold (VALIDATION split by default; test is blocked
unless --preregistration-path points to a valid G2 preregistration and --split test is given).

Writes <output_dir>/eval_logs/by_fold/fold<k>/<variant>_steps.jsonl, same schema as G1 logs.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minime.agent.minime_agent import create_scaled_lora_adapter_view, format_lora_scale_tag  # noqa: E402
from minime.baselines.parametric_agents import MergedLoRAAgent  # noqa: E402
from minime.eval import evaluate_agent_on_episodes  # noqa: E402
from minime.stage3.minime_v2 import AppPriorHead, CueZeroMemAgent, EpisodeCueIndex, HabitCueIndex, MiniMeV2Agent  # noqa: E402
from scripts.pipeline.run_gate_pilot import _is_completed_step_jsonl  # noqa: E402
from scripts.pipeline.run_s4_s5_g1_eval import (  # noqa: E402
    _build_arg_parser,
    _build_backend,
    _load_crossfit_spec,
    _load_eval_episodes_for_users,
    _load_locked_prereg_settings,
    _load_train_hist_memory_for_users,
    _user_sort_key,
    enforce_preregistration_gate,
)

# name -> (use_user_lora, cue kwargs)
VARIANTS: dict[str, tuple[bool, dict[str, Any]]] = {
    "v2_cue3": (True, {"cue_top_k": 3}),
    "v2_cue5": (True, {"cue_top_k": 5}),
    "v2_cue3_freq3": (True, {"cue_top_k": 3, "cue_add_frequent_apps": 3}),
    "v2_cue3_explicit": (True, {"cue_top_k": 3, "cue_use_explicit": True}),
    # Round 3 (test-style dev): more / Chinese-original cue lines
    "v2_cue5": (True, {"cue_top_k": 5, "max_cue_tokens": 192}),
    "v2_cue5_explicit": (True, {"cue_top_k": 5, "cue_use_explicit": True, "max_cue_tokens": 192}),
    "c1_cue3_explicit": (False, {"cue_top_k": 3, "cue_use_explicit": True}),
    # Round 3 (MiniMe-v3): step-0 compact past-episode records (C1+RAG memory format), C3 kept
    "v3_ep5": (True, {"cue_top_k": 0, "_episodes": (5, 0)}),
    "v3_ep3": (True, {"cue_top_k": 0, "_episodes": (3, 0)}),
    "v3_ep5_a4": (True, {"cue_top_k": 0, "_episodes": (5, 4)}),
    "v3_ep5_cue3x": (True, {"cue_top_k": 3, "cue_use_explicit": True, "_episodes": (5, 0)}),
    "c1_ep5": (False, {"cue_top_k": 0, "_episodes": (5, 0)}),
    # MiniMe-v3 ablations (story modules: C2, C1, step-0 episode retrieval, C3 + fallback)
    "v3_ep5_nofb": (True, {"cue_top_k": 0, "_episodes": (5, 0), "_fallback": False}),
    "ftorig_ep5": (False, {"cue_top_k": 0, "_episodes": (5, 0), "_backbone": "ft_orig"}),
    "base_ep5": (False, {"cue_top_k": 0, "_episodes": (5, 0), "_backbone": "base", "_agent": "zeromem"}),
    "v3_ep3_nofb": (True, {"cue_top_k": 0, "_episodes": (3, 0), "_fallback": False}),
    "ftorig_ep3": (False, {"cue_top_k": 0, "_episodes": (3, 0), "_backbone": "ft_orig"}),
    "base_ep3": (False, {"cue_top_k": 0, "_episodes": (3, 0), "_backbone": "base", "_agent": "zeromem"}),
    "c1_ep3": (False, {"cue_top_k": 0, "_episodes": (3, 0)}),
    # ---- Analysis (plans/04_分析实验计划.md; MiniMe-v3 frozen, descriptive only) ----
    # `_episodes` dict: k, act (0 full / n / -1 none), mode (bm25|random|recent),
    # src (own|other|pool), cap (most recent N records), noise (fraction replaced by other users' records)
    # HP1 recall size K
    "v3_k1": (True, {"cue_top_k": 0, "_episodes": {"k": 1}}),
    "v3_k8": (True, {"cue_top_k": 0, "_episodes": {"k": 8}}),
    "v3_k10": (True, {"cue_top_k": 0, "_episodes": {"k": 10}}),
    # HP2 steps that get the recall block (full runs: step>0 prompts change)
    "v3_s2": (True, {"cue_top_k": 0, "_episodes": {"k": 5}, "cue_steps": 2}),
    "v3_s3": (True, {"cue_top_k": 0, "_episodes": {"k": 5}, "cue_steps": 3}),
    "v3_sall": (True, {"cue_top_k": 0, "_episodes": {"k": 5}, "cue_steps": 1000}),
    # HP3 actions kept per record
    "v3_a0": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "act": -1}}),
    "v3_a2": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "act": 2}}),
    # HP4 fixed C3 scale for every user (full run)
    "v3_scale05": (True, {"cue_top_k": 0, "_episodes": {"k": 5}, "_scale": 0.5}),
    # HP5 history budget: recall pool = user's most recent N train_hist episodes
    "v3_n5": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "cap": 5}}),
    "v3_n10": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "cap": 10}}),
    "v3_n20": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "cap": 20}}),
    "v3_n40": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "cap": 40}}),
    # P1 whose history: another user's (cyclic shift, fold-internal) / pooled other users
    "v3_other": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "src": "other"}}),
    "v3_pool": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "src": "pool"}}),
    # P2 selection rule within the user's own history
    "v3_random": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "mode": "random"}}),
    "v3_recent": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "mode": "recent"}}),
    # P3 another user's C3 adapter (scale 1.0; compare with v3_ep5_nofb), full run
    "v3_shufc3": (True, {"cue_top_k": 0, "_episodes": {"k": 5}, "_prefix": "shuf", "_fallback": False}),
    # P4 noisy history
    "v3_noise25": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "noise": 0.25}}),
    "v3_noise50": (True, {"cue_top_k": 0, "_episodes": {"k": 5, "noise": 0.5}}),
    # Val fallback selection for retrained C3 (train_c3_variant.py; run with --split val on its shadow root)
    "plain_s00": (False, {"cue_top_k": 0}),
    "plain_s05": (True, {"cue_top_k": 0, "_scale": 0.5}),
    "plain_s10": (True, {"cue_top_k": 0, "_fallback": False}),
    "v2_cue3_allsteps": (True, {"cue_top_k": 3, "cue_steps": 999}),
    "c1_cue3": (False, {"cue_top_k": 3}),
    "v2_cue3_head2": (True, {"cue_top_k": 3, "head_in_cue": 2}),
    "v2_head3": (True, {"cue_top_k": 0, "head_in_cue": 3}),
    "v2_cue3_force90": (True, {"cue_top_k": 3, "force_app_threshold": 0.9}),
    "v2_cue3_force70": (True, {"cue_top_k": 3, "force_app_threshold": 0.7}),
    # Round 2: cue-aware C3 (`cue_v1` adapters); `_nofb` = no per-user fallback (scale 1.0)
    "v2c_cue3_nofb": (True, {"cue_top_k": 3, "_prefix": "cue_v1", "_fallback": False}),
    "v2c_cue5_nofb": (True, {"cue_top_k": 5, "_prefix": "cue_v1", "_fallback": False}),
    # Round 2b (D3): app-diverse cue (best past request per distinct app from the top-10 BM25 hits)
    "v2_div3": (True, {"cue_top_k": 3, "cue_diverse_pool": 10}),
    "v2_div4": (True, {"cue_top_k": 4, "cue_diverse_pool": 10}),
    "c1_div3": (False, {"cue_top_k": 3, "cue_diverse_pool": 10}),
    "v2c_div3_nofb": (True, {"cue_top_k": 3, "cue_diverse_pool": 10, "_prefix": "cue_v1", "_fallback": False}),
    # ---- Ablations of the story modules (final cue = app-diverse D3) ----
    # A1 - habit cue                 : v2_nocue (per-user LoRA + fallback, no cue)
    # A2 - per-user LoRA (C3)        : c1_div3
    # A3 - val fallback              : v2_div3_nofb
    # A4 - C2 hindsight relabel      : ftorig_div3 (FingerTip raw-instruction global LoRA + cue)
    # A5 - C1 shared intent LoRA     : base_div3 (plain backbone + cue)
    # A6 cue design                  : v2_cue3 (plain top-k cue), v2_div3_allsteps (cue at every step)
    "v2_nocue": (True, {"cue_top_k": 0}),
    "v2_div3_nofb": (True, {"cue_top_k": 3, "cue_diverse_pool": 10, "_fallback": False}),
    "v2_div3_allsteps": (True, {"cue_top_k": 3, "cue_diverse_pool": 10, "cue_steps": 999}),
    "v2_cue3_nofb": (True, {"cue_top_k": 3, "_fallback": False}),
    "v2_div4_nofb": (True, {"cue_top_k": 4, "cue_diverse_pool": 10, "_fallback": False}),
    "v2_div4_allsteps": (True, {"cue_top_k": 4, "cue_diverse_pool": 10, "cue_steps": 999}),
    "ftorig_div3": (False, {"cue_top_k": 3, "cue_diverse_pool": 10, "_backbone": "ft_orig"}),
    "base_div3": (False, {"cue_top_k": 3, "cue_diverse_pool": 10, "_backbone": "base"}),
    # cue3 counterparts (final MiniMe-v2 = v2_cue3). base_* use the backbone's native few-shot prompt.
    "ftorig_cue3": (False, {"cue_top_k": 3, "_backbone": "ft_orig"}),
    "base_cue3": (False, {"cue_top_k": 3, "_backbone": "base", "_agent": "zeromem"}),
    "base_zeroshot": (False, {"cue_top_k": 0, "_backbone": "base", "_agent": "zeromem"}),
}
# Published FingerTip-20K global LoRA trained on raw instructions (scripts/stage3/train_ft_orig.py)
FT_ORIG = "fingertip_orig_4b"


def _build_episode_index(cfg, eval_users, hist_recs):
    """Recall index for `_episodes` (tuple (k, act) or analysis dict; see VARIANTS)."""
    if isinstance(cfg, tuple):
        cfg = {"k": cfg[0], "act": cfg[1]}
    k = int(cfg.get("k", 5))
    idx = EpisodeCueIndex(max_actions=int(cfg.get("act", 0)), mode=str(cfg.get("mode", "bm25")))
    src, cap, noise = cfg.get("src", "own"), cfg.get("cap"), float(cfg.get("noise", 0.0))
    users = list(eval_users)
    for i, uid in enumerate(users):
        if src == "own":
            recs = list(hist_recs[uid])
        elif src == "other":
            recs = list(hist_recs[users[(i + 1) % len(users)]])
        elif src == "pool":
            recs = [r for u in users if u != uid for r in hist_recs[u]]
        else:
            raise ValueError(f"unknown src {src}")
        if cap:
            recs = recs[-int(cap):]  # records are sorted by timestamp
        if noise > 0 and recs:
            import random as _random

            rng = _random.Random(f"noise\x00{uid}\x00{noise}")
            others = [r for u in users if u != uid for r in hist_recs[u]]
            n = int(round(noise * len(recs)))
            for j in rng.sample(range(len(recs)), n):
                recs[j] = rng.choice(others)
        idx.index_user(uid, recs)
    return idx, k


def main() -> int:
    p = _build_arg_parser()
    p.add_argument("--variants", type=str, required=True)
    p.add_argument("--step0-only", action="store_true",
                   help="evaluate only step 0 (log <v>_s0_steps.jsonl); for step-0-only variants, splice with the "
                        "full v3_ep5 log via splice_logs.py (exact under teacher forcing)")
    args = p.parse_args()
    if args.split == "test":
        enforce_preregistration_gate(args.split, args.preregistration_path)
    fold_idx = int(args.fold)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in VARIANTS and v != FT_ORIG:
            raise ValueError(f"unknown variant {v}")

    cf_dir = Path(args.crossfit_dir)
    relabel_dir = Path(args.relabel_dir)
    ckpts_dir = Path(args.checkpoints_dir)
    out_dir = Path(args.output_dir)
    spec = _load_crossfit_spec(args)
    fspec = next(f for f in spec["folds"] if int(f["fold_idx"]) == fold_idx)
    eval_users = sorted([str(u) for u in fspec["eval_users"]], key=_user_sort_key)

    _load_locked_prereg_settings(args)  # validates the locked Stage-2 config file

    eval_eps = _load_eval_episodes_for_users(cf_dir, relabel_dir, spec, eval_users, args.split)
    if args.step0_only:
        eval_eps = [dataclasses.replace(ep, steps=[s for s in ep.steps if int(s.step_idx) == 0]) for ep in eval_eps]
    rel_th, _hist_recs, fact_stores, hist_lens = _load_train_hist_memory_for_users(
        cf_dir, relabel_dir, spec, eval_users
    )

    habit = HabitCueIndex()
    head = AppPriorHead()
    for uid in eval_users:
        habit.index_user(uid, rel_th[uid])
        head.fit_user(uid, rel_th[uid])

    merged_backbone = str(ckpts_dir / "c1" / f"fold{fold_idx}" / "c1_merged_backbone")
    fold_c3_dir = ckpts_dir / "c3" / f"fold{fold_idx}"
    s05 = format_lora_scale_tag(0.5)
    fb_path = fold_c3_dir / "val_fallback_scales.json"
    main_scales: dict[str, float] = {}
    if fb_path.is_file():
        scales_raw = json.loads(fb_path.read_text(encoding="utf-8"))
        main_scales = {str(k): float(v) for k, v in scales_raw["variants"]["main_locked"]["user_lora_scales"].items()}


    lora_registry: dict[str, str] = {}
    for uid in eval_users:
        cue_dir = fold_c3_dir / "cue_v1" / f"user_lora_{uid}"
        if (cue_dir / "adapter_config.json").is_file():
            lora_registry[f"cue_v1::{uid}"] = str(cue_dir)
    for uid in eval_users:
        src = fold_c3_dir / "main_locked" / f"user_lora_{uid}"
        dst = fold_c3_dir / f"main_locked_{s05}" / f"user_lora_{uid}"
        if not (src / "adapter_config.json").is_file():
            continue  # main_locked adapters absent on this server (only cue_v1 / ft_orig variants usable)
        if not (dst / "adapter_config.json").is_file():
            create_scaled_lora_adapter_view(src, dst, scale=0.5)
        lora_registry[f"main_locked::{uid}"] = str(src)
        lora_registry[f"main_locked_{s05}::{uid}"] = str(dst)
    # P3: each eval user gets the next user's (cyclic, fold-internal) main_locked adapter
    for i, uid in enumerate(eval_users):
        donor = eval_users[(i + 1) % len(eval_users)]
        if f"main_locked::{donor}" in lora_registry:
            lora_registry[f"shuf::{uid}"] = lora_registry[f"main_locked::{donor}"]

    logs_dir = out_dir / "eval_logs" / "by_fold" / f"fold{fold_idx}"
    logs_dir.mkdir(parents=True, exist_ok=True)
    if FT_ORIG in variants:
        if len(variants) > 1:
            raise ValueError(f"run {FT_ORIG} alone (it needs its own vLLM backend)")
        variants = []
        step_log = logs_dir / f"{FT_ORIG}_steps.jsonl"
        if _is_completed_step_jsonl(step_log, eval_eps) is None:
            ft_be = _build_backend(
                args, model_path=str(ckpts_dir / "ft_orig" / f"fold{fold_idx}" / "ft_merged_backbone"),
                enable_lora=False, lora_registry={}, use_official_smart_resize=False,
            )
            ag_ft = MergedLoRAAgent(backbone_name=args.backbone, backend=ft_be, shared_adapter_id=None)
            ag_ft.agent_name = "FingerTip Global LoRA (4B, Raw Inst)"
            evaluate_agent_on_episodes(
                agent=ag_ft, eval_episodes=eval_eps, use_ambiguous_instruction=True,
                user_history_lengths=hist_lens, reference_pool_for_fingertip=None,
                output_jsonl_path=step_log, eval_batch_size=args.eval_batch_size,
            )
    bbs = {VARIANTS[v][1].get("_backbone", "c1") for v in variants}
    if len(bbs) > 1:
        raise ValueError(f"variants need different backbones {bbs}; run them in separate invocations")
    bb = bbs.pop() if bbs else "c1"
    if bb == "ft_orig":
        merged_backbone = str(ckpts_dir / "ft_orig" / f"fold{fold_idx}" / "ft_merged_backbone")
    elif bb == "base":
        merged_backbone = args.backbone
    be = None
    for v in variants:
        step_log = logs_dir / (f"{v}_s0_steps.jsonl" if args.step0_only else f"{v}_steps.jsonl")
        if _is_completed_step_jsonl(step_log, eval_eps) is not None:
            continue
        if be is None:
            be = _build_backend(
                args, model_path=merged_backbone, enable_lora=(bb == "c1"),
                lora_registry=lora_registry if bb == "c1" else {},
                use_official_smart_resize=(bb == "base"),  # plain backbone: same resize as base-method lanes
            )
        use_lora, cue_kw = VARIANTS[v]
        cue_kw = dict(cue_kw)
        cue_kw.pop("_backbone", None)
        agent_kind = cue_kw.pop("_agent", "v2")
        ep_cfg = cue_kw.pop("_episodes", None)
        if ep_cfg is not None:
            ep_idx, k = _build_episode_index(ep_cfg, eval_users, _hist_recs)
            cue_kw["episode_index"] = ep_idx
            cue_kw["episode_top_k"] = k
        if agent_kind == "zeromem":
            ag = CueZeroMemAgent(
                backbone_name=args.backbone, backend=be, constrained_decoding=False,
                prompt_mode="format_fewshot", habit_index=habit, **cue_kw,
            )
            ag.agent_name = v
            evaluate_agent_on_episodes(
                agent=ag, eval_episodes=eval_eps, use_ambiguous_instruction=True,
                user_history_lengths=hist_lens, reference_pool_for_fingertip=None,
                output_jsonl_path=step_log, eval_batch_size=args.eval_batch_size,
            )
            continue
        prefix = cue_kw.pop("_prefix", "main_locked")
        use_fb = cue_kw.pop("_fallback", True) and use_lora
        fixed_scale = cue_kw.pop("_scale", None)
        if use_fb and fixed_scale is None and not main_scales:
            raise FileNotFoundError(f"{v}: needs {fb_path}")
        user_scales = main_scales if use_fb else None
        if fixed_scale is not None:
            user_scales = {u: float(fixed_scale) for u in eval_users}
        if prefix != "main_locked":
            missing = [u for u in eval_users if f"{prefix}::{u}" not in lora_registry]
            if missing:
                raise FileNotFoundError(f"{v}: missing {prefix} adapters for users {missing[:5]}...")
        ag = MiniMeV2Agent(
            backbone_name=args.backbone,
            backend=be,
            # C4 fact slots / C5 router are removed from MiniMe-v2 (never triggered in G1 or dev logs).
            router=None,
            fact_stores={},
            max_slot_tokens=0,
            top_k_slots=0,
            per_user_storage_mb=31.68 if use_lora else 0.05,
            use_user_lora=use_lora,
            lora_adapter_prefix=prefix,
            fallback_policy="val_select" if use_fb else "none",
            default_lora_scale=1.0,
            user_lora_scales=user_scales,
            c1_fallback_adapter_id=None,
            allow_ask_short_circuit=False,
            habit_index=habit,
            app_head=head,
            **cue_kw,
        )
        ag.agent_name = v
        evaluate_agent_on_episodes(
            agent=ag,
            eval_episodes=eval_eps,
            use_ambiguous_instruction=True,
            user_history_lengths=hist_lens,
            reference_pool_for_fingertip=None,
            output_jsonl_path=step_log,
            eval_batch_size=args.eval_batch_size,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
