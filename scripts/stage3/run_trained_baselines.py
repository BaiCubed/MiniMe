#!/usr/bin/env python3
"""Trained published baselines per fold: TIPO and IFRAgent on Qwen3-VL-4B.

  TIPO (arXiv:2604.11259): FingerTip-orig raw-instruction SFT backbone (`ft_orig/fold<k>`) + trajectory DPO
    LoRA (TIPOTrainer defaults) on the fold's C1-train users; inference = persona summary from the eval
    user's train_hist + DPO LoRA, JSON prompt + constrained decoding (the format it is trained on).
  IFRAgent (arXiv:2508.08645): 4B LoRA query rewriter (IFRQueryRewriterTrainer defaults) trained on the
    fold's C1-train users; inference = rewriter (habit repository from the eval user's train_hist) +
    SOP / habit retrieval, plain Qwen3-VL-4B policy in the Qwen format_fewshot protocol of the other
    Qwen baselines.
Training data, as for the FingerTip-orig baseline: the <=35 most recent train_hist episodes of each
C1-train user of the fold (raw instructions). Eval users never enter training.
Writes <output_dir>/eval_logs/by_fold/fold<k>/<method>_4b_steps.jsonl and trains into
<checkpoints_dir>/<method>/fold<k>/ (skipped when present).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minime.agent.base import VLLMMultiLoRABackend  # noqa: E402
from minime.ask.router import OkapiBM25Index  # noqa: E402
from minime.baselines.stage3_published import (  # noqa: E402
    IFR_REWRITER_SYSTEM_PROMPT,
    IFRAgent,
    IFRQueryRewriterTrainer,
    TIPOAgent,
    TIPODPOConfig,
    TIPOTrainer,
    _bm25_top_indices,
    build_tipo_persona_summary,
)
from minime.data.loaders import load_user_profiles_csv  # noqa: E402
from minime.eval import evaluate_agent_on_episodes  # noqa: E402
from minime.train.c1_shared_lora import verify_zero_user_leakage  # noqa: E402
from scripts.pipeline.common import load_relabeled_episodes  # noqa: E402
from scripts.pipeline.run_gate_pilot import _is_completed_step_jsonl  # noqa: E402
from scripts.pipeline.run_s3_full82_train import _load_user_train_hist_and_val  # noqa: E402
from scripts.pipeline.run_s4_s5_g1_eval import (  # noqa: E402
    _build_arg_parser,
    _load_crossfit_spec,
    _load_eval_episodes_for_users,
    _load_train_hist_memory_for_users,
    _user_sort_key,
    enforce_preregistration_gate,
)

BASE_4B = "Qwen/Qwen3-VL-4B-Instruct"


def _train_episodes(cf_dir: Path, relabel_dir: Path, spec: dict, users: list[str]) -> list:
    eps = []
    for uid in users:
        _, _, th_ids, _, _ = _load_user_train_hist_and_val(cf_dir, spec, uid)
        reps = [r for r in load_relabeled_episodes(relabel_dir / "users" / f"{uid}.json") if r.episode_id in th_ids]
        reps = [r for r in reps if (r.raw_instruction or "").strip()]
        reps.sort(key=lambda r: (float(r.timestamp), str(r.episode_id)))
        eps.extend(reps[-35:])
    return eps


def _backend(args, model: str, reg: dict[str, str], rank: int, smart_resize: bool) -> Any:
    return VLLMMultiLoRABackend(
        model_name_or_path=model, enable_lora=bool(reg), max_lora_rank=rank, max_loras=2,
        gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len,
        guided_backend="xgrammar", guided_mode="json", lora_path_registry=reg,
        use_official_smart_resize=smart_resize,
    )


def main() -> int:
    p = _build_arg_parser()
    p.add_argument("--method", choices=["tipo", "ifr"], required=True)
    p.add_argument("--train-only", action="store_true")
    args = p.parse_args()
    if args.split == "test":
        enforce_preregistration_gate(args.split, args.preregistration_path)
    k = int(args.fold)  # --fold comes from the shared parser
    spec = _load_crossfit_spec(args)
    fspec = next(f for f in spec["folds"] if int(f["fold_idx"]) == k)
    c1_users = [str(u) for u in fspec["c1_train_users"]]
    eval_users = sorted([str(u) for u in fspec["eval_users"]], key=_user_sort_key)
    verify_zero_user_leakage(c1_users, eval_users)
    cf_dir, relabel_dir, ck = Path(args.crossfit_dir), Path(args.relabel_dir), Path(args.checkpoints_dir)
    out = ck / args.method / f"fold{k}"
    out.mkdir(parents=True, exist_ok=True)

    # ---- training (once per fold) ----
    summ = out / "train_summary.json"
    if not summ.is_file():
        eps = _train_episodes(cf_dir, relabel_dir, spec, c1_users)
        verify_zero_user_leakage([e.user_id for e in eps], eval_users)
        if args.method == "tipo":
            sft = ck / "ft_orig" / f"fold{k}" / "ft_merged_backbone"
            if not (sft / "config.json").is_file():
                raise FileNotFoundError(sft)
            s = TIPOTrainer(TIPODPOConfig(sft_merged_backbone=str(sft), seed=42 + k)).train_dpo_gpu(
                eps, out, eval_user_ids=eval_users)
        else:
            s = IFRQueryRewriterTrainer(backbone_model=BASE_4B, seed=42 + k).train_rewriter_gpu(
                eps, out, eval_user_ids=eval_users)
        s.update({"fold_idx": k, "num_train_users": len(c1_users), "num_episodes": len(eps)})
        summ.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.train_only:
        return 0

    # ---- evaluation ----
    eval_eps = _load_eval_episodes_for_users(cf_dir, relabel_dir, spec, eval_users, args.split)
    rel_th, hist_recs, _, hist_lens = _load_train_hist_memory_for_users(cf_dir, relabel_dir, spec, eval_users)
    logs = Path(args.output_dir) / "eval_logs" / "by_fold" / f"fold{k}"
    logs.mkdir(parents=True, exist_ok=True)
    step_log = logs / f"{args.method}_4b_steps.jsonl"
    if _is_completed_step_jsonl(step_log, eval_eps) is not None:
        return 0
    profiles: dict[str, Any] = {}
    if args.personal_align_root:
        csv = Path(args.personal_align_root) / "samples" / "user_profile.csv"
        if csv.is_file():
            profiles = load_user_profiles_csv(csv)

    if args.method == "tipo":
        ad = out / "tipo_lora_adapter"
        be = _backend(args, str(ck / "ft_orig" / f"fold{k}" / "ft_merged_backbone"), {"tipo_lora": str(ad)}, 32, False)
        personas = {u: build_tipo_persona_summary(u, rel_th[u], demographic_profile=profiles.get(u)) for u in eval_users}
        ag: Any = TIPOAgent(backbone_name=BASE_4B, backend=be, user_personas=personas, lora_adapter_id="tipo_lora")
        ag.agent_name = "TIPO (Qwen3-VL-4B)"
    else:
        ad = out / "ifr_rewriter_lora"
        be = _backend(args, BASE_4B, {"ifr_rewriter": str(ad)}, 16, True)
        repo = {u: IFRQueryRewriterTrainer.build_user_habit_repo_entries(rel_th[u]) for u in eval_users}
        bm = {u: OkapiBM25Index(v) for u, v in repo.items() if v}

        def rewriter(uid: str, instruction: str, _top: list[str]) -> str:
            # same prompt layout as the rewriter's training pairs (IFRQueryRewriterTrainer.build_rewriter_sft_pairs)
            ents = repo.get(uid, [])
            hab = [ents[i] for i in _bm25_top_indices(bm[uid], instruction, 5)] if uid in bm else []
            prompt = (f"{IFR_REWRITER_SYSTEM_PROMPT}\nUser Habit Repository:\n"
                      + ("\n".join(f"- {h}" for h in hab) if hab else "- (none)")
                      + f"\nUnderspecified Request: {instruction}\nRewritten Explicit Instruction:")
            r = be.generate(prompt=prompt, lora_adapter_id="ifr_rewriter", constrained_decoding=False, max_tokens=64)
            return r.text.strip().splitlines()[0].strip() if r.text.strip() else instruction

        ag = IFRAgent(backbone_name=BASE_4B, backend=be, rewriter_fn=rewriter, prompt_mode="format_fewshot",
                      constrained_decoding=False, user_profiles=profiles)
        for u in eval_users:
            ag.index_user_repositories(u, hist_recs[u])
        ag.agent_name = "IFRAgent (Qwen3-VL-4B)"
    evaluate_agent_on_episodes(
        agent=ag, eval_episodes=eval_eps, use_ambiguous_instruction=True, user_history_lengths=hist_lens,
        reference_pool_for_fingertip=None, output_jsonl_path=step_log, eval_batch_size=args.eval_batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
