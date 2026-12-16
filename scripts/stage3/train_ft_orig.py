#!/usr/bin/env python3
"""Train the published FingerTip global LoRA baseline per fold (raw `instruction_orig` ONLY).

Identical recipe to our C1 (r=64, alpha=128, lr 1e-4, 300 opt steps, bs 1 x ga 8, <=35 most
recent train_hist episodes per C1-train user), but trained on the users' raw instructions
instead of C2 vague relabels -- i.e. the FingerTip-20K paper's global LoRA.
Output: <checkpoints>/ft_orig/fold<k>/{ft_lora_adapter, ft_merged_backbone, train_summary.json}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minime.baselines.stage3_published import FingerTipOrigTrainer  # noqa: E402
from minime.train.c1_shared_lora import SharedLoRAConfig, merge_lora_adapter_into_backbone, verify_zero_user_leakage  # noqa: E402
from scripts.pipeline.common import load_relabeled_episodes  # noqa: E402
from scripts.pipeline.run_s3_full82_train import _load_user_train_hist_and_val  # noqa: E402
from scripts.pipeline.run_s4_s5_g1_eval import _load_crossfit_spec  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--crossfit-dir", required=True)
    ap.add_argument("--crossfit-json", required=True)
    ap.add_argument("--relabel-dir", required=True)
    ap.add_argument("--checkpoints-dir", required=True)
    ap.add_argument("--backbone", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    spec = _load_crossfit_spec(args)
    fspec = next(f for f in spec["folds"] if int(f["fold_idx"]) == args.fold)
    c1_users = [str(u) for u in fspec["c1_train_users"]]
    eval_users = [str(u) for u in fspec["eval_users"]]
    verify_zero_user_leakage(c1_users, eval_users)

    cf_dir, relabel_dir = Path(args.crossfit_dir), Path(args.relabel_dir)
    eps = []
    for uid in c1_users:
        _, _, th_ids, _, _ = _load_user_train_hist_and_val(cf_dir, spec, uid)
        reps = [r for r in load_relabeled_episodes(relabel_dir / "users" / f"{uid}.json") if r.episode_id in th_ids]
        reps = [r for r in reps if (r.raw_instruction or "").strip()]
        reps.sort(key=lambda r: (float(r.timestamp), str(r.episode_id)))
        eps.extend(reps[-35:])
    verify_zero_user_leakage([e.user_id for e in eps], eval_users)

    out = Path(args.checkpoints_dir) / "ft_orig" / f"fold{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = SharedLoRAConfig(
        backbone_model=args.backbone, lora_rank=64, lora_alpha=128, learning_rate=1e-4, warmup_ratio=0.10,
        epochs=1, max_train_steps=300, per_device_batch_size=1, gradient_accumulation_steps=8,
        max_seq_length=2048, freeze_vision_tower=True, gradient_checkpointing=True, seed=args.seed + args.fold,
    )
    trainer = FingerTipOrigTrainer(cfg)
    summ = out / "train_summary.json"
    if not summ.is_file():
        s = trainer.train_peft_gpu(eps, out, eval_user_ids=eval_users)
        s.update({"fold_idx": args.fold, "num_train_users": len(c1_users), "num_episodes": len(eps),
                  "instruction_source": "raw instruction_orig (FingerTip paper)"})
        summ.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    ad = out / "c1_lora_adapter"
    if not (ad / "adapter_config.json").is_file():
        cands = [p.parent for p in out.rglob("adapter_config.json")]
        if not cands:
            raise FileNotFoundError(f"no adapter under {out}")
        ad = cands[0]
    merged = out / "ft_merged_backbone"
    if not (merged / "config.json").is_file():
        merge_lora_adapter_into_backbone(backbone_model=args.backbone, adapter_dir=ad, output_merged_dir=merged, bf16=True)
    print(f"DONE fold{args.fold} -> {merged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
