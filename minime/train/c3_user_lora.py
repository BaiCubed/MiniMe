"""C3 Per-User Multi-Objective LoRA (`r=8..16`, Frozen Vision Tower) Trainer.

Stacks a compact per-user LoRA (`r=8` or `r=16`, ~15-31 MB/user in bf16) on top of the
merged C1 task-adapted backbone (`Base + C1`), updating ONLY language-tower attention
and MLP weights while freezing the vision encoder.

Optimizes:
    L_u = L_act(~x) + lambda_1 * L_act(x^{exp}) + lambda_2 * L_prin + lambda_3 * L_replay
with `lambda_1 = 0.3`, `lambda_2 = 0.1`, `lambda_3 = 0.2`, batched (`B=4`) multimodal forward
passes, deterministic per-epoch shuffling, 10% linear warmup + cosine LR decay (`lr=1e-4`),
and preloaded `(base_model, processor)` reuse (`model.unload()`) across all users in a GPU shard!
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

from minime.agent.minime_agent import SYSTEM_POLICY_PROMPT
from minime.agent.schema import GUIAction, parse_action
from minime.relabel.fact_slots import FactSlotStore
from minime.relabel.hindsight import RelabeledEpisode
from minime.train.c1_shared_lora import (
    LANGUAGE_TOWER_LINEAR_SUFFIXES,
    build_warmup_cosine_lr_lambda,
    encode_multimodal_sft_batch,
    find_language_tower_lora_targets,
    freeze_vision_tower_params,
    install_frozen_vision_feature_cache,
    load_json_or_jsonl,
    parse_relabeled_episodes_from_records,
)
from minime.train.losses import MultiObjectiveUserLoRALoss


def estimate_user_lora_storage_mb(
    lora_rank: int = 8,
    num_layers: int = 36,
    hidden_size: int = 2560,
    kv_hidden_size: int = 640,
    intermediate_size: int = 9728,
    bytes_per_param: int = 2,
) -> float:
    """Compute exact per-user LoRA parameter footprint in MiB for Table 4."""
    if lora_rank <= 0:
        raise ValueError(f"lora_rank must be positive, got {lora_rank}")
    attn_params_per_layer = (
        lora_rank * (hidden_size + hidden_size)
        + lora_rank * (hidden_size + kv_hidden_size)
        + lora_rank * (hidden_size + kv_hidden_size)
        + lora_rank * (hidden_size + hidden_size)
    )
    mlp_params_per_layer = 3 * lora_rank * (hidden_size + intermediate_size)
    total_params = num_layers * (attn_params_per_layer + mlp_params_per_layer)
    total_bytes = total_params * bytes_per_param
    return round(total_bytes / (1024.0 * 1024.0), 3)


def load_c3_shared_backbone_and_processor(
    backbone_model: str | Path,
    bf16: bool = True,
    freeze_vision_tower: bool = True,
    gradient_checkpointing: bool = False,
) -> tuple[Any, Any]:
    """Load `c1_merged_backbone` + `processor` ONCE per GPU worker shard for fast multi-user reuse."""
    import torch  # type: ignore
    from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

    dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available()) else torch.float32
    processor = AutoProcessor.from_pretrained(str(backbone_model), trust_remote_code=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        str(backbone_model),
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    if freeze_vision_tower:
        freeze_vision_tower_params(base_model)
        install_frozen_vision_feature_cache(base_model, max_cache_entries=2048)
    if gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
    return base_model, processor


@dataclass
class AnchorStepSample:
    """General GUI navigation step from `AndroidControl` (`anchor_replay_2000.jsonl`)."""

    sample_id: str
    instruction: str
    action: GUIAction
    screenshot_path: str | None = None
    prev_actions: list[str] = field(default_factory=list)
    app_name: str = "AndroidSystem"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnchorStepSample:
        """Parse either canonical `AnchorStepSample` dicts OR `UnifiedStep` JSONL lines."""
        instruction = (
            data.get("instruction")
            or data.get("instruction_orig")
            or data.get("instruction_explicit")
            or data.get("instruction_ambiguous")
        )
        if not instruction or not str(instruction).strip():
            raise ValueError(f"AnchorStepSample missing `instruction`/`instruction_orig`: {data!r}")

        if "sample_id" in data:
            sid = str(data["sample_id"])
        elif "id" in data:
            sid = str(data["id"])
        elif "episode_id" in data:
            sid = f"{data['episode_id']}_{data.get('step_idx', 0)}"
        else:
            sid = "anchor"

        raw_scr = data.get("screenshot_path") or data.get("screenshot")
        scr_path = str(raw_scr).strip() if raw_scr and str(raw_scr).strip() else None

        raw_app = data.get("app_name") or data.get("app") or "AndroidSystem"
        prev_acts = data.get("prev_actions") or data.get("metadata", {}).get("prev_actions", [])

        return cls(
            sample_id=sid,
            instruction=str(instruction).strip(),
            action=parse_action(data["action"]),
            screenshot_path=scr_path,
            prev_actions=[str(x) for x in prev_acts],
            app_name=str(raw_app).strip() or "AndroidSystem",
        )


def load_anchor_samples(path: str | Path) -> list[AnchorStepSample]:
    """Load `AndroidControl` anchor samples from either `.jsonl` (`anchor_replay_2000.jsonl`) or `.json`."""
    return [AnchorStepSample.from_dict(row) for row in load_json_or_jsonl(path)]


@dataclass
class UserLoRAConfig:
    """Hyperparameters for C3 Per-User LoRA (PDF Page 8-10 + S2.3 Grid)."""

    c1_merged_backbone: str = "Qwen/Qwen3-VL-4B-Instruct"
    lora_rank: int = 8  # Configurable r=8 or r=16 (fixed to r=8 in Stage-2 per S0.1)
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.10
    epochs: int = 3
    max_train_steps: int | None = None  # Counts OPTIMIZER steps (e.g. 60 or 100 in S2.3)
    early_stopping_patience: int = 2
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 2048
    max_history_actions: int = 2
    max_slot_tokens: int = 256
    history_window: int | None = None  # Chronological last W episodes: {100, 150, 200, None (all)}
    recency_decay: bool = False  # Exponential recency weighting across chronological episodes
    recency_decay_rate: float = 0.015  # Per-episode exponential decay rate (mean-normalized to 1.0)
    instruction_source: str = "vague"  # "vague" (MiniMe C2 ~x) | "raw_orig" (OPPU-style x^orig) | "explicit"
    lambda_1: float = 0.3  # L_act(x^{exp})
    lambda_2: float = 0.1  # L_prin
    lambda_3: float = 0.2  # L_replay (AndroidControl anchor)
    freeze_vision_tower: bool = True
    gradient_checkpointing: bool = False
    bf16: bool = True
    seed: int = 42
    target_modules: list[str] = field(default_factory=lambda: list(LANGUAGE_TOWER_LINEAR_SUFFIXES))


def select_and_weight_user_episodes(
    episodes: Sequence[RelabeledEpisode],
    user_id: str,
    history_window: int | None = None,
    recency_decay: bool = False,
    recency_decay_rate: float = 0.015,
    base_episode_weights: dict[str, float] | None = None,
) -> tuple[list[RelabeledEpisode], dict[str, float]]:
    """Chronologically sort user episodes, slice last `history_window`, and compute recency weights.

    When `recency_decay=True`, assigns `raw_i = exp(-recency_decay_rate * rank_from_newest)` across the
    retained chronological episodes and normalizes so the mean recency weight equals `1.0` (preserving
    effective gradient scale relative to `recency_decay=False`), then multiplies by any explicit
    `base_episode_weights` (e.g. C6 preference-drift weights).
    """
    if history_window is not None and history_window <= 0:
        raise ValueError(f"history_window must be None (all) or > 0, got {history_window!r}")
    if recency_decay_rate < 0.0:
        raise ValueError(f"recency_decay_rate must be >= 0, got {recency_decay_rate!r}")

    uid_str = str(user_id)
    ordered = sorted(
        (ep for ep in episodes if str(ep.user_id) == uid_str),
        key=lambda e: (float(e.timestamp), str(e.episode_id)),
    )
    retained = ordered[-history_window:] if history_window is not None else ordered
    n = len(retained)
    if n == 0:
        return [], {}

    if recency_decay and n > 1 and recency_decay_rate > 0.0:
        raw = [math.exp(-recency_decay_rate * float((n - 1) - i)) for i in range(n)]
        norm_factor = float(n) / sum(raw)
        rec_weights = [r * norm_factor for r in raw]
    else:
        rec_weights = [1.0] * n

    explicit = base_episode_weights or {}
    combined_weights: dict[str, float] = {}
    for ep, rw in zip(retained, rec_weights):
        combined_weights[ep.episode_id] = float(rw) * float(explicit.get(ep.episode_id, 1.0))

    return retained, combined_weights


@dataclass
class MultiTaskUserStep:
    """Bundled 4-branch training item for one step of C3 Per-User LoRA optimization."""

    user_id: str
    vague_prompt: str
    explicit_prompt: str
    target_action_json: str
    principle_text: str | None = None
    replay_prompt: str | None = None
    replay_target_json: str | None = None
    screenshot_path: str | None = None
    replay_screenshot_path: str | None = None
    sample_weight: float = 1.0


class PerUserLoRATrainer:
    """Builds multi-objective C3 training batches and runs GPU PEFT / `ms-swift` training."""

    def __init__(self, config: UserLoRAConfig | None = None) -> None:
        self.config = config or UserLoRAConfig()
        self.criterion = MultiObjectiveUserLoRALoss(
            lambda_1=self.config.lambda_1,
            lambda_2=self.config.lambda_2,
            lambda_3=self.config.lambda_3,
        )

    def build_multitask_steps(
        self,
        user_id: str,
        episodes: list[RelabeledEpisode],
        anchor_samples: list[AnchorStepSample] | None = None,
        fact_store: FactSlotStore | None = None,
        episode_weights: dict[str, float] | None = None,
        apply_window_and_recency: bool = True,
    ) -> list[MultiTaskUserStep]:
        """Construct aligned `(vague, explicit, principle, anchor_replay)` step tuples for user `u`
        WITHOUT ground-truth `app_name` (preventing Step-0 target-app oracle leakage)."""
        if apply_window_and_recency:
            user_eps, weights = select_and_weight_user_episodes(
                episodes=episodes,
                user_id=user_id,
                history_window=self.config.history_window,
                recency_decay=self.config.recency_decay,
                recency_decay_rate=self.config.recency_decay_rate,
                base_episode_weights=episode_weights,
            )
        else:
            user_eps = [e for e in episodes if str(e.user_id) == str(user_id)]
            weights = {ep.episode_id: float((episode_weights or {}).get(ep.episode_id, 1.0)) for ep in user_eps}

        anchors = list(anchor_samples or []) if self.config.lambda_3 > 0.0 else []
        items: list[MultiTaskUserStep] = []
        anchor_cursor = 0

        if self.config.instruction_source not in ("vague", "raw_orig", "explicit"):
            raise ValueError(
                f"Unsupported instruction_source={self.config.instruction_source!r}; "
                "expected 'vague', 'raw_orig', or 'explicit'"
            )

        for ep in user_eps:
            if self.config.instruction_source == "raw_orig":
                primary_inst = (ep.raw_instruction.strip() or ep.explicit_instruction or ep.vague_instruction).strip()
            elif self.config.instruction_source == "explicit":
                primary_inst = (ep.explicit_instruction or ep.vague_instruction).strip()
            else:
                primary_inst = ep.vague_instruction

            slot_block = ""
            if fact_store is not None and len(fact_store) > 0 and self.config.max_slot_tokens > 0:
                slot_block, _, _ = fact_store.format_for_prompt(
                    primary_inst, top_k=5, max_tokens=self.config.max_slot_tokens
                )
            slot_section = f"User Fact Slots:\n{slot_block}\n" if slot_block else ""
            prin_str = (
                "User Habit Principles:\n" + "\n".join(f"- {p}" for p in ep.principle_statements)
                if ep.principle_statements
                else None
            )
            ep_w = float(weights.get(ep.episode_id, 1.0))

            history_strs: list[str] = []
            for s_idx, act in enumerate(ep.ground_truth_actions):
                recent = history_strs[-self.config.max_history_actions :]
                recent_str = " -> ".join(recent) if recent else "None"
                raw_scr = ep.screenshots[s_idx] if s_idx < len(ep.screenshots) else None
                scr = raw_scr.strip() if isinstance(raw_scr, str) and raw_scr.strip() else None

                vague_prompt = (
                    f"{SYSTEM_POLICY_PROMPT}\n"
                    f"User Instruction: {primary_inst}\n"
                    f"{slot_section}"
                    f"Previous {self.config.max_history_actions} Actions: {recent_str}\n"
                    "Next Action JSON:"
                )
                explicit_prompt = (
                    f"{SYSTEM_POLICY_PROMPT}\n"
                    f"User Instruction: {ep.explicit_instruction}\n"
                    f"{slot_section}"
                    f"Previous {self.config.max_history_actions} Actions: {recent_str}\n"
                    "Next Action JSON:"
                )

                rep_prompt: str | None = None
                rep_target: str | None = None
                rep_scr: str | None = None
                if anchors:
                    anc = anchors[anchor_cursor % len(anchors)]
                    anchor_cursor += 1
                    anc_recent = " -> ".join(anc.prev_actions[-self.config.max_history_actions :]) or "None"
                    rep_prompt = (
                        f"{SYSTEM_POLICY_PROMPT}\n"
                        f"User Instruction: {anc.instruction}\n"
                        f"Previous {self.config.max_history_actions} Actions: {anc_recent}\n"
                        "Next Action JSON:"
                    )
                    rep_target = anc.action.to_json()
                    rep_scr = anc.screenshot_path

                items.append(
                    MultiTaskUserStep(
                        user_id=user_id,
                        vague_prompt=vague_prompt,
                        explicit_prompt=explicit_prompt,
                        target_action_json=act.to_json(),
                        principle_text=prin_str,
                        replay_prompt=rep_prompt,
                        replay_target_json=rep_target,
                        screenshot_path=scr,
                        replay_screenshot_path=rep_scr,
                        sample_weight=ep_w,
                    )
                )
                history_strs.append(act.to_compact_str())

        return items

    def export_swift_weighted_jsonl(
        self,
        user_id: str,
        episodes: list[RelabeledEpisode],
        output_dir: str | Path,
        anchor_samples: list[AnchorStepSample] | None = None,
        fact_store: FactSlotStore | None = None,
        episode_weights: dict[str, float] | None = None,
    ) -> tuple[Path, list[str]]:
        """Export multimodal multi-objective dataset for `ms-swift` CLI execution."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        steps = self.build_multitask_steps(
            user_id=user_id,
            episodes=episodes,
            anchor_samples=anchor_samples,
            fact_store=fact_store,
            episode_weights=episode_weights,
        )
        jsonl_path = out_dir / f"c3_{user_id}_multitask.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for idx, st in enumerate(steps):
                has_scr = bool(st.screenshot_path and st.screenshot_path.strip())
                img_prefix = "<image>\n" if has_scr else ""

                vague_rec: dict[str, Any] = {
                    "id": f"{user_id}_{idx}_vague",
                    "objective": "vague_act",
                    "loss_scale": st.sample_weight,
                    "messages": [
                        {"role": "user", "content": f"{img_prefix}{st.vague_prompt}"},
                        {"role": "assistant", "content": st.target_action_json},
                    ],
                }
                if has_scr:
                    vague_rec["images"] = [st.screenshot_path]
                f.write(json.dumps(vague_rec, ensure_ascii=False) + "\n")

                if self.config.lambda_1 > 0:
                    exp_rec: dict[str, Any] = {
                        "id": f"{user_id}_{idx}_explicit",
                        "objective": "explicit_act",
                        "loss_scale": round(self.config.lambda_1 * st.sample_weight, 4),
                        "messages": [
                            {"role": "user", "content": f"{img_prefix}{st.explicit_prompt}"},
                            {"role": "assistant", "content": st.target_action_json},
                        ],
                    }
                    if has_scr:
                        exp_rec["images"] = [st.screenshot_path]
                    f.write(json.dumps(exp_rec, ensure_ascii=False) + "\n")

                if self.config.lambda_2 > 0 and st.principle_text:
                    f.write(
                        json.dumps(
                            {
                                "id": f"{user_id}_{idx}_prin",
                                "objective": "principle_lm",
                                "loss_scale": round(self.config.lambda_2 * st.sample_weight, 4),
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": f"Summarize durable GUI habits for User {user_id}:",
                                    },
                                    {"role": "assistant", "content": st.principle_text},
                                ],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                if self.config.lambda_3 > 0 and st.replay_prompt and st.replay_target_json:
                    has_rep_scr = bool(st.replay_screenshot_path and st.replay_screenshot_path.strip())
                    rep_prefix = "<image>\n" if has_rep_scr else ""
                    rep_rec: dict[str, Any] = {
                        "id": f"{user_id}_{idx}_replay",
                        "objective": "anchor_replay",
                        "loss_scale": round(self.config.lambda_3 * st.sample_weight, 4),
                        "messages": [
                            {"role": "user", "content": f"{rep_prefix}{st.replay_prompt}"},
                            {"role": "assistant", "content": st.replay_target_json},
                        ],
                    }
                    if has_rep_scr:
                        rep_rec["images"] = [st.replay_screenshot_path]
                    f.write(json.dumps(rep_rec, ensure_ascii=False) + "\n")

        cmd = [
            "swift",
            "sft",
            "--model",
            self.config.c1_merged_backbone,
            "--dataset",
            str(jsonl_path),
            "--train_type",
            "lora",
            "--lora_rank",
            str(self.config.lora_rank),
            "--lora_alpha",
            str(self.config.lora_alpha),
            "--target_modules",
            *self.config.target_modules,
            "--freeze_vit",
            "true",
            "--freeze_aligner",
            "true",
            "--learning_rate",
            str(self.config.learning_rate),
            "--warmup_ratio",
            str(self.config.warmup_ratio),
            "--num_train_epochs",
            str(self.config.epochs),
            "--output_dir",
            str(out_dir / f"lora_{user_id}"),
        ]
        return jsonl_path, cmd

    def train_user_adapter_gpu(
        self,
        user_id: str,
        train_episodes: list[RelabeledEpisode],
        output_dir: str | Path,
        val_episodes: list[RelabeledEpisode] | None = None,
        anchor_samples: list[AnchorStepSample] | None = None,
        fact_store: FactSlotStore | None = None,
        episode_weights: dict[str, float] | None = None,
        init_adapter_path: str | Path | None = None,
        preloaded_base_model: Any = None,
        preloaded_processor: Any = None,
    ) -> dict[str, Any]:
        """Run batched (`B=4`) 4-term multimodal per-user LoRA optimization on GPU.

        When `preloaded_base_model` and `preloaded_processor` are supplied, wraps `base_model`
        with `get_peft_model(...)` and cleanly calls `model.unload()` in `finally:` so a single
        loaded `c1_merged_backbone` serves all users in the shard without reloading from disk!
        """
        import torch  # type: ignore
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model  # type: ignore

        t0 = time.perf_counter()
        retained_eps, _ = select_and_weight_user_episodes(
            episodes=train_episodes,
            user_id=user_id,
            history_window=self.config.history_window,
            recency_decay=self.config.recency_decay,
            recency_decay_rate=self.config.recency_decay_rate,
            base_episode_weights=episode_weights,
        )
        train_steps = self.build_multitask_steps(
            user_id=user_id,
            episodes=train_episodes,
            anchor_samples=anchor_samples,
            fact_store=fact_store,
            episode_weights=episode_weights,
            apply_window_and_recency=True,
        )
        if not train_steps:
            raise ValueError(f"No training steps constructed for user_id={user_id!r}")

        val_steps = (
            self.build_multitask_steps(
                user_id=user_id,
                episodes=val_episodes,
                fact_store=fact_store,
                apply_window_and_recency=False,
            )
            if val_episodes
            else []
        )

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dtype = torch.bfloat16 if (self.config.bf16 and torch.cuda.is_available()) else torch.float32

        if preloaded_base_model is not None and preloaded_processor is not None:
            base_model = preloaded_base_model
            processor = preloaded_processor
            if self.config.freeze_vision_tower:
                install_frozen_vision_feature_cache(base_model, max_cache_entries=2048)
        else:
            base_model, processor = load_c3_shared_backbone_and_processor(
                backbone_model=self.config.c1_merged_backbone,
                bf16=self.config.bf16,
                freeze_vision_tower=self.config.freeze_vision_tower,
                gradient_checkpointing=self.config.gradient_checkpointing,
            )

        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

        if init_adapter_path is not None and Path(init_adapter_path).exists():
            model = PeftModel.from_pretrained(base_model, str(init_adapter_path), is_trainable=True)
        else:
            targets = find_language_tower_lora_targets(base_model)
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self.config.lora_rank,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=targets,
                bias="none",
            )
            model = get_peft_model(base_model, lora_cfg)

        if self.config.freeze_vision_tower:
            freeze_vision_tower_params(model)

        best_dir = out_dir / f"user_lora_{user_id}"
        epoch_history: list[dict[str, float]] = []
        best_val_loss = float("inf")
        opt_steps = 0

        try:
            device = next(model.parameters()).device
            bs = max(1, self.config.per_device_batch_size)
            num_chunks_per_epoch = math.ceil(len(train_steps) / bs)
            est_opt_per_epoch = max(
                1, math.ceil(num_chunks_per_epoch / max(1, self.config.gradient_accumulation_steps))
            )
            planned_opt_steps = (
                self.config.max_train_steps
                if self.config.max_train_steps is not None
                else est_opt_per_epoch * self.config.epochs
            )

            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=self.config.learning_rate,
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=build_warmup_cosine_lr_lambda(planned_opt_steps, warmup_ratio=self.config.warmup_ratio),
            )

            def _batched_ce_loss(tuples: list[tuple[str, str, str | None]]) -> Any:
                has_flags = [
                    p is not None and str(p).strip() and Path(str(p)).is_file()
                    for _, _, p in tuples
                ]
                if len(set(has_flags)) == 1:
                    enc = encode_multimodal_sft_batch(
                        processor=processor,
                        tokenizer=tokenizer,
                        batch_items=tuples,
                        max_seq_length=self.config.max_seq_length,
                    )
                    moved = {
                        k: (v.to(device=device, dtype=dtype) if k == "pixel_values" else v.to(device))
                        for k, v in enc.items()
                    }
                    return model(**moved, use_cache=False).loss

                # Mixed present/missing images in micro-batch: average per-item losses cleanly
                losses = []
                for single in tuples:
                    enc_s = encode_multimodal_sft_batch(
                        processor=processor,
                        tokenizer=tokenizer,
                        batch_items=[single],
                        max_seq_length=self.config.max_seq_length,
                    )
                    moved_s = {
                        k: (v.to(device=device, dtype=dtype) if k == "pixel_values" else v.to(device))
                        for k, v in enc_s.items()
                    }
                    losses.append(model(**moved_s, use_cache=False).loss)
                return sum(losses) / len(losses)

            def _forward_and_backward_term(
                tuples: list[tuple[str, str, str | None]],
                term_scale: float,
            ) -> float:
                """Forward + immediate `.backward()` with `use_cache=False` so only ONE autograd graph
                ever resides in GPU VRAM at a time (4x lower activation memory, 100% identical gradients)."""
                has_flags = [
                    bool(scr and scr.strip() and Path(scr).is_file()) for _, _, scr in tuples
                ]
                if len(set(has_flags)) == 1:
                    enc = encode_multimodal_sft_batch(
                        processor=processor,
                        tokenizer=tokenizer,
                        batch_items=tuples,
                        max_seq_length=self.config.max_seq_length,
                    )
                    moved = {
                        k: (v.to(device=device, dtype=dtype) if k == "pixel_values" else v.to(device))
                        for k, v in enc.items()
                    }
                    t_loss = model(**moved, use_cache=False).loss
                    (t_loss * term_scale).backward()
                    return float(t_loss.detach().cpu().item())

                val_acc = 0.0
                sub_scale = term_scale / len(tuples)
                for single in tuples:
                    enc_s = encode_multimodal_sft_batch(
                        processor=processor,
                        tokenizer=tokenizer,
                        batch_items=[single],
                        max_seq_length=self.config.max_seq_length,
                    )
                    moved_s = {
                        k: (v.to(device=device, dtype=dtype) if k == "pixel_values" else v.to(device))
                        for k, v in enc_s.items()
                    }
                    s_loss = model(**moved_s, use_cache=False).loss
                    (s_loss * sub_scale).backward()
                    val_acc += float(s_loss.detach().cpu().item()) / len(tuples)
                return val_acc

            patience_left = self.config.early_stopping_patience
            reached_cap = False
            ga = max(1, self.config.gradient_accumulation_steps)
            effective_epochs = (
                max(self.config.epochs, math.ceil(self.config.max_train_steps / est_opt_per_epoch))
                if self.config.max_train_steps is not None
                else self.config.epochs
            )

            for epoch in range(effective_epochs):
                if reached_cap:
                    break
                model.train()
                optimizer.zero_grad()
                running_total = 0.0
                ran_chunks = 0

                epoch_items = list(train_steps)
                random.Random(self.config.seed + epoch).shuffle(epoch_items)
                chunks = [epoch_items[i : i + bs] for i in range(0, len(epoch_items), bs)]

                for c_idx, chunk in enumerate(chunks):
                    avg_w = sum(it.sample_weight for it in chunk) / len(chunk)
                    base_scale = avg_w / ga

                    l_vague_val = _forward_and_backward_term(
                        [(it.vague_prompt, it.target_action_json, it.screenshot_path) for it in chunk],
                        term_scale=base_scale,
                    )
                    l_exp_val = (
                        _forward_and_backward_term(
                            [(it.explicit_prompt, it.target_action_json, it.screenshot_path) for it in chunk],
                            term_scale=base_scale * self.config.lambda_1,
                        )
                        if self.config.lambda_1 > 0.0
                        else None
                    )

                    prin_tuples = [
                        (f"Summarize durable GUI habits for User {user_id}:", it.principle_text, None)
                        for it in chunk
                        if it.principle_text
                    ]
                    l_prin_val = (
                        _forward_and_backward_term(
                            prin_tuples,  # type: ignore[arg-type]
                            term_scale=base_scale * self.config.lambda_2,
                        )
                        if (self.config.lambda_2 > 0.0 and prin_tuples)
                        else None
                    )

                    rep_tuples = [
                        (it.replay_prompt, it.replay_target_json, it.replay_screenshot_path)
                        for it in chunk
                        if (it.replay_prompt and it.replay_target_json)
                    ]
                    l_rep_val = (
                        _forward_and_backward_term(
                            rep_tuples,  # type: ignore[arg-type]
                            term_scale=base_scale * self.config.lambda_3,
                        )
                        if (self.config.lambda_3 > 0.0 and rep_tuples)
                        else None
                    )

                    loss_out = self.criterion(
                        loss_vague_act=l_vague_val,
                        loss_explicit_act=l_exp_val,
                        loss_principle=l_prin_val,
                        loss_replay=l_rep_val,
                        sample_weight=avg_w,
                    )
                    running_total += loss_out.to_metrics_dict()["total_loss"]
                    ran_chunks += 1

                    is_boundary = (
                        (c_idx + 1) % self.config.gradient_accumulation_steps == 0
                        or (c_idx + 1) == len(chunks)
                    )
                    if is_boundary:
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                        opt_steps += 1
                        if opt_steps == 1 or opt_steps % 10 == 0 or opt_steps == planned_opt_steps:
                            elapsed_s = time.perf_counter() - t0
                            print(
                                f"[C3 u={user_id} r={self.config.lora_rank}] opt_step {opt_steps}/{planned_opt_steps} | "
                                f"loss={running_total / max(1, ran_chunks):.4f} | {elapsed_s / opt_steps:.2f}s/step",
                                flush=True,
                            )
                        if self.config.max_train_steps is not None and opt_steps >= self.config.max_train_steps:
                            reached_cap = True
                            break

                avg_train = running_total / max(1, ran_chunks)
                val_loss = avg_train
                if val_steps:
                    model.eval()
                    val_chunks = [val_steps[i : i + bs] for i in range(0, len(val_steps), bs)]
                    with torch.no_grad():
                        v_losses = [
                            float(
                                _batched_ce_loss(
                                    [(vs.vague_prompt, vs.target_action_json, vs.screenshot_path) for vs in vc]
                                )
                                .detach()
                                .cpu()
                                .item()
                            )
                            for vc in val_chunks
                        ]
                    val_loss = sum(v_losses) / len(v_losses)

                epoch_history.append({"epoch": float(epoch + 1), "train_loss": avg_train, "val_loss": val_loss})
                if val_steps:
                    if val_loss <= best_val_loss:
                        best_val_loss = val_loss
                        patience_left = self.config.early_stopping_patience
                        model.save_pretrained(str(best_dir))
                    else:
                        patience_left -= 1
                        if patience_left <= 0:
                            break
                else:
                    if val_loss <= best_val_loss:
                        best_val_loss = val_loss

            if not val_steps or not best_dir.exists():
                model.save_pretrained(str(best_dir))

            if self.config.bf16:
                _downcast_saved_adapter_to_bf16(best_dir)
        finally:
            if preloaded_base_model is not None and hasattr(model, "unload"):
                model.unload()
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        disk_bytes = sum(f.stat().st_size for f in best_dir.rglob("*") if f.is_file())
        elapsed_gpu_min = (time.perf_counter() - t0) / 60.0
        print(
            f"[C3 u={user_id} r={self.config.lora_rank}] done: opt_steps={opt_steps} "
            f"val_loss={best_val_loss:.4f} elapsed={elapsed_gpu_min * 60.0:.1f}s -> {best_dir.name}",
            flush=True,
        )
        return {
            "user_id": user_id,
            "adapter_dir": str(best_dir),
            "lora_rank": self.config.lora_rank,
            "lora_alpha": self.config.lora_alpha,
            "history_window": self.config.history_window,
            "recency_decay": self.config.recency_decay,
            "recency_decay_rate": self.config.recency_decay_rate,
            "lambda_1": self.config.lambda_1,
            "lambda_2": self.config.lambda_2,
            "lambda_3": self.config.lambda_3,
            "num_retained_episodes": len(retained_eps),
            "num_train_steps": len(train_steps),
            "optimizer_steps": opt_steps,
            "storage_mb_measured": round(disk_bytes / (1024.0 * 1024.0), 3),
            "storage_mb_analytical": estimate_user_lora_storage_mb(lora_rank=self.config.lora_rank),
            "gpu_minutes": round(elapsed_gpu_min, 3),
            "epochs_ran": len(epoch_history),
            "best_val_loss": round(best_val_loss, 5),
            "history": epoch_history,
        }


def train_multi_configs_for_user_gpu(
    user_id: str,
    train_episodes: list[RelabeledEpisode],
    configs_by_slug: dict[str, UserLoRAConfig],
    output_root: str | Path,
    anchor_samples: list[AnchorStepSample] | None = None,
    fact_store: FactSlotStore | None = None,
    episode_weights: dict[str, float] | None = None,
    preloaded_base_model: Any = None,
    preloaded_processor: Any = None,
    resume: bool = True,
) -> dict[str, dict[str, Any]]:
    """Train multiple C3 hyperparameter configs for a single user while keeping the frozen ViT
    feature cache (`2048` entries) and `c1_merged_backbone` warm in RAM across all configs (~5x speedup)."""
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if not configs_by_slug:
        return {}

    results: dict[str, dict[str, Any]] = {}
    pending_slugs: list[str] = []
    for slug in configs_by_slug:
        cfg_dir = out_root / slug
        summary_path = cfg_dir / f"summary_{user_id}.json"
        adapter_cfg_path = cfg_dir / f"user_lora_{user_id}" / "adapter_config.json"
        if resume and summary_path.is_file() and adapter_cfg_path.is_file():
            try:
                results[slug] = json.loads(summary_path.read_text(encoding="utf-8"))
                continue
            except Exception:
                pass
        pending_slugs.append(slug)

    if not pending_slugs:
        return results

    base_model = preloaded_base_model
    processor = preloaded_processor
    if base_model is None or processor is None:
        first_cfg = configs_by_slug[pending_slugs[0]]
        base_model, processor = load_c3_shared_backbone_and_processor(
            backbone_model=first_cfg.c1_merged_backbone,
            bf16=first_cfg.bf16,
            freeze_vision_tower=first_cfg.freeze_vision_tower,
            gradient_checkpointing=first_cfg.gradient_checkpointing,
        )

    for slug in pending_slugs:
        cfg = configs_by_slug[slug]
        cfg_dir = out_root / slug
        cfg_dir.mkdir(parents=True, exist_ok=True)
        trainer = PerUserLoRATrainer(cfg)
        res = trainer.train_user_adapter_gpu(
            user_id=user_id,
            train_episodes=train_episodes,
            output_dir=cfg_dir,
            val_episodes=None,
            anchor_samples=anchor_samples,
            fact_store=fact_store,
            episode_weights=episode_weights,
            preloaded_base_model=base_model,
            preloaded_processor=processor,
        )
        res["config_slug"] = slug
        summary_path = cfg_dir / f"summary_{user_id}.json"
        tmp_path = cfg_dir / f".summary_{user_id}.json.tmp"
        tmp_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(summary_path)
        results[slug] = res

    return results


def _downcast_saved_adapter_to_bf16(adapter_dir: Path) -> None:
    """Downcast saved PEFT `adapter_model.safetensors` from FP32 to BF16 on disk (2x storage reduction)."""
    st_path = adapter_dir / "adapter_model.safetensors"
    if not st_path.is_file():
        return
    try:
        import torch  # type: ignore
        from safetensors.torch import load_file, save_file  # type: ignore

        state = load_file(str(st_path))
        bf16_state = {
            k: (v.to(torch.bfloat16) if v.is_floating_point() and v.dtype == torch.float32 else v)
            for k, v in state.items()
        }
        save_file(bf16_state, str(st_path))
    except Exception:
        pass


def _main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Train or export C3 Per-User Multi-Objective LoRA")
    parser.add_argument("--user-id", type=str, required=True)
    parser.add_argument("--relabel-json", type=str, required=True, help="JSON or JSONL relabeled episodes/steps")
    parser.add_argument("--anchor-json", type=str, default="", help="JSON or JSONL AndroidControl anchor file")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--rank", type=int, default=8, choices=[8, 16])
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    raw_items = load_json_or_jsonl(args.relabel_json)
    all_episodes = parse_relabeled_episodes_from_records(raw_items)
    episodes = [ep for ep in all_episodes if ep.user_id == args.user_id]

    anchors: list[AnchorStepSample] = []
    if args.anchor_json and Path(args.anchor_json).exists():
        anchors = load_anchor_samples(args.anchor_json)

    cfg = UserLoRAConfig(
        c1_merged_backbone=args.backbone,
        lora_rank=args.rank,
        lora_alpha=args.rank * 2,
    )
    trainer = PerUserLoRATrainer(cfg)
    if args.export_only:
        jpath, cmd = trainer.export_swift_weighted_jsonl(args.user_id, episodes, args.output_dir, anchors)
        print(f"Exported {jpath}\nLaunch command:\n  {' '.join(cmd)}")
    else:
        res = trainer.train_user_adapter_gpu(args.user_id, episodes, args.output_dir, anchor_samples=anchors)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":  # pragma: no cover
    _main()
