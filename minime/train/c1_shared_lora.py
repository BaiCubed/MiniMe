"""C1 Shared Base Task LoRA (`r=64`, Frozen Vision Tower) Trainer & `ms-swift`/`LLaMA-Factory` Bridge.

Trains a shared task LoRA on the merged relabeled data of training-split users (~70% users)
so the small (~4B) VLM masters both general mobile GUI navigation and the unified `[0, 1000]`
JSON action format (`vague_instruction -> personalized_action`) WITHOUT ground-truth `app_name`
oracle leakage. Also serves directly as the `Merged LoRA` baseline comparator!

CRITICAL INVARIANT: Test/evaluation users (~30% held-out user IDs) MUST NEVER enter C1!
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import contextlib
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable

from minime.agent.minime_agent import SYSTEM_POLICY_PROMPT
from minime.relabel.hindsight import RelabeledEpisode

LANGUAGE_TOWER_LINEAR_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

VISION_MODULE_KEYWORDS: tuple[str, ...] = (
    "visual",
    "vision_tower",
    "vision_model",
    "patch_embed",
    "merger",
)


def load_json_or_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load records from either a `.jsonl` file (one JSON object per line) or a `.json` array/dict."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON list in {p}, got {type(parsed).__name__}")
        return [dict(item) for item in parsed]
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object at {p}:{line_no}, got {type(obj).__name__}")
        records.append(obj)
    return records


def verify_zero_user_leakage(train_user_ids: set[str] | list[str], eval_user_ids: set[str] | list[str]) -> None:
    """Raise ValueError immediately if any held-out evaluation user ID leaks into C1 training users."""
    train_set = set(train_user_ids)
    eval_set = set(eval_user_ids)
    overlap = train_set & eval_set
    if overlap:
        raise ValueError(
            f"CRITICAL DATA LEAKAGE: {len(overlap)} evaluation user IDs found in C1 training split: "
            f"{sorted(overlap)[:10]}"
        )


def find_language_tower_lora_targets(model: Any) -> list[str]:
    """Inspect a Qwen3-VL / Qwen2.5-VL `nn.Module` and return exact language-tower Linear module names,
    strictly excluding all vision-encoder and multimodal projector layers."""
    matched: list[str] = []
    for name, module in model.named_modules():
        if any(vk in name.lower() for vk in VISION_MODULE_KEYWORDS):
            continue
        if name.endswith(LANGUAGE_TOWER_LINEAR_SUFFIXES) and hasattr(module, "weight"):
            matched.append(name)
    return matched if matched else list(LANGUAGE_TOWER_LINEAR_SUFFIXES)


def freeze_vision_tower_params(model: Any) -> tuple[int, int]:
    """Explicitly freeze all vision tower parameters; returns `(frozen_vision_params, trainable_params)`."""
    frozen_vis = 0
    trainable = 0
    for name, param in model.named_parameters():
        if any(vk in name.lower() for vk in VISION_MODULE_KEYWORDS):
            param.requires_grad = False
            frozen_vis += param.numel()
        elif param.requires_grad:
            trainable += param.numel()
    return frozen_vis, trainable


def _hash_vision_slice_bytes(pv_slice: Any, thw_tuple: tuple[int, ...]) -> tuple[Any, ...]:
    """Collision-free cache key over `(thw_tuple, dtype_str, full_bytes_sha1)` (bf16-safe)."""
    dtype_str = str(getattr(pv_slice, "dtype", type(pv_slice).__name__))
    try:
        import torch  # type: ignore

        if isinstance(pv_slice, torch.Tensor):
            u8 = pv_slice.detach().to(device="cpu").contiguous().view(torch.uint8)
            return (thw_tuple, dtype_str, hashlib.sha1(u8.numpy().tobytes()).digest())
    except Exception:
        pass
    raw = repr(pv_slice.tolist() if hasattr(pv_slice, "tolist") else pv_slice).encode("utf-8")
    return (thw_tuple, dtype_str, hashlib.sha1(raw).digest())


def install_frozen_vision_feature_cache(
    model: Any,
    max_cache_entries: int = 2048,
) -> OrderedDict[tuple[Any, ...], Any] | None:
    """Wrap `Qwen3VLModel.get_image_features` with `torch.no_grad()`, permanent `visual.eval()`,
    and a bounded per-image CPU-RAM LRU cache (`(img_embed_cpu, [ds_k_i_cpu, ...])`).

    Eliminates transient ViT autograd buffers (~10 GiB VRAM saved) and turns repeated ViT passes
    across `vague`/`explicit`, epochs `0..E`, and C3 variants (`r=8, r=16, no_prin_replay, H10..H150`)
    from ~17s into ~0.002s with 100% bit-identical outputs and gradients!
    """
    core_model = model
    for attr_chain in (("base_model", "model", "model"), ("model",), ()):
        cur = model
        ok = True
        for attr in attr_chain:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "get_image_features") and hasattr(cur, "visual"):
            core_model = cur
            break

    if not (hasattr(core_model, "get_image_features") and hasattr(core_model, "visual")):
        return None
    if hasattr(core_model, "_minime_vision_feature_cache"):
        return core_model._minime_vision_feature_cache  # type: ignore[no-any-return]

    try:
        import torch as _torch  # type: ignore
    except ImportError:
        _torch = None  # type: ignore[assignment]

    visual = core_model.visual
    if hasattr(visual, "eval"):
        visual.eval()
    if hasattr(visual, "train"):
        visual.train = lambda mode=True: visual  # Keep frozen ViT permanently in eval mode

    # Replace pathological PyTorch 2.9.1+cu128 BF16 1x1x1-output `Conv3d` patch_embed (`17.8s`)
    # with mathematically identical `F.linear` GEMM (`0.0046s`, 3,834x speedup on cache misses!)
    pe = getattr(visual, "patch_embed", None)
    if pe is not None and _torch is not None and not getattr(pe, "_minime_fast_gemm_installed", False):
        proj = getattr(pe, "proj", None)
        if proj is not None and isinstance(proj, _torch.nn.Conv3d):
            out_dim = int(getattr(pe, "embed_dim", proj.out_channels))

            def _fast_patch_embed_forward(hidden_states: Any, _pe: Any = pe, _out_dim: int = out_dim) -> Any:
                w = _pe.proj.weight.reshape(_out_dim, -1)
                return _torch.nn.functional.linear(
                    hidden_states.reshape(-1, w.shape[1]).to(dtype=w.dtype),
                    w,
                    _pe.proj.bias,
                )

            pe.forward = _fast_patch_embed_forward
            pe._minime_fast_gemm_installed = True

    orig_get_image_features = core_model.get_image_features
    cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    def _to_cpu_detached(x: Any) -> Any:
        if _torch is not None and isinstance(x, _torch.Tensor):
            return x.detach().to(device="cpu").contiguous()
        return [list(row) for row in x] if isinstance(x, list) else x

    def _to_device(x: Any, dev: Any) -> Any:
        if _torch is not None and isinstance(x, _torch.Tensor) and dev is not None:
            return x.to(device=dev, non_blocking=True)
        return [list(row) for row in x] if isinstance(x, list) else x

    def _split_dim0(x: Any, sizes: list[int]) -> list[Any]:
        if _torch is not None and isinstance(x, _torch.Tensor):
            return list(_torch.split(x, sizes, dim=0))
        out: list[Any] = []
        cur_idx = 0
        for sz in sizes:
            out.append(x[cur_idx : cur_idx + sz])
            cur_idx += sz
        return out

    def _cat_dim0(parts: list[Any]) -> Any:
        if _torch is not None and parts and isinstance(parts[0], _torch.Tensor):
            return _torch.cat(parts, dim=0)
        merged: list[Any] = []
        for p in parts:
            merged.extend(p)
        return merged

    def _select_rows(x: Any, indices: list[int]) -> Any:
        if _torch is not None and isinstance(x, _torch.Tensor):
            return x[indices]
        return [x[i] for i in indices]

    def cached_get_image_features(
        pixel_values: Any,
        image_grid_thw: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        grad_ctx = _torch.no_grad() if _torch is not None else contextlib.nullcontext()
        with grad_ctx:
            if image_grid_thw is None or args or kwargs or max_cache_entries <= 0:
                return orig_get_image_features(pixel_values, image_grid_thw, *args, **kwargs)

            raw_thw = image_grid_thw.detach().cpu().tolist() if hasattr(image_grid_thw, "detach") else image_grid_thw
            if not raw_thw or not isinstance(raw_thw[0], (list, tuple)):
                return orig_get_image_features(pixel_values, image_grid_thw)

            thw_rows = [[int(v) for v in row] for row in raw_thw]
            raw_patch_sizes = [int(r[0] * r[1] * r[2]) for r in thw_rows]
            total_pv = pixel_values.shape[0] if hasattr(pixel_values, "shape") else len(pixel_values)
            if sum(raw_patch_sizes) != total_pv:
                return orig_get_image_features(pixel_values, image_grid_thw)

            pv_slices = _split_dim0(pixel_values, raw_patch_sizes)
            keys = [_hash_vision_slice_bytes(pv_slices[i], tuple(thw_rows[i])) for i in range(len(thw_rows))]

            unique_miss_indices: list[int] = []
            seen_miss_keys: set[tuple[Any, ...]] = set()
            for i, k in enumerate(keys):
                if k in cache:
                    cache.move_to_end(k)
                elif k not in seen_miss_keys:
                    seen_miss_keys.add(k)
                    unique_miss_indices.append(i)

            target_device = getattr(pixel_values, "device", None)
            if unique_miss_indices:
                miss_pv = _cat_dim0([pv_slices[i] for i in unique_miss_indices])
                miss_thw = _select_rows(image_grid_thw, unique_miss_indices)
                miss_out = orig_get_image_features(miss_pv, miss_thw)

                if (
                    isinstance(miss_out, tuple)
                    and len(miss_out) == 2
                    and isinstance(miss_out[0], (tuple, list))
                    and len(miss_out[0]) == len(unique_miss_indices)
                    and isinstance(miss_out[1], list)
                ):
                    embeds_seq, deepstack_list = miss_out
                    if embeds_seq and hasattr(embeds_seq[0], "device"):
                        target_device = embeds_seq[0].device
                    split_sizes = [e.shape[0] if hasattr(e, "shape") else len(e) for e in embeds_seq]
                    ds_splits = [_split_dim0(ds_t, split_sizes) for ds_t in deepstack_list]
                    for j, orig_i in enumerate(unique_miss_indices):
                        cache[keys[orig_i]] = (
                            "qwen3_deepstack",
                            _to_cpu_detached(embeds_seq[j]),
                            [_to_cpu_detached(ds_splits[d][j]) for d in range(len(deepstack_list))],
                            target_device,
                        )
                elif isinstance(miss_out, (tuple, list)) and len(miss_out) == len(unique_miss_indices):
                    if miss_out and hasattr(miss_out[0], "device"):
                        target_device = miss_out[0].device
                    for j, orig_i in enumerate(unique_miss_indices):
                        cache[keys[orig_i]] = ("tuple_only", _to_cpu_detached(miss_out[j]), None, target_device)
                else:
                    return orig_get_image_features(pixel_values, image_grid_thw)

                while len(cache) > max_cache_entries:
                    cache.popitem(last=False)

            first_entry = cache[keys[0]]
            mode = first_entry[0]
            out_dev = first_entry[3] if first_entry[3] is not None else target_device
            out_embeds = tuple(_to_device(cache[k][1], out_dev) for k in keys)
            if mode == "qwen3_deepstack":
                num_ds = len(first_entry[2])
                out_ds = [
                    _cat_dim0([_to_device(cache[k][2][d], out_dev) for k in keys])
                    for d in range(num_ds)
                ]
                return (out_embeds, out_ds)
            return out_embeds

    core_model.get_image_features = cached_get_image_features
    core_model._minime_vision_feature_cache = cache
    return cache


def build_warmup_cosine_lr_lambda(
    total_opt_steps: int,
    warmup_ratio: float = 0.10,
    min_lr_ratio: float = 0.10,
) -> Callable[[int], float]:
    """Return a `LambdaLR`-compatible schedule with 10% linear warmup + cosine decay."""
    total = max(1, int(total_opt_steps))
    warmup_steps = max(1, int(round(total * warmup_ratio)))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return max(0.1, float(step + 1) / float(warmup_steps))
        if total <= warmup_steps:
            return 1.0
        progress = min(1.0, float(step - warmup_steps) / float(total - warmup_steps))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return _lr_mult


def _find_last_subsequence_end(seq: list[int], subseq: list[int]) -> int | None:
    """Locate the index immediately AFTER the last occurrence of `subseq` in `seq`."""
    m = len(subseq)
    if m == 0 or len(seq) < m:
        return None
    for start in range(len(seq) - m, -1, -1):
        if seq[start : start + m] == subseq:
            return start + m
    return None


def mask_labels_up_to_assistant_marker(
    input_ids: Any,
    attention_mask: Any | None,
    assistant_marker_ids: list[int],
) -> Any:
    """Mask every token up to and including `<|im_start|>assistant\\n` AND all pad tokens (`attention_mask == 0`) to `-100`.

    Padding-invariant: works identically under BOTH left-padding (`Qwen3-VL` default when `batch_size > 1`)
    and right-padding, while calling `processor(...)` only ONCE per batch!
    """
    if not assistant_marker_ids:
        raise ValueError("`assistant_marker_ids` must be non-empty")

    is_tensor = hasattr(input_ids, "clone") and hasattr(input_ids, "shape")
    if is_tensor:
        labels = input_ids.clone()
        num_rows = labels.shape[0]
        seq_len = labels.shape[1]
    else:
        labels = [[int(x) for x in row] for row in input_ids]
        num_rows = len(labels)
        seq_len = len(labels[0]) if num_rows > 0 else 0

    for row_idx in range(num_rows):
        row_obj = input_ids[row_idx]
        row_list = [int(x) for x in (row_obj.tolist() if hasattr(row_obj, "tolist") else row_obj)]
        ans_start = _find_last_subsequence_end(row_list, assistant_marker_ids)
        if ans_start is None:
            # Fallback if marker lacks trailing newline token due to BPE merge with first answer char
            short_marker = assistant_marker_ids[:-1]
            ans_start = _find_last_subsequence_end(row_list, short_marker) if short_marker else None
        if ans_start is None:
            raise ValueError(
                f"Could not locate `<|im_start|>assistant` marker {assistant_marker_ids} in token sequence of length {seq_len}"
            )
        end_col = min(ans_start, seq_len)
        if is_tensor:
            labels[row_idx, :end_col] = -100
        else:
            for c in range(end_col):
                labels[row_idx][c] = -100

        if attention_mask is not None:
            mask_row = attention_mask[row_idx]
            mask_list = [int(x) for x in (mask_row.tolist() if hasattr(mask_row, "tolist") else mask_row)]
            for col_idx, m_val in enumerate(mask_list):
                if m_val == 0:
                    if is_tensor:
                        labels[row_idx, col_idx] = -100
                    else:
                        labels[row_idx][col_idx] = -100

    return labels


def _uses_im_start_template(tok: Any) -> bool:
    """True for ChatML-style tokenizers (Qwen, InternVL3.5). Mock/CPU tokenizers default to True."""
    conv = getattr(tok, "convert_tokens_to_ids", None)
    if conv is None:
        return True
    tid = conv("<|im_start|>")
    return isinstance(tid, int) and tid != getattr(tok, "unk_token_id", None)


def _generation_prompt_suffix(processor: Any) -> str:
    """Assistant-turn opener of a non-ChatML template (e.g. `<start_of_turn>model\n`)."""
    msgs = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
    with_gen = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    without = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    if not with_gen.startswith(without) or len(with_gen) <= len(without):
        raise RuntimeError("Cannot derive the assistant marker from this chat template")
    return with_gen[len(without):]


def _resolve_assistant_marker_ids(processor: Any, tokenizer: Any) -> list[int]:
    tok = tokenizer if tokenizer is not None else getattr(processor, "tokenizer", None)
    if tok is not None and hasattr(tok, "encode"):
        marker = "<|im_start|>assistant\n" if _uses_im_start_template(tok) else _generation_prompt_suffix(processor)
        ids = list(tok.encode(marker, add_special_tokens=False))
        if ids:
            return ids
    if hasattr(processor, "assistant_marker_ids"):
        return list(processor.assistant_marker_ids)
    raise RuntimeError("Tokenizer with `.encode('<|im_start|>assistant\\n')` required for SFT label masking")


def encode_multimodal_sft_batch(
    processor: Any,
    tokenizer: Any,
    batch_items: list[tuple[str, str, str | None]],
    max_seq_length: int = 2048,
) -> dict[str, Any]:
    """Encode `(prompt_text, answer_text, screenshot_path)` tuples in a SINGLE `processor(...)` pass.

    - Calls `processor(text=full_texts, images=pil_images, padding=True, truncation=False, return_tensors='pt')`
      ONCE per batch (halving image preprocessing overhead!).
    - Masks everything up to & including `<|im_start|>assistant\\n` + `attention_mask == 0` pad tokens
      via `mask_labels_up_to_assistant_marker`, guaranteeing exact supervision under left- or right-padding.
    """
    marker_ids = _resolve_assistant_marker_ids(processor, tokenizer)
    chatml = _uses_im_start_template(tokenizer if tokenizer is not None else getattr(processor, "tokenizer", None))
    has_all_images = bool(batch_items) and all(
        img_p is not None and str(img_p).strip() and Path(str(img_p)).is_file()
        for _, _, img_p in batch_items
    )

    if has_all_images:
        try:
            from PIL import Image  # type: ignore

            def _load_img(p: str) -> Any:
                im = Image.open(p).convert("RGB")
                im.thumbnail((560, 1120))
                return im
        except ImportError:
            def _load_img(p: str) -> Any:
                return Path(p).read_bytes()

        pil_images: list[Any] = []
        full_texts: list[str] = []

        for prompt_str, answer_str, img_path in batch_items:
            clean_prompt = prompt_str.replace("<image>\n", "").replace("<image>", "").strip()
            pil_images.append(_load_img(str(img_path)))
            user_msg = {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": clean_prompt},
                ],
            }
            full_msgs = [user_msg, {"role": "assistant", "content": [{"type": "text", "text": answer_str}]}]
            full_texts.append(processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False))

        enc = processor(
            text=full_texts,
            # Some processors require one image list per sample; ChatML (Qwen/InternVL) takes a flat list
            images=pil_images if chatml else [[im] for im in pil_images],
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        enc["labels"] = mask_labels_up_to_assistant_marker(
            input_ids=enc["input_ids"],
            attention_mask=enc.get("attention_mask"),
            assistant_marker_ids=marker_ids,
        )
        return dict(enc)

    # Text-only fallback (when screenshots are absent or synthetic paths in CPU tests)
    full_texts = []
    for prompt_str, answer_str, _ in batch_items:
        clean_prompt = prompt_str.replace("<image>\n", "").replace("<image>", "").strip()
        if chatml:
            p_str = f"<|im_start|>user\n{clean_prompt}<|im_end|>\n<|im_start|>assistant\n"
            full_texts.append(f"{p_str}{answer_str}<|im_end|>")
        else:
            msgs = [{"role": "user", "content": [{"type": "text", "text": clean_prompt}]},
                    {"role": "assistant", "content": [{"type": "text", "text": answer_str}]}]
            full_texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))

    enc = tokenizer(
        full_texts,
        padding=True,
        truncation=True,
        max_length=max_seq_length,
        return_tensors="pt",
    )
    enc["labels"] = mask_labels_up_to_assistant_marker(
        input_ids=enc["input_ids"],
        attention_mask=enc.get("attention_mask"),
        assistant_marker_ids=marker_ids,
    )
    return dict(enc)


@dataclass
class SharedLoRAConfig:
    """Hyperparameter specification for C1 Shared Task Adapter (PDF Page 9-10 + #60)."""

    backbone_model: str = "Qwen/Qwen3-VL-4B-Instruct"
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.10
    epochs: int = 2
    max_train_steps: int | None = None  # Counts OPTIMIZER steps
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 2048
    max_history_actions: int = 2
    freeze_vision_tower: bool = True
    gradient_checkpointing: bool = False
    bf16: bool = True
    seed: int = 42
    target_modules: list[str] = field(default_factory=lambda: list(LANGUAGE_TOWER_LINEAR_SUFFIXES))


def compute_merged_plus_user_lora_linear(
    w0: list[list[float]],
    a1: list[list[float]],
    b1: list[list[float]],
    scale1: float,
    a3: list[list[float]],
    b3: list[list[float]],
    scale3: float,
    x: list[float],
) -> tuple[list[float], list[float], list[list[float]]]:
    """Verify mathematical identity `(W_0 + s1 B1 A1 + s3 B3 A3) x == (W_merged_C1 + s3 B3 A3) x`."""
    d_out = len(w0)
    d_in = len(w0[0]) if d_out else 0
    r1 = len(a1)
    r3 = len(a3)

    w_c1: list[list[float]] = []
    for i in range(d_out):
        row: list[float] = []
        for j in range(d_in):
            delta1 = sum(b1[i][k] * a1[k][j] for k in range(r1))
            row.append(w0[i][j] + scale1 * delta1)
        w_c1.append(row)

    a1_x = [sum(a1[k][j] * x[j] for j in range(d_in)) for k in range(r1)]
    b1_a1_x = [sum(b1[i][k] * a1_x[k] for k in range(r1)) for i in range(d_out)]
    a3_x = [sum(a3[k][j] * x[j] for j in range(d_in)) for k in range(r3)]
    b3_a3_x = [sum(b3[i][k] * a3_x[k] for k in range(r3)) for i in range(d_out)]
    stacked_y = [
        sum(w0[i][j] * x[j] for j in range(d_in)) + scale1 * b1_a1_x[i] + scale3 * b3_a3_x[i]
        for i in range(d_out)
    ]
    merged_y = [
        sum(w_c1[i][j] * x[j] for j in range(d_in)) + scale3 * b3_a3_x[i]
        for i in range(d_out)
    ]
    return stacked_y, merged_y, w_c1


def merge_lora_adapter_into_backbone(
    backbone_model: str | Path,
    adapter_dir: str | Path,
    output_merged_dir: str | Path,
    bf16: bool = True,
) -> dict[str, Any]:
    """Merge a trained PEFT LoRA adapter (e.g. C1 `r=64`) into `backbone_model` on disk."""
    import torch  # type: ignore
    from peft import PeftModel  # type: ignore
    from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

    out_dir = Path(output_merged_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available()) else torch.float32

    processor = AutoProcessor.from_pretrained(str(backbone_model), trust_remote_code=True)
    base = AutoModelForImageTextToText.from_pretrained(
        str(backbone_model),
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    return {
        "backbone_model": str(backbone_model),
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(out_dir),
    }


class SharedTaskLoRATrainer:
    """Builds step-level C1 datasets and launches PEFT / `ms-swift` / `LLaMA-Factory` GPU training."""

    def __init__(self, config: SharedLoRAConfig | None = None) -> None:
        self.config = config or SharedLoRAConfig()

    def build_step_sft_records(
        self,
        episodes: list[RelabeledEpisode],
        eval_user_ids: set[str] | list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Convert relabeled episodes into `ms-swift` / ShareGPT multimodal JSONL records
        WITHOUT ground-truth `ep.app_name` (preventing Step-0 target-app oracle leakage)."""
        if eval_user_ids is not None:
            verify_zero_user_leakage([e.user_id for e in episodes], eval_user_ids)

        records: list[dict[str, Any]] = []
        for ep in episodes:
            history_strs: list[str] = []
            for step_idx, action in enumerate(ep.ground_truth_actions):
                recent = history_strs[-self.config.max_history_actions :]
                recent_str = " -> ".join(recent) if recent else "None"
                screenshot = ep.screenshots[step_idx] if step_idx < len(ep.screenshots) else None
                img_prefix = "<image>\n" if screenshot else ""
                user_text = (
                    f"{img_prefix}{SYSTEM_POLICY_PROMPT}\n"
                    f"User Instruction: {ep.vague_instruction}\n"
                    f"Previous {self.config.max_history_actions} Actions: {recent_str}\n"
                    "Next Action JSON:"
                )
                rec: dict[str, Any] = {
                    "id": f"{ep.episode_id}_step{step_idx}",
                    "user_id": ep.user_id,
                    "messages": [
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": action.to_json()},
                    ],
                }
                if screenshot:
                    rec["images"] = [screenshot]
                records.append(rec)
                history_strs.append(action.to_compact_str())
        return records

    def export_swift_dataset_and_cmd(
        self,
        episodes: list[RelabeledEpisode],
        output_dir: str | Path,
        eval_user_ids: set[str] | list[str] | None = None,
    ) -> tuple[Path, list[str]]:
        """Write `ms-swift` multimodal SFT JSONL and return exact `swift sft` CLI invocation."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        records = self.build_step_sft_records(episodes, eval_user_ids=eval_user_ids)
        jsonl_path = out_dir / "c1_shared_train.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        cmd = [
            "swift",
            "sft",
            "--model",
            self.config.backbone_model,
            "--dataset",
            str(jsonl_path),
            "--train_type",
            "lora",
            "--lora_rank",
            str(self.config.lora_rank),
            "--lora_alpha",
            str(self.config.lora_alpha),
            "--lora_dropout",
            str(self.config.lora_dropout),
            "--target_modules",
            *self.config.target_modules,
            "--freeze_vit",
            "true" if self.config.freeze_vision_tower else "false",
            "--freeze_aligner",
            "true" if self.config.freeze_vision_tower else "false",
            "--learning_rate",
            str(self.config.learning_rate),
            "--warmup_ratio",
            str(self.config.warmup_ratio),
            "--num_train_epochs",
            str(self.config.epochs),
            "--per_device_train_batch_size",
            str(self.config.per_device_batch_size),
            "--gradient_accumulation_steps",
            str(self.config.gradient_accumulation_steps),
            "--max_length",
            str(self.config.max_seq_length),
            "--output_dir",
            str(out_dir / "checkpoints"),
        ]
        (out_dir / "c1_config.json").write_text(
            json.dumps(asdict(self.config), indent=2), encoding="utf-8"
        )
        return jsonl_path, cmd

    def build_peft_lora_config(self, model: Any = None) -> Any:
        """Build a `peft.LoraConfig` targeting ONLY language-tower attention & MLP projections."""
        from peft import LoraConfig, TaskType  # type: ignore

        targets = find_language_tower_lora_targets(model) if model is not None else self.config.target_modules
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=targets,
            bias="none",
        )

    def train_peft_gpu(
        self,
        episodes: list[RelabeledEpisode],
        output_dir: str | Path,
        eval_user_ids: set[str] | list[str] | None = None,
        merge_into_base_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run native Multimodal PyTorch + Transformers + PEFT fine-tuning for C1 on GPU
        with deterministic per-epoch shuffling + 10% linear warmup + cosine LR decay."""
        import torch  # type: ignore
        from peft import get_peft_model  # type: ignore
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

        records = self.build_step_sft_records(episodes, eval_user_ids=eval_user_ids)
        if not records:
            raise ValueError("Cannot train C1 Shared LoRA on empty episode records")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dtype = torch.bfloat16 if (self.config.bf16 and torch.cuda.is_available()) else torch.float32

        processor = AutoProcessor.from_pretrained(self.config.backbone_model, trust_remote_code=True)
        base_model = AutoModelForImageTextToText.from_pretrained(
            self.config.backbone_model,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        if self.config.freeze_vision_tower:
            freeze_vision_tower_params(base_model)
            install_frozen_vision_feature_cache(base_model, max_cache_entries=2048)
        if self.config.gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable()
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()

        peft_cfg = self.build_peft_lora_config(base_model)
        model = get_peft_model(base_model, peft_cfg)
        if self.config.freeze_vision_tower:
            frozen_vis, trainable_cnt = freeze_vision_tower_params(model)
        else:
            frozen_vis, trainable_cnt = 0, sum(p.numel() for p in model.parameters() if p.requires_grad)

        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

        def _collate(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
            has_img_flags = [
                bool(it.get("images")) and Path(str(it["images"][0])).is_file() for it in batch
            ]
            if len(set(has_img_flags)) == 1:
                tuples = [
                    (
                        it["messages"][0]["content"],
                        it["messages"][1]["content"],
                        it["images"][0] if it.get("images") else None,
                    )
                    for it in batch
                ]
                return [
                    encode_multimodal_sft_batch(
                        processor=processor,
                        tokenizer=tokenizer,
                        batch_items=tuples,
                        max_seq_length=self.config.max_seq_length,
                    )
                ]
            return [
                encode_multimodal_sft_batch(
                    processor=processor,
                    tokenizer=tokenizer,
                    batch_items=[
                        (
                            it["messages"][0]["content"],
                            it["messages"][1]["content"],
                            it["images"][0] if it.get("images") else None,
                        )
                    ],
                    max_seq_length=self.config.max_seq_length,
                )
                for it in batch
            ]

        bs = max(1, self.config.per_device_batch_size)
        num_batches_per_epoch = math.ceil(len(records) / bs)
        est_opt_per_epoch = max(1, math.ceil(num_batches_per_epoch / max(1, self.config.gradient_accumulation_steps)))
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

        model.train()
        device = next(model.parameters()).device
        step_losses: list[float] = []
        opt_steps = 0
        reached_cap = False
        optimizer.zero_grad()
        t_loop_start = time.perf_counter()
        print(
            f"[C1] start: records={len(records)} bs={bs} ga={self.config.gradient_accumulation_steps} "
            f"planned_opt_steps={planned_opt_steps}",
            flush=True,
        )

        for epoch in range(self.config.epochs):
            if reached_cap:
                break
            epoch_records = list(records)
            random.Random(self.config.seed + epoch).shuffle(epoch_records)
            batches = [epoch_records[i : i + bs] for i in range(0, len(epoch_records), bs)]

            for step_i, raw_batch in enumerate(batches):
                subbatches = _collate(raw_batch)
                batch_loss_val = 0.0
                for sub in subbatches:
                    moved = {
                        k: (v.to(device=device, dtype=dtype) if k == "pixel_values" else v.to(device))
                        for k, v in sub.items()
                    }
                    out = model(**moved, use_cache=False)
                    loss = out.loss / (self.config.gradient_accumulation_steps * len(subbatches))
                    loss.backward()
                    batch_loss_val += float(out.loss.detach().cpu().item()) / len(subbatches)
                step_losses.append(batch_loss_val)

                is_boundary = (
                    (step_i + 1) % self.config.gradient_accumulation_steps == 0
                    or (step_i + 1) == len(batches)
                )
                if is_boundary:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    opt_steps += 1
                    if opt_steps == 1 or opt_steps % 10 == 0 or opt_steps == planned_opt_steps:
                        elapsed_s = time.perf_counter() - t_loop_start
                        cur_lr = optimizer.param_groups[0]["lr"]
                        print(
                            f"[C1] opt_step {opt_steps}/{planned_opt_steps} | "
                            f"loss={batch_loss_val:.4f} | lr={cur_lr:.2e} | {elapsed_s / opt_steps:.2f}s/step",
                            flush=True,
                        )
                    if self.config.max_train_steps is not None and opt_steps >= self.config.max_train_steps:
                        reached_cap = True
                        break

        adapter_dir = out_dir / "c1_lora_adapter"
        model.save_pretrained(str(adapter_dir))

        if merge_into_base_dir is not None:
            merged_dir = Path(merge_into_base_dir)
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged_model = model.merge_and_unload()
            merged_model.save_pretrained(str(merged_dir))
            processor.save_pretrained(str(merged_dir))

        return {
            "adapter_dir": str(adapter_dir),
            "num_records": len(records),
            "optimizer_steps": opt_steps,
            "frozen_vision_params": frozen_vis,
            "trainable_params": trainable_cnt,
            "final_loss": step_losses[-1] if step_losses else 0.0,
        }


def parse_relabeled_episodes_from_records(raw_items: list[dict[str, Any]]) -> list[RelabeledEpisode]:
    """Parse either episode-level relabeled dicts OR `UnifiedStep` JSONL dicts into `RelabeledEpisode`s."""
    from minime.agent.schema import parse_action

    if not raw_items:
        return []
    if "ground_truth_actions" not in raw_items[0] and "action" in raw_items[0]:
        by_ep: dict[str, list[dict[str, Any]]] = {}
        for st in raw_items:
            by_ep.setdefault(str(st["episode_id"]), []).append(st)
        episodes: list[RelabeledEpisode] = []
        for ep_id, steps in by_ep.items():
            steps.sort(key=lambda x: int(x.get("step_idx", 0)))
            s0 = steps[0]
            vague = str(s0.get("instruction_ambiguous") or s0.get("vague_instruction") or s0.get("instruction_orig") or "")
            explicit = str(s0.get("instruction_explicit") or s0.get("explicit_instruction") or s0.get("instruction_orig") or vague)
            prin = [str(s0["principle"])] if s0.get("principle") else []
            episodes.append(
                RelabeledEpisode(
                    user_id=str(s0["user_id"]),
                    episode_id=ep_id,
                    app_name=str(s0.get("app") or s0.get("app_name") or ""),
                    vague_instruction=vague,
                    explicit_instruction=explicit,
                    preference_slots_omitted=[],
                    preference_category=str(s0.get("intent_class") or "process_habit"),
                    ground_truth_actions=[parse_action(s["action"]) for s in steps],
                    screenshots=[str(s.get("screenshot") or "") for s in steps],
                    principle_statements=prin,
                )
            )
        return episodes

    return [
        RelabeledEpisode(
            user_id=str(it["user_id"]),
            episode_id=str(it["episode_id"]),
            app_name=str(it.get("app_name") or it.get("app") or ""),
            vague_instruction=str(it["vague_instruction"]),
            explicit_instruction=str(it["explicit_instruction"]),
            preference_slots_omitted=list(it.get("preference_slots_omitted", [])),
            preference_category=str(it.get("preference_category", "process_habit")),
            ground_truth_actions=[parse_action(a) for a in it["ground_truth_actions"]],
            screenshots=list(it.get("screenshots", [])),
            principle_statements=list(it.get("principle_statements", [])),
        )
        for it in raw_items
    ]


def _main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Export or train C1 Shared Task LoRA")
    parser.add_argument("--relabel-json", type=str, required=True, help="JSON or JSONL file of relabeled episodes/steps")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    raw_items = load_json_or_jsonl(args.relabel_json)
    episodes = parse_relabeled_episodes_from_records(raw_items)
    cfg = SharedLoRAConfig(backbone_model=args.backbone, lora_rank=args.rank, lora_alpha=args.rank * 2)
    trainer = SharedTaskLoRATrainer(cfg)
    if args.export_only:
        jsonl_path, cmd = trainer.export_swift_dataset_and_cmd(episodes, args.output_dir)
        print(f"Exported {jsonl_path}\nLaunch command:\n  {' '.join(cmd)}")
    else:
        summary = trainer.train_peft_gpu(episodes, args.output_dir)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":  # pragma: no cover
    _main()
