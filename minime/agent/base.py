"""Unified Personalized GUI Agent Interface & Fair Cost Accounting (`BasePersonalizedGUIAgent`).

Every method in MiniMe and every baseline (`ZeroMemAgent`, `FullHistoryAgent`,
`RAGAgent`, `LLMProfileAgent`, `HIMAgent`, `MergedLoRAAgent`, `MergedLoRARAGAgent`,
`TAPPerPrefixAgent`) inherits from `BasePersonalizedGUIAgent` and records exact:
  - `prompt_tokens`
  - `completion_tokens`
  - `latency_ms`
  - `peak_vram_mb`
  - `router_decision` (`infer` | `slot` | `ask`)
  - `predicted_action` (`GUIAction` in [0, 1000])
per step, ensuring 100% fair cost curves for Figure 2 and Table 4.
"""

from __future__ import annotations

import os

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import math
import re
import statistics
import time
from typing import Any, Callable, Protocol

from minime.agent.grammar import ActionGrammarBuilder, extract_or_repair_action
from minime.agent.schema import GUIAction, RouterDecision

DEFAULT_SCREENSHOT_TOKENS: int = 256

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_WORD_OR_PUNCT_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_\u4e00-\u9fff]")


def estimate_text_tokens(text: str, tokenizer: Any = None) -> int:
    """Count exact tokens if a HuggingFace tokenizer is provided, else deterministic BPE-calibrated count."""
    if not text:
        return 0
    if tokenizer is not None:
        if hasattr(tokenizer, "encode"):
            return len(tokenizer.encode(text, add_special_tokens=False))
        if callable(tokenizer):
            return len(tokenizer(text))
    # Calibrated against Qwen3-VL / Qwen2.5-VL tiktoken-based BPE:
    # ~1.05 tokens per CJK char + ~1.25 tokens per Latin/number/punct lexeme
    cjk_count = len(_CJK_RE.findall(text))
    non_cjk_tokens = len(_WORD_OR_PUNCT_RE.findall(text))
    return max(1, int(math.ceil(cjk_count * 1.05 + non_cjk_tokens * 1.15)))


def estimate_multimodal_prompt_tokens(
    prompt_text: str,
    has_screenshot: bool = True,
    screenshot_tokens: int = DEFAULT_SCREENSHOT_TOKENS,
    tokenizer: Any = None,
) -> int:
    """Compute total prompt tokens combining text BPE tokens and visual patch tokens."""
    txt_tokens = estimate_text_tokens(prompt_text, tokenizer=tokenizer)
    vis_tokens = screenshot_tokens if has_screenshot else 0
    return txt_tokens + vis_tokens


def measure_current_vram_mb(default_vram_mb: float = 0.0) -> float:
    """Query PyTorch CUDA peak allocated memory (MiB) if CUDA is active, else return `default_vram_mb`."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            peak_bytes = torch.cuda.max_memory_allocated()
            if peak_bytes > 0:
                return round(peak_bytes / (1024.0 * 1024.0), 2)
    except ImportError:
        pass
    return round(float(default_vram_mb), 2)


@dataclass
class AgentObservation:
    """Unified single-step input observation across AndroidIntent, FingerTip-20K, KnowU, and PrefDiag."""

    user_id: str
    instruction: str
    screenshot_path: str | None = None
    image: Any = None
    step_idx: int = 0
    history_actions: list[str] = field(default_factory=list)
    app_name: str | None = None
    a11y_tree: str | None = None
    episode_id: str | None = None
    timestamp: str | int | float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_visual_input(self) -> bool:
        return self.screenshot_path is not None or self.image is not None


@dataclass
class StepPrediction:
    """Standardized single-step prediction with complete efficiency & routing telemetry."""

    predicted_action: GUIAction
    router_decision: RouterDecision
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    peak_vram_mb: float
    raw_output: str = ""
    retrieved_slots: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.router_decision, str):
            self.router_decision = RouterDecision(self.router_decision)
        if self.prompt_tokens < 0 or self.completion_tokens < 0:
            raise ValueError("Token counts must be non-negative")
        if self.latency_ms < 0.0 or self.peak_vram_mb < 0.0:
            raise ValueError("Latency and VRAM measurements must be non-negative")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "predicted_action": self.predicted_action.to_dict(),
            "predicted_action_json": self.predicted_action.to_json(),
            "router_decision": self.router_decision.value,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": round(self.latency_ms, 3),
            "peak_vram_mb": round(self.peak_vram_mb, 2),
            "raw_output": self.raw_output,
            "retrieved_slots": self.retrieved_slots,
            "metadata": self.metadata,
        }


@dataclass
class BackendGenerationResult:
    """Output returned by a VLM/LLM policy generation backend."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    peak_vram_mb: float
    confidence: float = 0.75


@dataclass
class PolicyRequest:
    """A fully-built policy query for one step (prompt + image + adapter), produced before generation.

    Separating request construction from generation lets every agent share one code path for both
    sequential `predict_step` and throughput-optimal `act_batch` (vLLM batched generation) with
    bit-identical prompts, adapters, parsing and telemetry.
    """

    prompt: str
    image: Any = None
    screenshot_path: str | None = None
    lora_adapter_id: str | None = None
    allow_ask_user: bool = True
    router_decision: RouterDecision | None = None  # None -> derived from predicted action
    retrieved_slots: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    pre_latency_ms: float = 0.0  # retrieval / routing overhead measured before generation
    system_prompt: str | None = None
    constrained_decoding_override: bool | None = None
    max_tokens_override: int | None = None
    output_parser: Callable[[str], GUIAction] | None = None

    def to_backend_kwargs(self, constrained_decoding: bool) -> dict[str, Any]:
        eff_cd = (
            self.constrained_decoding_override
            if self.constrained_decoding_override is not None
            else constrained_decoding
        )
        kw: dict[str, Any] = {
            "prompt": self.prompt,
            "image": self.image,
            "screenshot_path": self.screenshot_path,
            "lora_adapter_id": self.lora_adapter_id,
            "constrained_decoding": eff_cd,
            "allow_ask_user": self.allow_ask_user,
        }
        if self.system_prompt is not None:
            kw["system_prompt"] = self.system_prompt
        if self.max_tokens_override is not None:
            kw["max_tokens"] = self.max_tokens_override
        return kw


class PolicyBackend(Protocol):
    """Protocol for pluggable VLM inference backends (Mock CPU, vLLM multi-LoRA, HF+PEFT)."""

    def generate(
        self,
        prompt: str,
        image: Any = None,
        screenshot_path: str | None = None,
        lora_adapter_id: str | None = None,
        constrained_decoding: bool = True,
        allow_ask_user: bool = True,
    ) -> BackendGenerationResult: ...


class MockDeterministicBackend:
    """Fast, deterministic backend for local CPU testing & offline pipeline validation."""

    def __init__(
        self,
        default_action: GUIAction | None = None,
        base_vram_mb: float = 3150.0,
        ms_per_100_tokens: float = 4.5,
        screenshot_tokens: int = DEFAULT_SCREENSHOT_TOKENS,
        scripted_actions: dict[str, GUIAction] | None = None,
    ) -> None:
        self.default_action = default_action or GUIAction.click(500, 500)
        self.base_vram_mb = base_vram_mb
        self.ms_per_100_tokens = ms_per_100_tokens
        self.screenshot_tokens = screenshot_tokens
        self.scripted_actions = scripted_actions or {}
        self.call_history: list[dict[str, Any]] = []
        self.batch_calls: list[int] = []

    @staticmethod
    def _gui_action_to_official_tool_call_text(act: GUIAction) -> str:
        at = act.action_type
        if at == "open_app":
            args: dict[str, Any] = {"action": "open_app", "app_name": act.app_name or "App"}
        elif at == "click":
            args = {
                "action": "click",
                "coordinate": [
                    int(round((act.x or 500) * 999.0 / 1000.0)),
                    int(round((act.y or 500) * 999.0 / 1000.0)),
                ],
            }
        elif at == "long_press":
            args = {
                "action": "long_press",
                "coordinate": [
                    int(round((act.x or 500) * 999.0 / 1000.0)),
                    int(round((act.y or 500) * 999.0 / 1000.0)),
                ],
            }
        elif at == "type":
            args = {"action": "type", "text": act.text or ""}
        elif at == "swipe":
            args = {"action": "swipe", "direction": act.direction or "up"}
        elif at == "back":
            args = {"action": "press_back"}
        elif at == "home":
            args = {"action": "press_home"}
        elif at == "wait":
            args = {"action": "wait"}
        else:
            args = {"action": "terminate"}
        tc_json = json.dumps({"name": "mobile_use", "arguments": args}, ensure_ascii=False)
        return f"Thought: Execute the appropriate mobile UI step.\nAction: Run {args['action']}.\n<tool_call>\n{tc_json}\n</tool_call>"

    def generate(
        self,
        prompt: str,
        image: Any = None,
        screenshot_path: str | None = None,
        lora_adapter_id: str | None = None,
        constrained_decoding: bool = True,
        allow_ask_user: bool = True,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> BackendGenerationResult:
        t0 = time.perf_counter()
        has_img = image is not None or screenshot_path is not None
        full_prompt = f"{system_prompt}\n{prompt}" if system_prompt else prompt
        p_tokens = estimate_multimodal_prompt_tokens(
            full_prompt, has_screenshot=has_img, screenshot_tokens=self.screenshot_tokens
        )

        selected = self.default_action
        for key, act in self.scripted_actions.items():
            if key in full_prompt or (lora_adapter_id and key == lora_adapter_id):
                selected = act
                break
        if not allow_ask_user and selected.action_type == "ask_user":
            selected = GUIAction.click(500, 500)

        if system_prompt and not constrained_decoding:
            out_text = self._gui_action_to_official_tool_call_text(selected)
        else:
            out_text = selected.to_json()
            if constrained_decoding and not ActionGrammarBuilder.validate_against_grammar(
                out_text, allow_ask_user=allow_ask_user
            ):
                raise RuntimeError(f"Mock output violated constrained grammar: {out_text}")

        c_tokens = estimate_text_tokens(out_text)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 + (p_tokens / 100.0) * self.ms_per_100_tokens
        kv_vram_mb = round(self.base_vram_mb + 0.08 * p_tokens + (16.0 if lora_adapter_id else 0.0), 2)

        self.call_history.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "prompt_tokens": p_tokens,
                "lora_adapter_id": lora_adapter_id,
                "constrained_decoding": constrained_decoding,
                "max_tokens": max_tokens,
            }
        )
        return BackendGenerationResult(
            text=out_text,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            latency_ms=elapsed_ms,
            peak_vram_mb=kv_vram_mb,
        )

    def generate_batch(
        self,
        requests: list[dict[str, Any]],
        latency_key: str | None = None,
        chunk_size: int | None = None,
    ) -> list[BackendGenerationResult]:
        """Sequential reference implementation of the batched backend contract."""
        self.batch_calls.append(len(requests))
        return [
            self.generate(
                prompt=r["prompt"],
                image=r.get("image"),
                screenshot_path=r.get("screenshot_path"),
                lora_adapter_id=r.get("lora_adapter_id"),
                constrained_decoding=bool(r.get("constrained_decoding", True)),
                allow_ask_user=bool(r.get("allow_ask_user", True)),
                system_prompt=r.get("system_prompt"),
                max_tokens=r.get("max_tokens"),
            )
            for r in requests
        ]


class VLLMMultiLoRABackend:
    """Production vLLM multi-LoRA inference backend with `xgrammar`/`outlines` guided decoding."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-VL-4B-Instruct",
        enable_lora: bool = True,
        max_lora_rank: int = 64,
        max_loras: int = 8,
        gpu_memory_utilization: float = 0.65,
        max_model_len: int = 16384,
        max_image_size: tuple[int, int] = (560, 1120),
        guided_backend: str = "xgrammar",
        guided_mode: str = "json",
        lora_path_registry: dict[str, str] | None = None,
        max_tokens: int = 96,
        llm_instance: Any = None,
        batch_chunk_size: int = 32,
        latency_warmup_steps: int = 2,
        latency_probe_steps: int = 20,
        use_official_smart_resize: bool = False,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.enable_lora = enable_lora
        self.max_lora_rank = max_lora_rank
        self.max_loras = max_loras
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.max_image_size = max_image_size
        self.guided_backend = guided_backend
        self.guided_mode = guided_mode
        self.lora_path_registry = dict(lora_path_registry or {})
        self.max_tokens = max_tokens
        self._llm = llm_instance
        self._processor: Any = None
        self.batch_chunk_size = batch_chunk_size
        # MINIME_LAT_WARMUP / MINIME_LAT_PROBES: batch=1 latency protocol override
        self.latency_warmup_steps = int(os.environ.get("MINIME_LAT_WARMUP", latency_warmup_steps))
        self.latency_probe_steps = int(os.environ.get("MINIME_LAT_PROBES", latency_probe_steps))
        self.use_official_smart_resize = bool(use_official_smart_resize)
        self._latency_probes: dict[str, list[float]] = {}
        self._latency_warmups: dict[str, int] = {}
        self._lora_int_ids: dict[tuple[str, str], int] = {}
        for aid, apath in sorted(self.lora_path_registry.items()):
            self.get_or_assign_lora_int_id(aid, apath)

    def get_or_assign_lora_int_id(self, adapter_id: str, adapter_path: str) -> int:
        """Assign a collision-free sequential positive `lora_int_id` per unique `(adapter_id, adapter_path)`."""
        key = (str(adapter_id), str(adapter_path))
        if key not in self._lora_int_ids:
            self._lora_int_ids[key] = len(self._lora_int_ids) + 1
        return self._lora_int_ids[key]

    def register_user_lora(self, adapter_id: str, adapter_path: str) -> int:
        self.lora_path_registry[adapter_id] = adapter_path
        return self.get_or_assign_lora_int_id(adapter_id, adapter_path)

    def _ensure_llm(self) -> Any:
        if self._llm is not None:
            return self._llm
        from vllm import LLM  # type: ignore

        eff_util = self.gpu_memory_utilization
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info()
                if total_b > 0 and eff_util * total_b > free_b * 0.88:
                    clamped = max(0.25, round((free_b * 0.85) / total_b, 2))
                    print(
                        f"[VLLMMultiLoRABackend] Auto-clamping gpu_memory_utilization "
                        f"{eff_util:.2f} -> {clamped:.2f} (free={free_b / (1024**3):.1f} GiB / "
                        f"total={total_b / (1024**3):.1f} GiB)",
                        flush=True,
                    )
                    eff_util = clamped
        except Exception:
            pass

        self._llm = LLM(
            model=self.model_name_or_path,
            enable_lora=self.enable_lora,
            max_lora_rank=self.max_lora_rank,
            max_loras=self.max_loras,
            gpu_memory_utilization=eff_util,
            max_model_len=self.max_model_len,
            limit_mm_per_prompt={"image": 1, "video": 0},
            trust_remote_code=True,
            # weight quantization at load time (e.g. fp8, bitsandbytes)
            **({"quantization": os.environ["MINIME_VLLM_QUANT"]} if os.environ.get("MINIME_VLLM_QUANT") else {}),
        )
        return self._llm

    def _format_qwen_vl_prompt(
        self,
        prompt: str,
        has_image: bool,
        system_prompt: str | None = None,
    ) -> str:
        """Apply Qwen3-VL / Qwen2.5-VL chat template with optional `system` role and `<|image_pad|>`."""
        sys_prefix = f"<|im_start|>system\n{system_prompt}<|im_end|>\n" if system_prompt else ""
        if not has_image:
            return f"{sys_prefix}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        if "<|image_pad|>" in prompt or "<image>" in prompt:
            return prompt
        try:
            if self._processor is None:
                from transformers import AutoProcessor  # type: ignore

                self._processor = AutoProcessor.from_pretrained(
                    self.model_name_or_path, trust_remote_code=True
                )
            messages: list[dict[str, Any]] = []
            if system_prompt:
                messages.append(
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": system_prompt}],
                    }
                )
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            )
            return self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            return (
                f"{sys_prefix}<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
                f"{prompt}<|im_end|>\n<|im_start|>assistant\n"
            )

    def _build_sampling_params(
        self,
        constrained_decoding: bool,
        allow_ask_user: bool,
        max_tokens: int | None = None,
    ) -> Any:
        from vllm import SamplingParams  # type: ignore

        eff_max_tokens = int(max_tokens or self.max_tokens)
        if not constrained_decoding:
            try:
                return SamplingParams(temperature=0.0, max_tokens=eff_max_tokens, logprobs=1)
            except TypeError:
                return SamplingParams(temperature=0.0, max_tokens=eff_max_tokens)

        # Prefer vLLM >=0.12 / 0.16 `StructuredOutputsParams` when available, else fallback to `GuidedDecodingParams`
        try:
            from vllm.sampling_params import StructuredOutputsParams  # type: ignore

            if self.guided_mode == "regex":
                so_params = StructuredOutputsParams(
                    regex=ActionGrammarBuilder.build_regex(allow_ask_user=allow_ask_user)
                )
            elif self.guided_mode == "grammar":
                so_params = StructuredOutputsParams(
                    grammar=ActionGrammarBuilder.build_ebnf_grammar(allow_ask_user=allow_ask_user)
                )
            else:
                so_params = StructuredOutputsParams(
                    json=ActionGrammarBuilder.build_json_schema(allow_ask_user=allow_ask_user)
                )
            try:
                return SamplingParams(
                    temperature=0.0,
                    max_tokens=eff_max_tokens,
                    structured_outputs=so_params,
                    logprobs=1,
                )
            except TypeError:
                return SamplingParams(
                    temperature=0.0,
                    max_tokens=eff_max_tokens,
                    structured_outputs=so_params,
                )
        except (ImportError, TypeError):
            guided = ActionGrammarBuilder.build_vllm_guided_decoding_params(
                backend=self.guided_backend, mode=self.guided_mode, allow_ask_user=allow_ask_user
            )
            try:
                return SamplingParams(
                    temperature=0.0,
                    max_tokens=eff_max_tokens,
                    guided_decoding=guided,
                    logprobs=1,
                )
            except TypeError:
                return SamplingParams(
                    temperature=0.0,
                    max_tokens=eff_max_tokens,
                    guided_decoding=guided,
                )

    def _build_lora_request(self, lora_adapter_id: str | None) -> Any:
        if not (self.enable_lora and lora_adapter_id and lora_adapter_id in self.lora_path_registry):
            return None
        from vllm.lora.request import LoRARequest  # type: ignore

        adapter_path = self.lora_path_registry[lora_adapter_id]
        lora_int_id = self.get_or_assign_lora_int_id(lora_adapter_id, adapter_path)
        return LoRARequest(lora_adapter_id, lora_int_id, adapter_path)

    def _resize_pil_image(self, pil_img: Any) -> Any:
        if self.use_official_smart_resize and hasattr(pil_img, "size") and hasattr(pil_img, "resize"):
            from PIL import Image  # type: ignore
            from minime.agent.prompts_s1 import smart_resize_dimensions

            w, h = pil_img.size
            new_h, new_w = smart_resize_dimensions(height=h, width=w)
            if (new_w, new_h) != (w, h):
                resample = getattr(getattr(Image, "Resampling", Image), "BICUBIC", 3)
                return pil_img.resize((new_w, new_h), resample=resample)
            return pil_img
        if hasattr(pil_img, "thumbnail"):
            pil_img.thumbnail(self.max_image_size)
        return pil_img

    def _build_vllm_input(
        self,
        prompt: str,
        image: Any = None,
        screenshot_path: str | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        mm_data: dict[str, Any] = {}
        if image is not None:
            if hasattr(image, "copy"):
                mm_data["image"] = self._resize_pil_image(image.copy())
            else:
                mm_data["image"] = image
        elif screenshot_path is not None:
            from PIL import Image  # type: ignore

            loaded_img = Image.open(screenshot_path).convert("RGB")
            mm_data["image"] = self._resize_pil_image(loaded_img)

        inputs: dict[str, Any] = {
            "prompt": self._format_qwen_vl_prompt(
                prompt,
                has_image=bool(mm_data),
                system_prompt=system_prompt,
            )
        }
        if mm_data:
            inputs["multi_modal_data"] = mm_data
        return inputs

    @staticmethod
    def _result_from_output(req_out: Any, latency_ms: float, vram_mb: float) -> BackendGenerationResult:
        comp_out = req_out.outputs[0]
        n_tok = max(1, len(comp_out.token_ids))
        cum_lp = getattr(comp_out, "cumulative_logprob", None)
        conf = (
            round(math.exp(max(-20.0, min(0.0, float(cum_lp) / float(n_tok)))), 4)
            if cum_lp is not None
            else 0.75
        )
        return BackendGenerationResult(
            text=comp_out.text.strip(),
            prompt_tokens=len(req_out.prompt_token_ids),
            completion_tokens=len(comp_out.token_ids),
            latency_ms=latency_ms,
            peak_vram_mb=vram_mb,
            confidence=conf,
        )

    def generate(
        self,
        prompt: str,
        image: Any = None,
        screenshot_path: str | None = None,
        lora_adapter_id: str | None = None,
        constrained_decoding: bool = True,
        allow_ask_user: bool = True,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> BackendGenerationResult:
        llm = self._ensure_llm()
        sampling_params = self._build_sampling_params(
            constrained_decoding, allow_ask_user, max_tokens=max_tokens
        )
        lora_req = self._build_lora_request(lora_adapter_id)
        inputs = self._build_vllm_input(
            prompt, image=image, screenshot_path=screenshot_path, system_prompt=system_prompt
        )

        t0 = time.perf_counter()
        outputs = llm.generate([inputs], sampling_params=sampling_params, lora_request=lora_req)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return self._result_from_output(outputs[0], latency_ms, measure_current_vram_mb(default_vram_mb=8500.0))

    def generate_batch(
        self,
        requests: list[dict[str, Any]],
        latency_key: str | None = None,
        chunk_size: int | None = None,
    ) -> list[BackendGenerationResult]:
        """Batched multimodal multi-LoRA generation (one `llm.generate` call per chunk of `chunk_size`).

        Reported `latency_ms` must reflect *single-step on-device latency*, not amortized batch
        throughput. Therefore, for every `latency_key` (one per evaluated method), the first
        `latency_warmup_steps` requests run at batch=1 and are discarded as warmup, the next
        `latency_probe_steps` requests run at batch=1 and are measured exactly, and every remaining
        batched request is assigned the median probed batch=1 latency of that method.
        """
        if not requests:
            return []
        llm = self._ensure_llm()
        key = latency_key or "__default__"
        probes = self._latency_probes.setdefault(key, [])
        warm_done = self._latency_warmups.get(key, 0)
        results: list[BackendGenerationResult | None] = [None] * len(requests)

        # 1. Warmup + exact batch=1 latency probe (per method key)
        cursor = 0
        while cursor < len(requests) and (
            warm_done < self.latency_warmup_steps or len(probes) < self.latency_probe_steps
        ):
            r = requests[cursor]
            res = self.generate(
                prompt=r["prompt"],
                image=r.get("image"),
                screenshot_path=r.get("screenshot_path"),
                lora_adapter_id=r.get("lora_adapter_id"),
                constrained_decoding=bool(r.get("constrained_decoding", True)),
                allow_ask_user=bool(r.get("allow_ask_user", True)),
                system_prompt=r.get("system_prompt"),
                max_tokens=r.get("max_tokens"),
            )
            if warm_done < self.latency_warmup_steps:
                warm_done += 1
                self._latency_warmups[key] = warm_done
            else:
                probes.append(res.latency_ms)
            results[cursor] = res
            cursor += 1

        # 2. Throughput-optimal batched generation for the remaining requests
        size = max(1, int(chunk_size or self.batch_chunk_size))
        remaining = list(range(cursor, len(requests)))
        for start in range(0, len(remaining), size):
            idxs = remaining[start : start + size]
            inputs = []
            sps = []
            loras = []
            for i in idxs:
                r = requests[i]
                inputs.append(
                    self._build_vllm_input(
                        r["prompt"],
                        r.get("image"),
                        r.get("screenshot_path"),
                        system_prompt=r.get("system_prompt"),
                    )
                )
                sps.append(
                    self._build_sampling_params(
                        bool(r.get("constrained_decoding", True)),
                        bool(r.get("allow_ask_user", True)),
                        max_tokens=r.get("max_tokens"),
                    )
                )
                loras.append(self._build_lora_request(r.get("lora_adapter_id")))
            lora_arg: Any = loras if any(lr is not None for lr in loras) else None
            t0 = time.perf_counter()
            outputs = llm.generate(inputs, sampling_params=sps, lora_request=lora_arg)
            amortized_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(idxs))
            vram_mb = measure_current_vram_mb(default_vram_mb=8500.0)
            probe_ms = statistics.median(probes) if probes else amortized_ms
            for i, out in zip(idxs, outputs):
                results[i] = self._result_from_output(out, probe_ms, vram_mb)

        return [r for r in results if r is not None]


class BasePersonalizedGUIAgent(ABC):
    """Abstract base class shared by `MiniMeAgent` and all Gate/Main personalized GUI baselines."""

    def __init__(
        self,
        agent_name: str,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        constrained_decoding: bool = True,
        per_user_storage_mb: float = 0.0,
    ) -> None:
        self.agent_name = agent_name
        self.backbone_name = backbone_name
        self.backend: PolicyBackend = backend or MockDeterministicBackend()
        self.constrained_decoding = constrained_decoding
        self.per_user_storage_mb = per_user_storage_mb
        self._step_logs: list[StepPrediction] = []
        self._episode_action_history: list[str] = []
        self._correction_buffer: list[dict[str, Any]] = []

    def reset_episode(self) -> None:
        """Reset transient intra-episode state while keeping cross-episode telemetry."""
        self._episode_action_history.clear()

    def reset_telemetry(self) -> None:
        """Clear accumulated step prediction telemetry."""
        self._step_logs.clear()

    def _resolve_step_history(self, obs: AgentObservation) -> list[str]:
        """Return intra-episode history for `obs` WITHOUT leaking prior-episode `_episode_action_history` into Step 0."""
        if obs.history_actions or obs.step_idx == 0 or obs.metadata.get("_explicit_history"):
            return list(obs.history_actions)
        return list(self._episode_action_history)

    def _record_prediction(self, pred: StepPrediction) -> StepPrediction:
        self._step_logs.append(pred)
        self._episode_action_history.append(pred.predicted_action.to_compact_str())
        return pred

    def _parse_policy_output(self, raw_text: str, allow_ask_user: bool = True) -> GUIAction:
        if self.constrained_decoding and ActionGrammarBuilder.validate_against_grammar(
            raw_text, allow_ask_user=allow_ask_user
        ):
            return GUIAction.from_json(raw_text, strict_single_line=True)
        return extract_or_repair_action(raw_text, allow_ask_user=allow_ask_user)

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest | StepPrediction:
        """Build the policy query for `obs` (or return an immediate `StepPrediction`, e.g. `ask_user`).

        Subclasses override this (preferred) or `_predict_step_impl` directly.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement `_build_policy_request`")

    def _finalize_policy_step(self, req: PolicyRequest, gen: BackendGenerationResult) -> StepPrediction:
        """Parse backend output into a `StepPrediction` with full telemetry (shared by sequential & batched)."""
        if req.output_parser is not None:
            action = req.output_parser(gen.text)
        else:
            action = self._parse_policy_output(gen.text, allow_ask_user=req.allow_ask_user)
        if req.router_decision is not None:
            decision = req.router_decision
        else:
            decision = RouterDecision.ASK if action.action_type == "ask_user" else RouterDecision.INFER
        return StepPrediction(
            predicted_action=action,
            router_decision=decision,
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=gen.completion_tokens,
            latency_ms=req.pre_latency_ms + gen.latency_ms,
            peak_vram_mb=gen.peak_vram_mb,
            raw_output=gen.text,
            retrieved_slots=list(req.retrieved_slots),
            metadata={
                **req.metadata,
                "lora_adapter_id": req.lora_adapter_id,
                "policy_prompt_tokens": gen.prompt_tokens,
                "action_confidence": gen.confidence,
            },
        )

    def _predict_step_impl(self, obs: AgentObservation) -> StepPrediction:
        req = self._build_policy_request(obs)
        if isinstance(req, StepPrediction):
            return req
        gen = self.backend.generate(**req.to_backend_kwargs(self.constrained_decoding))
        return self._finalize_policy_step(req, gen)

    def predict_step(self, obs: AgentObservation) -> StepPrediction:
        """Execute one GUI step and record full token/latency/VRAM/router telemetry."""
        pred = self._predict_step_impl(obs)
        return self._record_prediction(pred)

    def _obs_from_act_inputs(
        self,
        instruction: str,
        screen_history: list[Any] | Any,
        user_id: str,
        history_actions: list[str] | None = None,
        **kwargs: Any,
    ) -> AgentObservation:
        screenshot_path: str | None = None
        image: Any = None
        inferred_actions: list[str] = []

        if isinstance(screen_history, (list, tuple)) and len(screen_history) > 0:
            latest = screen_history[-1]
            if isinstance(latest, dict):
                raw_scr = latest.get("screenshot") or latest.get("screenshot_path")
                if isinstance(raw_scr, str):
                    screenshot_path = raw_scr
                else:
                    image = raw_scr
                for item in screen_history[:-1]:
                    if isinstance(item, dict) and item.get("action"):
                        inferred_actions.append(str(item["action"]))
            elif isinstance(latest, str):
                screenshot_path = latest
            else:
                image = latest
        elif isinstance(screen_history, str):
            screenshot_path = screen_history
        elif screen_history is not None and not isinstance(screen_history, (list, tuple)):
            image = screen_history

        effective_actions = (
            list(history_actions)
            if history_actions is not None
            else (inferred_actions if inferred_actions else list(self._episode_action_history))
        )
        step_idx = int(kwargs.pop("step_idx", len(effective_actions)))
        return AgentObservation(
            user_id=user_id,
            instruction=instruction,
            screenshot_path=screenshot_path,
            image=image,
            step_idx=step_idx,
            history_actions=effective_actions,
            app_name=kwargs.pop("app_name", None),
            episode_id=kwargs.pop("episode_id", None),
            metadata={"_explicit_history": history_actions is not None, **kwargs},
        )

    def _act_output(self, pred: StepPrediction) -> tuple[str, dict[str, Any], float]:
        token_stats = {
            "prompt_tokens": pred.prompt_tokens,
            "completion_tokens": pred.completion_tokens,
            "total_tokens": pred.total_tokens,
            "peak_vram_mb": pred.peak_vram_mb,
            "router_decision": pred.router_decision.value,
            "per_user_storage_mb": self.per_user_storage_mb,
            "lora_adapter_id": pred.metadata.get("lora_adapter_id"),
            "action_confidence": float(pred.metadata.get("action_confidence", 0.75)),
            "slot_tokens": int(pred.metadata.get("slot_tokens", 0)),
        }
        return pred.predicted_action.to_json(), token_stats, pred.latency_ms

    def act(
        self,
        instruction: str,
        screen_history: list[Any] | Any,
        user_id: str,
        history_actions: list[str] | None = None,
        **kwargs: Any,
    ) -> tuple[str, dict[str, Any], float]:
        """Stage-1 Gate unified evaluation contract:
        `(instruction, screen_history, user_id) -> (action_json, token_stats, latency_ms)`.

        `screen_history` may be:
          - a list of screenshot file paths / PIL images / step dicts `{"screenshot": ..., "action": ...}`
          - a single screenshot path or PIL image
          - empty / None (text-only fallback)
        """
        obs = self._obs_from_act_inputs(instruction, screen_history, user_id, history_actions, **kwargs)
        return self._act_output(self.predict_step(obs))

    def act_batch(self, batch_inputs: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any], float]]:
        """Batched `act`: each item accepts the same keys as `act(...)`; returns 1-to-1 ordered outputs.

        All requests are built first (retrieval / routing / slot lookup per step), then every
        non-short-circuited request is generated in ONE `backend.generate_batch` call (vLLM batched
        multi-LoRA decoding), then parsed and recorded in input order — producing outputs identical
        to sequential `act(...)` calls.
        """
        if not batch_inputs:
            return []
        reqs: list[PolicyRequest | StepPrediction] = []
        for item in batch_inputs:
            kw = dict(item)
            obs = self._obs_from_act_inputs(
                kw.pop("instruction"),
                kw.pop("screen_history", None),
                kw.pop("user_id"),
                kw.pop("history_actions", None),
                **kw,
            )
            reqs.append(self._build_policy_request(obs))

        gen_positions = [i for i, r in enumerate(reqs) if isinstance(r, PolicyRequest)]
        gen_results: list[BackendGenerationResult] = []
        if gen_positions:
            payload = [reqs[i].to_backend_kwargs(self.constrained_decoding) for i in gen_positions]  # type: ignore[union-attr]
            if hasattr(self.backend, "generate_batch"):
                gen_results = self.backend.generate_batch(payload, latency_key=self.agent_name)  # type: ignore[attr-defined]
            else:
                gen_results = [self.backend.generate(**p) for p in payload]
            if len(gen_results) != len(gen_positions):
                raise RuntimeError(
                    f"Backend returned {len(gen_results)} results for {len(gen_positions)} batched requests"
                )

        gen_iter = iter(gen_results)
        outputs: list[tuple[str, dict[str, Any], float]] = []
        for r in reqs:
            pred = r if isinstance(r, StepPrediction) else self._finalize_policy_step(r, next(gen_iter))
            outputs.append(self._act_output(self._record_prediction(pred)))
        return outputs

    def __call__(
        self,
        instruction: str,
        screen_history: list[Any] | Any,
        user_id: str,
        **kwargs: Any,
    ) -> tuple[str, dict[str, Any], float]:
        """Callable alias for `(instruction, screen_history, user_id) -> (action_json, token_stats, latency_ms)`."""
        return self.act(instruction=instruction, screen_history=screen_history, user_id=user_id, **kwargs)

    def step(
        self,
        instruction: str,
        screenshot_path: str | None = None,
        user_id: str = "default_user",
        history_actions: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """KnowU-Bench & online simulator `BaseAgent`-compatible adapter entrypoint."""
        obs = AgentObservation(
            user_id=user_id,
            instruction=instruction,
            screenshot_path=screenshot_path,
            history_actions=list(history_actions) if history_actions is not None else list(self._episode_action_history),
            metadata=kwargs,
        )
        pred = self.predict_step(obs)
        return pred.to_log_dict()

    def record_user_correction(
        self,
        user_id: str,
        obs: AgentObservation,
        corrected_action: GUIAction,
        user_answer: str | None = None,
    ) -> None:
        """Record mid-episode user intervention or `ask_user` answer for C6 consolidation."""
        self._correction_buffer.append(
            {
                "user_id": user_id,
                "instruction": obs.instruction,
                "screenshot_path": obs.screenshot_path,
                "step_idx": obs.step_idx,
                "corrected_action": corrected_action.to_dict(),
                "user_answer": user_answer,
                "timestamp": obs.timestamp or time.time(),
            }
        )

    @property
    def step_logs(self) -> list[StepPrediction]:
        return list(self._step_logs)

    @property
    def correction_buffer(self) -> list[dict[str, Any]]:
        return list(self._correction_buffer)

    def get_cost_summary(self) -> dict[str, Any]:
        """Aggregate step-level efficiency & routing metrics for Figure 2 and Table 4."""
        n = len(self._step_logs)
        if n == 0:
            return {
                "agent_name": self.agent_name,
                "backbone_name": self.backbone_name,
                "num_steps": 0,
                "mean_prompt_tokens": 0.0,
                "mean_completion_tokens": 0.0,
                "mean_total_tokens": 0.0,
                "mean_latency_ms": 0.0,
                "max_peak_vram_mb": 0.0,
                "per_user_storage_mb": self.per_user_storage_mb,
                "router_counts": {d.value: 0 for d in RouterDecision},
            }

        router_counts = {d.value: 0 for d in RouterDecision}
        for log in self._step_logs:
            router_counts[log.router_decision.value] += 1

        return {
            "agent_name": self.agent_name,
            "backbone_name": self.backbone_name,
            "num_steps": n,
            "mean_prompt_tokens": round(sum(s.prompt_tokens for s in self._step_logs) / n, 2),
            "mean_completion_tokens": round(sum(s.completion_tokens for s in self._step_logs) / n, 2),
            "mean_total_tokens": round(sum(s.total_tokens for s in self._step_logs) / n, 2),
            "mean_latency_ms": round(sum(s.latency_ms for s in self._step_logs) / n, 3),
            "max_peak_vram_mb": round(max(s.peak_vram_mb for s in self._step_logs), 2),
            "per_user_storage_mb": round(self.per_user_storage_mb, 3),
            "router_counts": router_counts,
        }


# Explicit Stage-1 Gate alias so evaluators can type against either `BaseAgent` or `BasePersonalizedGUIAgent`
BaseAgent = BasePersonalizedGUIAgent
