"""MiniMe Online Inference Pipeline (`MiniMeAgent`).

Implements the constant-context online architecture from Pages 7-10 of the MiniMe proposal:
  1. C5 Evidence Router inspects user instruction + router-only log evidence + C4 FactSlotStore
     to predict `RouterDecision` in {`infer`, `slot`, `ask`}.
  2. If `allow_ask_short_circuit=True` and `router_decision == ask` on step 0: immediately emits
     `ask_user(question)` without invoking the VLM policy; user's answer updates C4 FactSlotStore
     and C6 correction buffer. (In offline non-interactive execution eval such as `AndroidIntent`,
     `allow_ask_short_circuit=False` prevents unanswerable `ask_user` turns while keeping C5 active
     for telemetry and `slot` vs `infer` routing.)
  3. Retrieves top-k explicit C4 fact slots strictly bounded by `max_slot_tokens <= 256`, combines
     them with ONLY the current screenshot and last 2 action texts (`max_history_actions = 2`,
     NEVER leaking ground-truth target `app_name`!), and runs `Base + C1 + C3 Per-User LoRA`
     with constrained JSON decoding (`[0, 1000]` coordinates).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time
from typing import TYPE_CHECKING, Any, Sequence

from minime.agent.base import (
    AgentObservation,
    BasePersonalizedGUIAgent,
    PolicyBackend,
    PolicyRequest,
    StepPrediction,
    estimate_text_tokens,
)
from minime.agent.schema import GUIAction, RouterDecision

if TYPE_CHECKING:
    from minime.ask.router import AskEvidenceRouter
    from minime.relabel.fact_slots import FactSlotStore


SYSTEM_POLICY_PROMPT = (
    "You are MiniMe, an on-device personalized mobile GUI agent. "
    "Output ONLY a single-line JSON GUI action in normalized [0, 1000] coordinates."
)

FALLBACK_POLICIES: tuple[str, ...] = ("none", "val_select")
CANDIDATE_FALLBACK_SCALES: tuple[float, ...] = (0.0, 0.5, 1.0)


def format_lora_scale_tag(scale: float) -> str:
    """Canonical short tag for scaled LoRA adapter IDs (e.g. `0.5 -> 's05'`, `1.0 -> 's10'`)."""
    pct = int(round(float(scale) * 100.0))
    if pct % 10 == 0:
        return f"s{pct // 10:02d}"
    return f"s{pct:03d}"


def create_scaled_lora_adapter_view(
    src_adapter_dir: str | Path,
    dst_adapter_dir: str | Path,
    scale: float = 0.5,
) -> Path:
    """Create a zero-copy scaled PEFT/vLLM LoRA view by scaling `lora_alpha` and symlinking weights.

    Because both PEFT and vLLM apply `LoRA_delta * (lora_alpha / r)`, setting
    `lora_alpha_new = lora_alpha_orig * scale` (e.g., `16 * 0.5 = 8` for `r = 8`) achieves exact
    inference-time `scale * C3` blending in vLLM multi-LoRA serving with zero extra weight storage!
    """
    if scale <= 0.0:
        raise ValueError(f"LoRA view scale must be > 0 (use base C1 directly for s=0.0), got {scale}")

    src_dir = Path(src_adapter_dir)
    cfg_path = src_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Source LoRA adapter_config.json not found at {cfg_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    orig_alpha = float(cfg.get("lora_alpha", 16))
    raw_scaled = orig_alpha * float(scale)
    scaled_alpha: int | float = (
        int(round(raw_scaled)) if abs(raw_scaled - round(raw_scaled)) < 1e-9 else round(raw_scaled, 6)
    )
    cfg["lora_alpha"] = scaled_alpha

    dst_dir = Path(dst_adapter_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    pid_tag = f".tmp.{os.getpid()}"
    tmp_cfg = dst_dir / f"adapter_config.json{pid_tag}"
    tmp_cfg.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(str(tmp_cfg), str(dst_dir / "adapter_config.json"))

    for item in src_dir.iterdir():
        if item.name == "adapter_config.json" or item.name.startswith(".tmp.") or not item.is_file():
            continue
        dst_item = dst_dir / item.name
        target_resolved = item.resolve()
        if dst_item.exists() and dst_item.resolve() == target_resolved:
            continue
        tmp_item = dst_dir / f"{item.name}{pid_tag}"
        if tmp_item.exists() or tmp_item.is_symlink():
            tmp_item.unlink()
        try:
            os.symlink(str(target_resolved), str(tmp_item))
            os.replace(str(tmp_item), str(dst_item))
        except OSError:
            if tmp_item.exists() or tmp_item.is_symlink():
                tmp_item.unlink(missing_ok=True)
            if not (dst_item.exists() and dst_item.resolve() == target_resolved):
                shutil.copy2(str(item), str(dst_item))

    return dst_dir


def select_per_user_fallback_scale(
    val_csr_by_scale: dict[float, float],
    candidate_scales: Sequence[float] = CANDIDATE_FALLBACK_SCALES,
    min_improvement_eps: float = 1e-9,
) -> float:
    """Select per-user LoRA scale `s in {0.0, 0.5, 1.0}` strictly from validation CSR (`S2.4`).

    Uses deterministic conservative tie-breaking (`0.0 > 0.5 > 1.0`): higher LoRA weight scale is
    selected ONLY when it strictly improves `val` CSR over smaller scales (`C1` baseline `s=0.0`).
    """
    ordered = sorted(float(s) for s in candidate_scales)
    if not ordered:
        raise ValueError("candidate_scales must be non-empty")

    available: list[tuple[float, float]] = []
    for s in ordered:
        matched_val: float | None = None
        for k, v in val_csr_by_scale.items():
            if abs(float(k) - s) < 1e-6:
                matched_val = float(v)
                break
        if matched_val is not None:
            available.append((s, matched_val))

    if not available:
        raise ValueError(f"None of candidate_scales={ordered} found in val_csr_by_scale={val_csr_by_scale!r}")

    best_s, best_csr = available[0]
    for s, csr in available[1:]:
        if csr > best_csr + min_improvement_eps:
            best_s = s
            best_csr = csr
    return best_s


class MiniMeAgent(BasePersonalizedGUIAgent):
    """End-to-end MiniMe personalized GUI agent with O(1) history-invariant policy context."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        router: AskEvidenceRouter | None = None,
        fact_stores: dict[str, FactSlotStore] | None = None,
        max_slot_tokens: int = 256,
        top_k_slots: int = 5,
        max_history_actions: int = 2,
        constrained_decoding: bool = True,
        per_user_storage_mb: float = 14.5,
        use_user_lora: bool = True,
        lora_adapter_prefix: str = "user_lora",
        fallback_policy: str = "none",
        default_lora_scale: float = 1.0,
        user_lora_scales: dict[str, float] | None = None,
        c1_fallback_adapter_id: str | None = None,
        allow_ask_short_circuit: bool = False,
        tokenizer: Any = None,
    ) -> None:
        if max_slot_tokens > 256 or max_slot_tokens < 0:
            raise ValueError(f"MiniMe C4 slot budget must be in [0, 256] tokens, got {max_slot_tokens}")
        if fallback_policy not in FALLBACK_POLICIES:
            raise ValueError(f"fallback_policy must be one of {FALLBACK_POLICIES}, got {fallback_policy!r}")
        if default_lora_scale < 0.0:
            raise ValueError(f"default_lora_scale must be >= 0.0, got {default_lora_scale}")
        super().__init__(
            agent_name="MiniMe",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=per_user_storage_mb,
        )
        self.router = router
        self.fact_stores: dict[str, FactSlotStore] = dict(fact_stores or {})
        self.max_slot_tokens = max_slot_tokens
        self.top_k_slots = top_k_slots
        self.max_history_actions = max_history_actions
        self.use_user_lora = use_user_lora
        self.lora_adapter_prefix = lora_adapter_prefix
        self.fallback_policy = fallback_policy
        self.default_lora_scale = float(default_lora_scale)
        self.user_lora_scales: dict[str, float] = {
            str(k): float(v) for k, v in (user_lora_scales or {}).items()
        }
        self.c1_fallback_adapter_id = c1_fallback_adapter_id
        self.allow_ask_short_circuit = allow_ask_short_circuit
        self.tokenizer = tokenizer

    def resolve_user_lora_scale(self, user_id: str) -> float:
        """Resolve effective C3 LoRA scale `s` for `user_id` (`0.0` when `use_user_lora=False`)."""
        if not self.use_user_lora:
            return 0.0
        uid = str(user_id)
        if self.fallback_policy == "val_select" and uid in self.user_lora_scales:
            return float(self.user_lora_scales[uid])
        return self.default_lora_scale

    def resolve_lora_adapter_id(self, user_id: str) -> str | None:
        """Map `(user_id, scale)` to vLLM multi-LoRA adapter ID (`None` for C1-merged `s=0.0`)."""
        if not self.use_user_lora:
            return self.c1_fallback_adapter_id if self.c1_fallback_adapter_id is not None else "c1_shared_lora"
        scale = self.resolve_user_lora_scale(user_id)
        if scale <= 0.0:
            return self.c1_fallback_adapter_id
        if abs(scale - 1.0) < 1e-6:
            return f"{self.lora_adapter_prefix}::{user_id}"
        return f"{self.lora_adapter_prefix}_{format_lora_scale_tag(scale)}::{user_id}"

    def register_fact_store(self, user_id: str, store: FactSlotStore) -> None:
        self.fact_stores[user_id] = store

    def get_or_create_fact_store(self, user_id: str) -> FactSlotStore:
        if user_id not in self.fact_stores:
            from minime.relabel.fact_slots import FactSlotStore

            self.fact_stores[user_id] = FactSlotStore(user_id=user_id)
        return self.fact_stores[user_id]

    def handle_user_answer(
        self,
        user_id: str,
        slot_key: str,
        slot_value: str,
        obs: AgentObservation | None = None,
        category: str = "user_clarification",
    ) -> None:
        """Write user's `ask_user` answer into C4 FactSlotStore and C6 consolidation buffer."""
        store = self.get_or_create_fact_store(user_id)
        store.upsert(
            key=slot_key,
            value=slot_value,
            category=category,
            confidence=1.0,
            source_episode_id=obs.episode_id if obs else "online_ask",
        )
        if obs is not None:
            self._correction_buffer.append(
                {
                    "user_id": user_id,
                    "instruction": obs.instruction,
                    "slot_key": slot_key,
                    "slot_value": slot_value,
                    "user_answer": f"{slot_key}={slot_value}",
                    "timestamp": obs.timestamp or time.time(),
                }
            )

    def build_policy_prompt(
        self,
        instruction: str,
        slot_block: str,
        recent_actions: list[str],
    ) -> str:
        """Construct the history-length-invariant policy prompt (instruction + <=256 tok slots + last 2 actions).

        NOTE: Ground-truth `app_name` is NEVER included here so Step 0 (`desktop.jpg`) cannot suffer
        target-app oracle leakage; any opened app is visible in `recent_actions` (`open_app(...)`) and the screen.
        """
        recent = recent_actions[-self.max_history_actions :] if self.max_history_actions > 0 else []
        recent_str = " -> ".join(recent) if recent else "None"
        lines = [SYSTEM_POLICY_PROMPT, f"User Instruction: {instruction}"]
        if slot_block:
            lines.append(f"User Fact Slots:\n{slot_block}")
        lines.append(f"Previous {self.max_history_actions} Actions: {recent_str}")
        lines.append("Next Action JSON:")
        return "\n".join(lines)

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest | StepPrediction:
        t_start = time.perf_counter()
        fact_store = self.fact_stores.get(obs.user_id)

        # Stage 1: C5 Evidence Router (evidence stays strictly inside router, NEVER enters policy prompt!)
        router_decision = RouterDecision.INFER
        ask_question = "Could you clarify your preference for this request?"
        router_tokens = 0
        router_meta: dict[str, Any] = {}

        if self.router is not None:
            r_pred = self.router.predict(
                user_id=obs.user_id,
                instruction=obs.instruction,
                fact_store=fact_store,
                step_idx=obs.step_idx,
            )
            router_decision = r_pred.decision
            ask_question = r_pred.clarification_question or ask_question
            router_tokens = r_pred.router_input_tokens
            router_meta = {
                "router_probs": r_pred.probs,
                "router_input_tokens": router_tokens,
                "evidence_count": len(r_pred.evidence_snippets),
            }
        elif (
            fact_store is not None
            and len(fact_store) > 0
            and self.top_k_slots > 0
            and self.max_slot_tokens > 0
        ):
            matched = fact_store.retrieve(
                obs.instruction, top_k=self.top_k_slots, max_tokens=self.max_slot_tokens, tokenizer=self.tokenizer
            )
            if matched:
                router_decision = RouterDecision.SLOT

        # Stage 2: Optional interactive short-circuit to `ask_user(question)` when enabled
        if self.allow_ask_short_circuit and router_decision == RouterDecision.ASK and obs.step_idx == 0:
            ask_action = GUIAction.ask_user(ask_question)
            raw_json = ask_action.to_json()
            comp_tokens = estimate_text_tokens(raw_json, tokenizer=self.tokenizer)
            latency_ms = (time.perf_counter() - t_start) * 1000.0
            return StepPrediction(
                predicted_action=ask_action,
                router_decision=RouterDecision.ASK,
                prompt_tokens=router_tokens,
                completion_tokens=comp_tokens,
                latency_ms=latency_ms,
                peak_vram_mb=420.0,
                raw_output=raw_json,
                retrieved_slots=[],
                metadata={**router_meta, "short_circuited_vlm": True, "lora_adapter_id": None},
            )

        # In non-interactive execution mode (`allow_ask_short_circuit=False`), route to INFER/SLOT
        effective_decision = (
            RouterDecision.INFER
            if (not self.allow_ask_short_circuit and router_decision == RouterDecision.ASK)
            else router_decision
        )

        # Stage 3: Retrieve C4 Explicit Fact Slots strictly capped at <= 256 tokens
        slot_block = ""
        slot_tokens = 0
        retrieved_slot_dicts: list[dict[str, Any]] = []
        if fact_store is not None and self.top_k_slots > 0 and self.max_slot_tokens > 0:
            slot_block, slot_tokens, slots = fact_store.format_for_prompt(
                query=obs.instruction,
                top_k=self.top_k_slots,
                max_tokens=self.max_slot_tokens,
                tokenizer=self.tokenizer,
            )
            retrieved_slot_dicts = [s.to_dict() for s in slots]
            if slots and effective_decision == RouterDecision.INFER and self.router is None:
                effective_decision = RouterDecision.SLOT

        # Stage 4: Constant-context Policy Prompt + Per-User Scaled/Fallback LoRA + Constrained Decoding
        history_source = self._resolve_step_history(obs)
        policy_prompt = self.build_policy_prompt(
            instruction=obs.instruction,
            slot_block=slot_block,
            recent_actions=history_source,
        )
        lora_scale = self.resolve_user_lora_scale(obs.user_id)
        adapter_id = self.resolve_lora_adapter_id(obs.user_id)
        pre_ms = (time.perf_counter() - t_start) * 1000.0

        return PolicyRequest(
            prompt=policy_prompt,
            image=obs.image,
            screenshot_path=obs.screenshot_path,
            lora_adapter_id=adapter_id,
            allow_ask_user=False,
            router_decision=effective_decision,
            retrieved_slots=retrieved_slot_dicts,
            metadata={
                **router_meta,
                "slot_tokens": slot_tokens,
                "history_actions_used": min(len(history_source), self.max_history_actions),
                "lora_scale": lora_scale,
                "fallback_policy": self.fallback_policy,
            },
            pre_latency_ms=pre_ms,
        )
