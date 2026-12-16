"""C2 Personalized Hindsight Relabeling Pipeline & Teacher Slot-Leakage Verification Loop.

Rewrites raw user GUI episodes into three supervision targets using a local 32B VLM teacher:
  1. `vague_instruction` (`~x`): Natural under-specified user request omitting personal slots.
  2. `explicit_instruction` (`x^{exp}`): Slot-complete instruction for auxiliary loss & ablation.
  3. `principle_statements`: Cross-episode habit inductions preventing multi-round collapse.

Ground-truth actions (`ground_truth_actions`) are ALWAYS copied verbatim from the user's real log;
the teacher NEVER generates synthetic action trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Callable

from minime.agent.schema import GUIAction, parse_action
from minime.relabel.fact_slots import FactSlotStore
from minime.relabel.prompts import (
    CROSS_EPISODE_PRINCIPLE_PROMPT,
    FACT_SLOT_EXTRACTION_PROMPT,
    SLOT_LEAKAGE_VERIFICATION_PROMPT,
    VAGUE_AND_EXPLICIT_RELABEL_SYSTEM_PROMPT,
    VAGUE_AND_EXPLICIT_RELABEL_USER_TEMPLATE,
)


@dataclass
class RawUserEpisode:
    """Normalized input episode from `minime.data` (AndroidIntent / FingerTip-20K)."""

    user_id: str
    episode_id: str
    app_name: str
    actions: list[GUIAction | dict[str, Any] | str]
    screenshots: list[str] = field(default_factory=list)
    instruction_orig: str = ""
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def normalized_actions(self) -> list[GUIAction]:
        return [parse_action(a) for a in self.actions]


@dataclass
class RelabeledEpisode:
    """C2 relabeled episode preserving ground-truth user actions and teacher self-verification status."""

    user_id: str
    episode_id: str
    app_name: str
    vague_instruction: str
    explicit_instruction: str
    preference_slots_omitted: list[str]
    preference_category: str
    ground_truth_actions: list[GUIAction]
    screenshots: list[str] = field(default_factory=list)
    principle_statements: list[str] = field(default_factory=list)
    extracted_facts: list[dict[str, Any]] = field(default_factory=list)
    leakage_passed: bool = True
    rewrite_attempts: int = 0
    timestamp: float = 0.0
    raw_instruction: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = {
            "user_id": self.user_id,
            "episode_id": self.episode_id,
            "app_name": self.app_name,
            "vague_instruction": self.vague_instruction,
            "explicit_instruction": self.explicit_instruction,
            "preference_slots_omitted": self.preference_slots_omitted,
            "preference_category": self.preference_category,
            "ground_truth_actions": [a.to_dict() for a in self.ground_truth_actions],
            "screenshots": self.screenshots,
            "principle_statements": self.principle_statements,
            "extracted_facts": self.extracted_facts,
            "leakage_passed": self.leakage_passed,
            "rewrite_attempts": self.rewrite_attempts,
            "timestamp": self.timestamp,
        }
        if self.raw_instruction:
            out["raw_instruction"] = self.raw_instruction
        return out


class SlotLeakageVerifier:
    """Hybrid deterministic + teacher-LLM slot-leakage detector and iterative de-leaking rewriter."""

    @staticmethod
    def detect_lexical_leakage(vague_instruction: str, omitted_slots: list[str]) -> list[str]:
        """Deterministically flag any omitted personal slot value appearing in `vague_instruction`."""
        vague_lower = vague_instruction.lower()
        leaked: list[str] = []
        for slot_val in omitted_slots:
            term = slot_val.strip()
            if len(term) < 2:
                continue
            if term.lower() in vague_lower:
                leaked.append(term)
        return leaked

    @staticmethod
    def scrub_leaked_terms_fallback(vague_instruction: str, leaked_terms: list[str]) -> str:
        """Deterministic fallback de-leaking rewrite when teacher rewrite still leaves a slot token."""
        rewritten = vague_instruction
        for term in sorted(leaked_terms, key=len, reverse=True):
            pattern = re.compile(re.escape(term), flags=re.IGNORECASE)
            rewritten = pattern.sub("my usual choice", rewritten)
        rewritten = re.sub(r"\s+", " ", rewritten).strip()
        return rewritten or "Help me complete my usual task"

    @classmethod
    def verify_and_rewrite(
        cls,
        vague_instruction: str,
        explicit_instruction: str,
        omitted_slots: list[str],
        teacher_fn: Callable[[str], str] | None = None,
        max_rewrites: int = 3,
    ) -> tuple[str, bool, int]:
        """Run self-verification loop (`max_rewrites`) until `vague_instruction` leaks zero slots."""
        current = vague_instruction.strip()
        attempts = 0

        for _ in range(max_rewrites):
            lex_leaked = cls.detect_lexical_leakage(current, omitted_slots)
            teacher_leaked: list[str] = []
            teacher_rewrite: str | None = None

            if teacher_fn is not None:
                prompt = SLOT_LEAKAGE_VERIFICATION_PROMPT.format(
                    explicit_instruction=explicit_instruction,
                    omitted_slots_json=json.dumps(omitted_slots, ensure_ascii=False),
                    vague_instruction=current,
                )
                raw_resp = teacher_fn(prompt)
                parsed = _safe_parse_json_dict(raw_resp)
                if parsed.get("leaked") is True:
                    teacher_leaked = [str(x) for x in parsed.get("leaked_terms", [])]
                    cand = str(parsed.get("rewritten_vague_instruction", "")).strip()
                    if cand:
                        teacher_rewrite = cand

            all_leaked = list(dict.fromkeys(lex_leaked + teacher_leaked))
            if not all_leaked:
                return current, True, attempts

            attempts += 1
            if teacher_rewrite and not cls.detect_lexical_leakage(teacher_rewrite, omitted_slots):
                current = teacher_rewrite
            else:
                current = cls.scrub_leaked_terms_fallback(current, all_leaked)

        final_leaked = cls.detect_lexical_leakage(current, omitted_slots)
        return current, len(final_leaked) == 0, attempts


def _safe_parse_json_dict(raw_text: str) -> dict[str, Any]:
    if not raw_text:
        return {}
    # Strip optional reasoning `<think>...</think>` blocks emitted by Qwen3 models
    stripped = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


def summarize_trajectory_for_teacher(actions: list[GUIAction]) -> str:
    lines = []
    for idx, act in enumerate(actions):
        lines.append(f"  Step {idx + 1}: {act.to_compact_str()}")
    return "\n".join(lines) if lines else "  (empty)"


class VLLMTeacherClient:
    """Batch vLLM wrapper for QuantTrio/Qwen3-VL-32B-Instruct-AWQ / Qwen3-VL-8B-Instruct."""

    def __init__(
        self,
        model_name_or_path: str = "QuantTrio/Qwen3-VL-32B-Instruct-AWQ",
        gpu_memory_utilization: float = 0.65,
        max_model_len: int = 8192,
        max_tokens: int = 512,
        llm_instance: Any = None,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.max_tokens = max_tokens
        self._llm = llm_instance

    def _ensure_llm(self) -> Any:
        if self._llm is not None:
            return self._llm
        from vllm import LLM  # type: ignore

        self._llm = LLM(
            model=self.model_name_or_path,
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=self.max_model_len,
            limit_mm_per_prompt={"image": 0, "video": 0},
            trust_remote_code=True,
        )
        return self._llm

    @staticmethod
    def _wrap_chatml(prompt: str) -> str:
        if "<|im_start|>" in prompt:
            return prompt
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    def generate_batch(self, prompts: list[str]) -> list[str]:
        if not prompts:
            return []
        from vllm import SamplingParams  # type: ignore

        llm = self._ensure_llm()
        sp = SamplingParams(temperature=0.1, max_tokens=self.max_tokens)
        formatted = [self._wrap_chatml(p) for p in prompts]
        outputs = llm.generate(formatted, sampling_params=sp)
        return [o.outputs[0].text.strip() for o in outputs]

    def __call__(self, prompt: str) -> str:
        return self.generate_batch([prompt])[0]


class HindsightRelabelRunner:
    """Orchestrates C2 hindsight relabeling, slot-leakage verification, principles, and C4 slot extraction."""

    def __init__(
        self,
        teacher_fn: Callable[[str], str] | None = None,
        batch_teacher_fn: Callable[[list[str]], list[str]] | None = None,
        max_leakage_rewrites: int = 3,
    ) -> None:
        self.teacher_fn = teacher_fn
        self.batch_teacher_fn = batch_teacher_fn
        self.max_leakage_rewrites = max_leakage_rewrites

    def _call_teacher_batch(self, prompts: list[str]) -> list[str]:
        if self.batch_teacher_fn is not None:
            return self.batch_teacher_fn(prompts)
        if self.teacher_fn is not None:
            return [self.teacher_fn(p) for p in prompts]
        raise RuntimeError("HindsightRelabelRunner requires either `teacher_fn` or `batch_teacher_fn`")

    def _call_teacher_single(self, prompt: str) -> str:
        if self.teacher_fn is not None:
            return self.teacher_fn(prompt)
        if self.batch_teacher_fn is not None:
            return self.batch_teacher_fn([prompt])[0]
        raise RuntimeError("HindsightRelabelRunner requires either `teacher_fn` or `batch_teacher_fn`")

    def relabel_episodes(
        self,
        episodes: list[RawUserEpisode],
        induce_principles: bool = True,
        extract_facts: bool = True,
    ) -> tuple[list[RelabeledEpisode], dict[str, FactSlotStore]]:
        """Batch-relabel user episodes while strictly preserving ground-truth user actions."""
        if not episodes:
            return [], {}

        # 1. Build relabel prompts and run batch generation
        relabel_prompts: list[str] = []
        norm_action_lists: list[list[GUIAction]] = []
        for ep in episodes:
            gt_actions = ep.normalized_actions()
            norm_action_lists.append(gt_actions)
            user_prompt = VAGUE_AND_EXPLICIT_RELABEL_USER_TEMPLATE.format(
                user_id=ep.user_id,
                episode_id=ep.episode_id,
                app_name=ep.app_name,
                raw_instruction=ep.instruction_orig or "(none)",
                trajectory_summary=summarize_trajectory_for_teacher(gt_actions),
            )
            relabel_prompts.append(f"{VAGUE_AND_EXPLICIT_RELABEL_SYSTEM_PROMPT}\n\n{user_prompt}")

        raw_relabel_outputs = self._call_teacher_batch(relabel_prompts)

        relabeled: list[RelabeledEpisode] = []
        fact_stores: dict[str, FactSlotStore] = {}

        # 2. Parse initial relabel outputs
        n_eps = len(episodes)
        explicit_insts: list[str] = []
        vague_insts: list[str] = []
        omitted_slots_list: list[list[str]] = []
        pref_cats: list[str] = []

        for ep, raw_out in zip(episodes, raw_relabel_outputs):
            parsed = _safe_parse_json_dict(raw_out)
            explicit_insts.append(str(parsed.get("explicit_instruction") or ep.instruction_orig or "Complete task").strip())
            vague_insts.append(str(parsed.get("vague_instruction") or "Complete my usual task").strip())
            omitted_slots_list.append([str(s) for s in parsed.get("preference_slots_omitted", []) if str(s).strip()])
            pref_cats.append(str(parsed.get("preference_category") or "process_habit").strip())

        # 3. Batched slot-leakage verification & rewrite loop across all active episodes
        rewrite_attempts = [0] * n_eps
        active_indices = list(range(n_eps))
        for _ in range(self.max_leakage_rewrites):
            if not active_indices:
                break
            verify_prompts = [
                SLOT_LEAKAGE_VERIFICATION_PROMPT.format(
                    explicit_instruction=explicit_insts[i],
                    omitted_slots_json=json.dumps(omitted_slots_list[i], ensure_ascii=False),
                    vague_instruction=vague_insts[i],
                )
                for i in active_indices
            ]
            verify_resps = self._call_teacher_batch(verify_prompts)
            next_active: list[int] = []
            for idx_in_eps, raw_v in zip(active_indices, verify_resps):
                lex_leaked = SlotLeakageVerifier.detect_lexical_leakage(
                    vague_insts[idx_in_eps], omitted_slots_list[idx_in_eps]
                )
                v_parsed = _safe_parse_json_dict(raw_v)
                teacher_leaked = (
                    [str(x) for x in v_parsed.get("leaked_terms", [])]
                    if v_parsed.get("leaked") is True
                    else []
                )
                all_leaked = list(dict.fromkeys(lex_leaked + teacher_leaked))
                if not all_leaked:
                    continue

                rewrite_attempts[idx_in_eps] += 1
                cand = str(v_parsed.get("rewritten_vague_instruction", "")).strip()
                if cand and not SlotLeakageVerifier.detect_lexical_leakage(cand, omitted_slots_list[idx_in_eps]):
                    vague_insts[idx_in_eps] = cand
                else:
                    vague_insts[idx_in_eps] = SlotLeakageVerifier.scrub_leaked_terms_fallback(
                        vague_insts[idx_in_eps], all_leaked
                    )
                next_active.append(idx_in_eps)
            active_indices = next_active

        leakage_passed = [
            len(SlotLeakageVerifier.detect_lexical_leakage(vague_insts[i], omitted_slots_list[i])) == 0
            for i in range(n_eps)
        ]

        # 4. Batched C4 explicit fact extraction across all episodes in ONE teacher batch call
        extracted_facts_per_ep: list[list[dict[str, Any]]] = [[] for _ in range(n_eps)]
        if extract_facts:
            fact_prompts: list[str] = []
            for i, (ep, gt_actions) in enumerate(zip(episodes, norm_action_lists)):
                typed_texts = [a.text for a in gt_actions if a.action_type == "type" and a.text]
                fact_prompts.append(
                    FACT_SLOT_EXTRACTION_PROMPT.format(
                        user_id=ep.user_id,
                        episode_id=ep.episode_id,
                        timestamp=ep.timestamp,
                        app_name=ep.app_name,
                        explicit_instruction=explicit_insts[i],
                        typed_and_ui_summary=", ".join(typed_texts) if typed_texts else "(no text typed)",
                    )
                )
            fact_resps = self._call_teacher_batch(fact_prompts)
            for i, (ep, raw_f) in enumerate(zip(episodes, fact_resps)):
                f_parsed = _safe_parse_json_dict(raw_f)
                raw_facts = f_parsed.get("facts", [])
                if isinstance(raw_facts, list):
                    extracted_facts_per_ep[i] = [f for f in raw_facts if isinstance(f, dict)]
                store = fact_stores.setdefault(ep.user_id, FactSlotStore(user_id=ep.user_id))
                store.bulk_ingest_extracted_facts(
                    extracted_facts_per_ep[i], episode_id=ep.episode_id, timestamp=ep.timestamp
                )

        # Ground-truth actions are ALWAYS preserved identically from `ep`!
        for i, (ep, gt_actions) in enumerate(zip(episodes, norm_action_lists)):
            relabeled.append(
                RelabeledEpisode(
                    user_id=ep.user_id,
                    episode_id=ep.episode_id,
                    app_name=ep.app_name,
                    vague_instruction=vague_insts[i],
                    explicit_instruction=explicit_insts[i],
                    preference_slots_omitted=omitted_slots_list[i],
                    preference_category=pref_cats[i],
                    ground_truth_actions=list(gt_actions),
                    screenshots=list(ep.screenshots),
                    extracted_facts=extracted_facts_per_ep[i],
                    leakage_passed=leakage_passed[i],
                    rewrite_attempts=rewrite_attempts[i],
                    timestamp=ep.timestamp,
                    raw_instruction=ep.instruction_orig,
                )
            )

        # 5. Batched cross-episode principle induction per user (2606.04703 anti-collapse recipe)
        if induce_principles:
            by_user: dict[str, list[RelabeledEpisode]] = {}
            for rep in relabeled:
                by_user.setdefault(rep.user_id, []).append(rep)

            ordered_uids = list(by_user.keys())
            prin_prompts = []
            for uid in ordered_uids:
                user_eps = by_user[uid]
                digest_lines = [
                    f"- [{e.app_name}] vague={e.vague_instruction!r} -> explicit={e.explicit_instruction!r}"
                    for e in user_eps[:25]
                ]
                prin_prompts.append(
                    CROSS_EPISODE_PRINCIPLE_PROMPT.format(
                        user_id=uid,
                        episodes_digest="\n".join(digest_lines),
                    )
                )
            prin_resps = self._call_teacher_batch(prin_prompts)
            for uid, raw_p in zip(ordered_uids, prin_resps):
                prin_resp = _safe_parse_json_dict(raw_p)
                principles = [str(p).strip() for p in prin_resp.get("principles", []) if str(p).strip()]
                for e in by_user[uid]:
                    e.principle_statements = list(principles)

        return relabeled, fact_stores
