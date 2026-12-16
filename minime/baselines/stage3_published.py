"""Stage-3 Published Personalized & Proactive GUI Baselines (`S10.3`).

Implements all 8 missing published baselines mandated in `plans/03_Stage3方法改进计划.md` (`S10.3`)
on the controlled `Qwen/Qwen3-VL-4B-Instruct` backbone (plus `8B` reference rows for training-free
methods) using the exact same chronological `train_hist` user histories (`0` `val`/`test` leakage):

  1. `FingerTipOrigTrainer` / `FingerTipOrigAgent` (`arXiv:2507.21071`):
     Global `r=64` LoRA trained per fold strictly on **raw `instruction_orig`** (`0` C2 data).
  2. `TIPOTrainer` / `TIPOAgent` (`arXiv:2604.11259`):
     Raw-instruction SFT init + explicit persona summary + step-intensity-weighted, padding-gated
     trajectory DPO over `(y^+ = user GT action, y^- = unpersonalized shared negative action)`.
  3. `MobileAgentEAgent` (`X-PLUG/MobileAgent`, MIT):
     Self-evolving per-user `Tips` (interaction/app habits) + `Shortcuts` (reusable action macros)
     induced strictly from each user's `train_hist` episodes (`4B` + `8B` ref).
  4. `AWMAgent` (`Agent Workflow Memory`, ICML 2025):
     Offline workflow induction per `(app, intent_cluster)` from each user's `train_hist` + online
     hybrid BM25/dense workflow retrieval (`4B` + `8B` ref).
  5. `IFRQueryRewriterTrainer` / `IFRAgent` (`arXiv:2508.08645`):
     SOP vector library + User Habit Repository + fold-trained 4B LoRA Query Rewriter `W_f`
     rewriting vague Step-0 instructions into explicit intents before policy execution.
  6. `LPMProjectorModule` / `LPMTrainer` / `LPMAgent` (`arXiv:2606.20911`):
     Per-user latent memory bank (`Qwen3-Embedding-0.6B` vectors over `train_hist`) + cross-attention
     soft-prompt projector injecting `L_p` continuous virtual tokens into `inputs_embeds` of the
     frozen 4B SFT backbone (`0` text-prompt memory inflation).
  7. `InquireMobileBaseline` (`arXiv:2508.19679v2`, `Table 3` Ask Evaluation):
     Stage-1 LoRA-SFT + Stage-2 GRPO (`G=4` group rollouts, clarity/inquiry reward + KL penalty)
     trained strictly on `c1_train_users[f]` counterfactuals.
  8. `VeriOSBaseline` (`arXiv:2509.07553`, `Table 3` Ask Evaluation):
     Query-driven proactive verification LoRA-SFT agent (`<verification>` JSON schema aligned with
     `VeriOS-Agent-7B.yaml` / `dual_agent.py`) + validation-calibrated query threshold.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Sequence

from minime.agent.base import (
    AgentObservation,
    BasePersonalizedGUIAgent,
    PolicyBackend,
    PolicyRequest,
    estimate_text_tokens,
)
from minime.agent.minime_agent import SYSTEM_POLICY_PROMPT
from minime.agent.prompts_s1 import (
    QWEN3_OFFICIAL_USER_PROMPT_GENERALIZED,
    format_user_profile_dict,
)
from minime.agent.schema import ActionType, GUIAction, RouterDecision, parse_action
from minime.ask.counterfactual import RouterSample
from minime.ask.router import OkapiBM25Index, tokenize_bm25
from minime.baselines.context_agents import (
    HistoricalEpisodeRecord,
    _format_base_prompt,
    _format_official_episode_history,
    _make_mode_aware_policy_request,
    _resolve_obs_screen_wh,
    _validate_prompt_mode,
)
from minime.relabel.hindsight import RelabeledEpisode
from minime.train.c1_shared_lora import (
    LANGUAGE_TOWER_LINEAR_SUFFIXES,
    SharedLoRAConfig,
    SharedTaskLoRATrainer,
    build_warmup_cosine_lr_lambda,
    encode_multimodal_sft_batch,
    find_language_tower_lora_targets,
    freeze_vision_tower_params,
    install_frozen_vision_feature_cache,
    merge_lora_adapter_into_backbone,
    verify_zero_user_leakage,
)


# ============================================================================
# Paper Reference Registry & Stop Condition #4 Verifier (`S10.3`)
# ============================================================================

PUBLISHED_BASELINE_SPECS: dict[str, dict[str, Any]] = {
    "zero_shot_4b": {
        "display_name": "Zero-shot (4B)",
        "category": "standard_protocol",
        "paper_cite": "PersonalAlign (arXiv:2601.09636)",
        "paper_same_setting_csr": None,
        "paper_8b_ref_csr": 26.6,
        "val_tuning_grid": "prompt_mode='format_fewshot' (locked in S1)",
    },
    "rag_topk_4b": {
        "display_name": "RAG top-k (4B)",
        "category": "standard_protocol",
        "paper_cite": "PersonalAlign Retrieve (arXiv:2601.09636)",
        "paper_same_setting_csr": None,
        "paper_8b_ref_csr": 39.6,
        "val_tuning_grid": "top_k in {3, 5}, retrieval='bm25'",
    },
    "full_history_4b": {
        "display_name": "Full-History (4B)",
        "category": "standard_protocol",
        "paper_cite": "PersonalAlign Recent (arXiv:2601.09636)",
        "paper_same_setting_csr": None,
        "paper_8b_ref_csr": 35.1,
        "val_tuning_grid": "max_context_tokens=8192",
    },
    "llm_profile_4b": {
        "display_name": "LLM-Profile / LLM-UM (4B)",
        "category": "standard_protocol",
        "paper_cite": "PersonalAlign LLM-UM (arXiv:2601.09636)",
        "paper_same_setting_csr": None,
        "paper_8b_ref_csr": 34.8,
        "val_tuning_grid": "profile summary + demographic CSV",
    },
    "him_agent_4b": {
        "display_name": "HIM-Agent (4B)",
        "category": "published_method",
        "paper_cite": "PersonalAlign (arXiv:2601.09636)",
        "paper_same_setting_csr": None,
        "paper_8b_ref_csr": 42.3,
        "val_tuning_grid": "official daily DTW+entropy clusters, top_k=5",
    },
    "qwen3vl_8b_base": {
        "display_name": "Qwen3-VL-8B Zero-shot (Ref)",
        "category": "standard_protocol_8b_ref",
        "paper_cite": "PersonalAlign Table 3 (arXiv:2601.09636)",
        "paper_same_setting_csr": 26.6,
        "paper_8b_ref_csr": 26.6,
        "val_tuning_grid": "official 8B format_fewshot parity",
    },
    "qwen3vl_8b_him": {
        "display_name": "HIM-Agent 8B (Ref)",
        "category": "published_method_8b_ref",
        "paper_cite": "PersonalAlign Table 5 (arXiv:2601.09636)",
        "paper_same_setting_csr": 42.3,
        "paper_8b_ref_csr": 42.3,
        "val_tuning_grid": "official 8B HIM clusters",
    },
    "oppu_style_4b": {
        "display_name": "OPPU (4B)",
        "category": "published_method",
        "paper_cite": "OPPU (EMNLP 2024, arXiv:2402.04401)",
        "paper_same_setting_csr": None,
        "paper_8b_ref_csr": None,
        "val_tuning_grid": "r=8 per-user LoRA on raw_orig instructions",
    },
    "tap_per_prefix_4b": {
        "display_name": "TAP-PER Prefix (4B)",
        "category": "published_method",
        "paper_cite": "TAP-PER, Cao et al., Findings of EMNLP 2026 (arXiv:2606.04547)",
        "paper_same_setting_csr": None,
        "paper_8b_ref_csr": None,
        "val_tuning_grid": "32-token distilled user prefix",
    },
    "fingertip_orig_4b": {
        "display_name": "FingerTip Global LoRA (4B, Raw Inst)",
        "category": "published_method",
        "paper_cite": "FingerTip-20K (arXiv:2507.21071)",
        "paper_same_setting_csr": None,
        "paper_note": "Paper reports Qwen2.5-VL-7B FT-all-r64 SR1=26.0% on FingerTip explicit tasks",
        "val_tuning_grid": "r=64 global LoRA on raw instruction_orig, opt_steps in {300, 500}",
    },
    "tipo_4b": {
        "display_name": "TIPO (4B)",
        "category": "published_method",
        "paper_cite": "TIPO (arXiv:2604.11259)",
        "paper_same_setting_csr": None,
        "paper_note": "Paper reports Qwen2.5-VL-3B SR=65.60% vs SFT 65.17% (+0.43 pp) on 2-persona Privacy dataset",
        "val_tuning_grid": "Raw SFT init + persona summary + step-weighted trajectory DPO, beta in {0.1, 0.2}",
    },
    "mobile_agent_e_4b": {
        "display_name": "Mobile-Agent-E (4B)",
        "category": "published_method",
        "paper_cite": "Mobile-Agent-E (X-PLUG/MobileAgent, MIT)",
        "paper_same_setting_csr": None,
        "paper_note": "Self-evolving Tips + Shortcuts initialized from per-user train_hist",
        "val_tuning_grid": "top_k_shortcuts in {3, 5}, max_tips in {6, 10}",
    },
    "mobile_agent_e_8b": {
        "display_name": "Mobile-Agent-E 8B (Ref)",
        "category": "published_method_8b_ref",
        "paper_cite": "Mobile-Agent-E (X-PLUG/MobileAgent, MIT)",
        "paper_same_setting_csr": None,
        "paper_note": "8B reference row for training-free Mobile-Agent-E Tips + Shortcuts",
        "val_tuning_grid": "inherits best 4B val (top_k_shortcuts, max_tips)",
    },
    "awm_4b": {
        "display_name": "AWM (4B)",
        "category": "published_method",
        "paper_cite": "Agent Workflow Memory (ICML 2025)",
        "paper_same_setting_csr": None,
        "paper_note": "Offline workflow induction per (app, intent_cluster) + online workflow retrieval",
        "val_tuning_grid": "top_k_workflows in {3, 5}, hybrid BM25+dense",
    },
    "awm_8b": {
        "display_name": "AWM 8B (Ref)",
        "category": "published_method_8b_ref",
        "paper_cite": "Agent Workflow Memory (ICML 2025)",
        "paper_same_setting_csr": None,
        "paper_note": "8B reference row for training-free AWM",
        "val_tuning_grid": "inherits best 4B val top_k_workflows",
    },
    "ifr_agent_4b": {
        "display_name": "IFRAgent (4B)",
        "category": "published_method",
        "paper_cite": "IFRAgent (arXiv:2508.08645)",
        "paper_same_setting_csr": None,
        "paper_note": "SOP vector library + User Habit Repo + 4B LoRA SFT Query Rewriter W",
        "val_tuning_grid": "top_k_sop in {3, 5}, rewriter r=16 opt_steps=200",
    },
    "lpm_4b": {
        "display_name": "LPM Soft-Prompt (4B)",
        "category": "published_method",
        "paper_cite": "Latent Personal Memory (arXiv:2606.20911)",
        "paper_same_setting_csr": None,
        "paper_note": "Query-conditioned cross-attention soft-prompt projector over user latent bank",
        "val_tuning_grid": "num_virtual_tokens in {8, 16}, opt_steps=240",
    },
}


def verify_baseline_reproduction_floor(
    val_metrics_by_slug: dict[str, dict[str, Any]],
    max_same_setting_deficit_pp: float = 3.0,
) -> dict[str, Any]:
    """Check Stop Condition #4 (`03_Stage3方法改进计划.md` L62):
    Flags any published baseline whose `val` CSR falls `> 3.0` percentage points below its
    paper's same-setting figure (or exhibits degenerate `< zero_shot - 5.0 pp` collapse).
    """
    issues: list[dict[str, Any]] = []
    checks: dict[str, dict[str, Any]] = {}
    zs_csr = float(val_metrics_by_slug.get("zero_shot_4b", {}).get("CSR_pct", 0.0))

    for slug, m in sorted(val_metrics_by_slug.items()):
        spec = PUBLISHED_BASELINE_SPECS.get(slug, {})
        csr_pct = float(m.get("CSR_pct", float(m.get("CSR", 0.0)) * 100.0))
        same_ref = spec.get("paper_same_setting_csr")
        status = "PASS"
        deficit = None
        note = "No same-setting AndroidIntent 4B number in original paper; relative sanity checked."

        if same_ref is not None:
            deficit = round(float(same_ref) - csr_pct, 2)
            note = f"Same-setting paper CSR={same_ref:.2f}%, reproduced val CSR={csr_pct:.2f}% (deficit={deficit:+.2f} pp)"
            if deficit > max_same_setting_deficit_pp:
                status = "FAIL_SAME_SETTING_FLOOR"
                issues.append(
                    {
                        "slug": slug,
                        "reason": note,
                        "val_csr_pct": csr_pct,
                        "paper_csr_pct": float(same_ref),
                        "deficit_pp": deficit,
                    }
                )
        elif slug == "tipo_4b" and "fingertip_orig_4b" in val_metrics_by_slug:
            ft_csr = float(
                val_metrics_by_slug["fingertip_orig_4b"].get(
                    "CSR_pct", float(val_metrics_by_slug["fingertip_orig_4b"].get("CSR", 0.0)) * 100.0
                )
            )
            rel_gap = round(ft_csr - csr_pct, 2)
            note = f"TIPO vs raw-SFT (fingertip_orig_4b={ft_csr:.2f}%): delta={-rel_gap:+.2f} pp (paper +0.43 pp)"
            if rel_gap > max_same_setting_deficit_pp:
                status = "FAIL_RELATIVE_SFT_FLOOR"
                issues.append(
                    {
                        "slug": slug,
                        "reason": note,
                        "val_csr_pct": csr_pct,
                        "sft_csr_pct": ft_csr,
                        "deficit_pp": rel_gap,
                    }
                )
        elif zs_csr > 0.0 and csr_pct < zs_csr - 5.0:
            status = "FAIL_DEGENERATE_COLLAPSE"
            issues.append(
                {
                    "slug": slug,
                    "reason": f"{slug} CSR ({csr_pct:.2f}%) collapsed >5 pp below Zero-Shot 4B ({zs_csr:.2f}%)",
                    "val_csr_pct": csr_pct,
                    "zero_shot_csr_pct": zs_csr,
                }
            )

        checks[slug] = {
            "status": status,
            "val_csr_pct": round(csr_pct, 2),
            "paper_same_setting_csr": same_ref,
            "deficit_pp": deficit,
            "note": note,
        }

    return {
        "all_passed": len(issues) == 0,
        "num_checked": len(checks),
        "issues": issues,
        "checks": checks,
    }


def _assert_episode_not_forbidden(ep_id: str, user_id: str, forbidden_ids: set[str] | None) -> None:
    if forbidden_ids and ep_id in forbidden_ids:
        raise ValueError(
            f"CRITICAL STAGE-3 LEAKAGE: Episode {ep_id!r} (user {user_id!r}) belongs to forbidden val/test split!"
        )


def _raw_inst_only(ep: RelabeledEpisode) -> str:
    """Strictly extract raw `instruction_orig` without touching C2 `vague` or `explicit` rewrites."""
    raw = (ep.raw_instruction or "").strip()
    if not raw:
        raise ValueError(
            f"Episode {ep.episode_id!r} missing `raw_instruction` (`instruction_orig`); "
            "FingerTip/TIPO/LPM strictly forbid falling back to C2 relabeled instructions!"
        )
    return raw


# ============================================================================
# 1. FingerTip Global LoRA (`arXiv:2507.21071` — Raw Instructions ONLY, `r=64`)
# ============================================================================


class FingerTipOrigTrainer(SharedTaskLoRATrainer):
    """Trains global `r=64` LoRA per fold strictly on raw `instruction_orig` (`0` C2 data!)."""

    def build_step_sft_records(
        self,
        episodes: list[RelabeledEpisode],
        eval_user_ids: set[str] | list[str] | None = None,
        forbidden_episode_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if eval_user_ids is not None:
            verify_zero_user_leakage([e.user_id for e in episodes], eval_user_ids)

        records: list[dict[str, Any]] = []
        for ep in episodes:
            _assert_episode_not_forbidden(ep.episode_id, ep.user_id, forbidden_episode_ids)
            raw_inst = _raw_inst_only(ep)
            history_strs: list[str] = []
            for step_idx, action in enumerate(ep.ground_truth_actions):
                recent = history_strs[-self.config.max_history_actions :]
                recent_str = " -> ".join(recent) if recent else "None"
                screenshot = ep.screenshots[step_idx] if step_idx < len(ep.screenshots) else None
                img_prefix = "<image>\n" if screenshot else ""
                user_text = (
                    f"{img_prefix}{SYSTEM_POLICY_PROMPT}\n"
                    f"User Instruction: {raw_inst}\n"
                    f"Previous {self.config.max_history_actions} Actions: {recent_str}\n"
                    "Next Action JSON:"
                )
                rec: dict[str, Any] = {
                    "id": f"ft_{ep.episode_id}_step{step_idx}",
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


class FingerTipOrigAgent(BasePersonalizedGUIAgent):
    """`FingerTip Global LoRA` (`r=64` trained strictly on raw `instruction_orig`)."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        lora_adapter_id: str | None = None,
        constrained_decoding: bool = True,
        max_history_actions: int = 2,
    ) -> None:
        super().__init__(
            agent_name="FingerTip-Global-LoRA",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=0.0,
        )
        self.lora_adapter_id = lora_adapter_id
        self.max_history_actions = max_history_actions

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        hist = self._resolve_step_history(obs)
        prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section="",
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        return PolicyRequest(
            prompt=prompt,
            image=obs.image,
            screenshot_path=obs.screenshot_path,
            lora_adapter_id=self.lora_adapter_id,
            allow_ask_user=False,
            metadata={"memory_tokens": 0, "baseline": "fingertip_orig_4b"},
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ============================================================================
# 2. TIPO (`arXiv:2604.11259` — Persona Summary + Trajectory-Induced DPO)
# ============================================================================


def build_tipo_persona_summary(
    user_id: str,
    train_hist_episodes: Sequence[RelabeledEpisode],
    demographic_profile: dict[str, Any] | None = None,
    max_tokens: int = 160,
    forbidden_episode_ids: set[str] | None = None,
) -> str:
    """Build compact explicit persona summary for `TIPO` strictly from `train_hist` raw metadata."""
    app_counts: Counter[str] = Counter()
    scen_apps: dict[str, Counter[str]] = defaultdict(Counter)
    typed_terms: Counter[str] = Counter()

    for ep in train_hist_episodes:
        if str(ep.user_id) != str(user_id):
            continue
        _assert_episode_not_forbidden(ep.episode_id, ep.user_id, forbidden_episode_ids)
        app = (ep.app_name or "").strip()
        if app:
            app_counts[app] += 1
        cat = (ep.preference_category or "").strip()
        if app and cat:
            scen_apps[cat][app] += 1
        for act in ep.ground_truth_actions:
            if act.action_type == ActionType.TYPE.value and act.text:
                txt = act.text.strip()
                if 1 < len(txt) <= 18:
                    typed_terms[txt] += 1

    lines: list[str] = []
    if demographic_profile:
        demo = format_user_profile_dict(demographic_profile)
        if demo and demo != "None":
            lines.append(f"Demographics: {demo}")
    if app_counts:
        top_apps = ", ".join(f"{a}({c})" for a, c in app_counts.most_common(6))
        lines.append(f"Preferred Apps: {top_apps}")
    if scen_apps:
        habits = ", ".join(
            f"{k}->{v.most_common(1)[0][0]}"
            for k, v in sorted(scen_apps.items(), key=lambda kv: -sum(kv[1].values()))[:4]
            if v
        )
        if habits:
            lines.append(f"Category Habits: {habits}")
    if typed_terms:
        top_t = ", ".join(t for t, _ in typed_terms.most_common(4))
        lines.append(f"Frequent Inputs: {top_t}")

    summary = " | ".join(lines) if lines else f"User {user_id} standard mobile persona"
    while summary and estimate_text_tokens(summary) > max_tokens:
        summary = summary[:-4].rstrip(" |,")
    return summary


@dataclass
class TIPODPOConfig:
    """Hyperparameters for `TIPO` (`arXiv:2604.11259`) step-weighted, padding-gated DPO."""

    sft_merged_backbone: str = "Qwen/Qwen3-VL-4B-Instruct"
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    beta: float = 0.1
    sft_anchor_coef: float = 0.25
    step0_intensity_weight: float = 2.0
    type_step_intensity_weight: float = 1.5
    learning_rate: float = 5e-5
    warmup_ratio: float = 0.10
    max_train_steps: int = 160
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 1536
    max_history_actions: int = 2
    freeze_vision_tower: bool = True
    gradient_checkpointing: bool = True
    bf16: bool = True
    seed: int = 42


@dataclass
class TIPOPreferenceStep:
    """Single trajectory step preference tuple `(prompt, y_chosen, y_rejected, intensity_w, screenshot)`."""

    sample_id: str
    user_id: str
    prompt: str
    chosen_action_json: str
    rejected_action_json: str
    intensity_weight: float
    screenshot_path: str | None = None


class TIPOTrainer:
    """Clean-room implementation of `TIPO` (`arXiv:2604.11259` §4.2):
    Step-preference-intensity weighted, padding-gated DPO initialized from raw-instruction SFT.
    """

    def __init__(self, config: TIPODPOConfig | None = None) -> None:
        self.config = config or TIPODPOConfig()

    def build_preference_dataset(
        self,
        episodes: Sequence[RelabeledEpisode],
        eval_user_ids: Sequence[str] | set[str] | None = None,
        demographic_profiles: dict[str, dict[str, Any]] | None = None,
        forbidden_episode_ids: set[str] | None = None,
    ) -> list[TIPOPreferenceStep]:
        if eval_user_ids is not None:
            verify_zero_user_leakage([e.user_id for e in episodes], eval_user_ids)

        by_user: dict[str, list[RelabeledEpisode]] = defaultdict(list)
        global_apps: Counter[str] = Counter()
        for ep in episodes:
            _assert_episode_not_forbidden(ep.episode_id, ep.user_id, forbidden_episode_ids)
            by_user[ep.user_id].append(ep)
            if ep.app_name:
                global_apps[ep.app_name] += 1

        popular_apps = [a for a, _ in global_apps.most_common(12)] or ["WeChat", "Browser", "Settings"]
        rng = random.Random(self.config.seed)
        samples: list[TIPOPreferenceStep] = []

        for uid, u_eps in sorted(by_user.items()):
            persona_str = build_tipo_persona_summary(
                uid,
                u_eps,
                demographic_profile=(demographic_profiles or {}).get(uid),
                forbidden_episode_ids=forbidden_episode_ids,
            )
            for ep in u_eps:
                raw_inst = _raw_inst_only(ep)
                # Use shortened generic prefix of raw instruction 50% of time to induce persona reliance
                query_inst = raw_inst
                if len(raw_inst) > 6 and ep.app_name and ep.app_name in raw_inst:
                    stripped = raw_inst.replace(ep.app_name, "").strip(" ，,。:：")
                    if len(stripped) >= 3:
                        query_inst = stripped

                history_strs: list[str] = []
                for step_idx, gt_act in enumerate(ep.ground_truth_actions):
                    recent = history_strs[-self.config.max_history_actions :]
                    recent_str = " -> ".join(recent) if recent else "None"
                    scr = ep.screenshots[step_idx] if step_idx < len(ep.screenshots) else None
                    img_prefix = "<image>\n" if scr else ""

                    prompt = (
                        f"{img_prefix}{SYSTEM_POLICY_PROMPT}\n"
                        f"User Persona: {persona_str}\n"
                        f"User Instruction: {query_inst}\n"
                        f"Previous {self.config.max_history_actions} Actions: {recent_str}\n"
                        "Next Action JSON:"
                    )

                    # Synthesize non-personalized rejected action y^- (generic app / perturbed coord / generic text)
                    intensity_w = 1.0
                    if gt_act.action_type == ActionType.OPEN_APP.value:
                        intensity_w = self.config.step0_intensity_weight
                        alt_apps = [a for a in popular_apps if a.lower() != (gt_act.app_name or "").lower()]
                        neg_app = rng.choice(alt_apps) if alt_apps else "Browser"
                        neg_act = GUIAction.open_app(neg_app)
                    elif gt_act.action_type == ActionType.TYPE.value:
                        intensity_w = self.config.type_step_intensity_weight
                        neg_act = GUIAction.type_text("default query")
                    elif gt_act.action_type in (ActionType.CLICK.value, ActionType.LONG_PRESS.value):
                        gx = int(gt_act.x if gt_act.x is not None else 500)
                        gy = int(gt_act.y if gt_act.y is not None else 500)
                        nx = (gx + 350) % 900 + 50
                        ny = (gy + 350) % 900 + 50
                        neg_act = GUIAction.click(nx, ny)
                    else:
                        neg_act = GUIAction.wait() if gt_act.action_type != ActionType.WAIT.value else GUIAction.back()

                    samples.append(
                        TIPOPreferenceStep(
                            sample_id=f"tipo_{ep.episode_id}_s{step_idx}",
                            user_id=uid,
                            prompt=prompt,
                            chosen_action_json=gt_act.to_json(),
                            rejected_action_json=neg_act.to_json(),
                            intensity_weight=intensity_w,
                            screenshot_path=scr,
                        )
                    )
                    history_strs.append(gt_act.to_compact_str())

        return samples

    def train_dpo_gpu(
        self,
        episodes: Sequence[RelabeledEpisode],
        output_dir: str | Path,
        eval_user_ids: Sequence[str] | set[str] | None = None,
        demographic_profiles: dict[str, dict[str, Any]] | None = None,
        forbidden_episode_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Train `TIPO` LoRA adapter over `sft_merged_backbone` using padding-gated log-probs."""
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

        samples = self.build_preference_dataset(
            episodes=episodes,
            eval_user_ids=eval_user_ids,
            demographic_profiles=demographic_profiles,
            forbidden_episode_ids=forbidden_episode_ids,
        )
        if not samples:
            raise ValueError("Cannot train TIPO on empty preference dataset")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dtype = torch.bfloat16 if (self.config.bf16 and torch.cuda.is_available()) else torch.float32

        processor = AutoProcessor.from_pretrained(self.config.sft_merged_backbone, trust_remote_code=True)
        base_model = AutoModelForImageTextToText.from_pretrained(
            self.config.sft_merged_backbone,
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

        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        device = next(model.parameters()).device

        def _seq_avg_logprob(model_obj: Any, prompt_str: str, resp_str: str, scr_path: str | None) -> Any:
            enc = encode_multimodal_sft_batch(
                processor=processor,
                tokenizer=tokenizer,
                batch_items=[(prompt_str, resp_str, scr_path)],
                max_seq_length=self.config.max_seq_length,
            )
            moved = {
                k: (v.to(device=device, dtype=dtype) if k == "pixel_values" else v.to(device))
                for k, v in enc.items()
            }
            logits = model_obj(**moved, use_cache=False).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = moved["labels"][:, 1:]
            # Padding-gated mask (`shift_labels != -100`) per TIPO §4.2
            valid_mask = (shift_labels != -100).float()
            safe_labels = shift_labels.clamp(min=0)
            tok_logp = F.log_softmax(shift_logits, dim=-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
            denom = valid_mask.sum(dim=-1).clamp(min=1.0)
            return (tok_logp * valid_mask).sum(dim=-1) / denom

        rng = random.Random(self.config.seed)
        shuffled = list(samples)
        rng.shuffle(shuffled)

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=self.config.learning_rate,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=build_warmup_cosine_lr_lambda(self.config.max_train_steps, self.config.warmup_ratio),
        )

        model.train()
        optimizer.zero_grad()
        bs = max(1, self.config.per_device_batch_size)
        ga = max(1, self.config.gradient_accumulation_steps)
        opt_steps = 0
        losses_log: list[float] = []
        cursor = 0
        t0 = time.perf_counter()

        while opt_steps < self.config.max_train_steps:
            for _ in range(ga):
                batch = [shuffled[(cursor + i) % len(shuffled)] for i in range(bs)]
                cursor += bs
                batch_loss_terms = []
                for item in batch:
                    # Reference log-probs computed with LoRA disabled (zero extra reference model VRAM!)
                    with torch.no_grad(), model.disable_adapter():
                        ref_pos = _seq_avg_logprob(model, item.prompt, item.chosen_action_json, item.screenshot_path)
                        ref_neg = _seq_avg_logprob(model, item.prompt, item.rejected_action_json, item.screenshot_path)

                    pol_pos = _seq_avg_logprob(model, item.prompt, item.chosen_action_json, item.screenshot_path)
                    pol_neg = _seq_avg_logprob(model, item.prompt, item.rejected_action_json, item.screenshot_path)

                    margin = self.config.beta * ((pol_pos - ref_pos) - (pol_neg - ref_neg))
                    dpo_loss = -F.logsigmoid(margin).mean() * float(item.intensity_weight)
                    sft_anchor = -pol_pos.mean() * self.config.sft_anchor_coef
                    batch_loss_terms.append(dpo_loss + sft_anchor)

                micro_loss = (sum(batch_loss_terms) / float(len(batch_loss_terms))) / float(ga)
                micro_loss.backward()
                losses_log.append(float(micro_loss.detach().cpu().item()) * float(ga))

            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            opt_steps += 1

        adapter_dir = out_dir / "tipo_lora_adapter"
        model.save_pretrained(str(adapter_dir))
        summary = {
            "method": "tipo_4b",
            "beta": self.config.beta,
            "opt_steps": opt_steps,
            "mean_loss_last20": round(sum(losses_log[-20:]) / max(1, len(losses_log[-20:])), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "adapter_dir": str(adapter_dir),
        }
        (out_dir / "tipo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


class TIPOAgent(BasePersonalizedGUIAgent):
    """`TIPO` (`arXiv:2604.11259`) Inference Agent: Persona Summary + Trajectory-DPO Policy."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        user_personas: dict[str, str] | None = None,
        lora_adapter_id: str | None = "tipo_lora",
        constrained_decoding: bool = True,
        max_history_actions: int = 2,
    ) -> None:
        super().__init__(
            agent_name="TIPO",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=0.05,
        )
        self.user_personas: dict[str, str] = dict(user_personas or {})
        self.lora_adapter_id = lora_adapter_id
        self.max_history_actions = max_history_actions

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        hist = self._resolve_step_history(obs)
        persona = self.user_personas.get(obs.user_id, f"User {obs.user_id} mobile persona")
        mem_sec = f"User Persona: {persona}"
        prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section=mem_sec,
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        return PolicyRequest(
            prompt=prompt,
            image=obs.image,
            screenshot_path=obs.screenshot_path,
            lora_adapter_id=self.lora_adapter_id,
            allow_ask_user=False,
            metadata={"memory_tokens": estimate_text_tokens(mem_sec), "baseline": "tipo_4b"},
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ============================================================================
# 3. Mobile-Agent-E (`X-PLUG/MobileAgent` MIT — Self-Evolving Tips + Shortcuts)
# ============================================================================


def _bm25_top_indices(index: OkapiBM25Index, query: str, top_k: int) -> list[int]:
    """Indices of the top-k positively-scored documents (BM25 `search` returns scores, not indices)."""
    scores = index.score_all(query)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [i for i in order[:top_k] if scores[i] > 0]


@dataclass
class MobileAgentEShortcut:
    """Reusable multi-step GUI subroutine macro following `Mobile-Agent-E/agents.py`."""

    name: str
    app_name: str
    precondition: str
    example_tasks: list[str]
    atomic_action_sequence: list[str]
    frequency: int = 1

    def format_entry(self) -> str:
        seq_str = " -> ".join(self.atomic_action_sequence[:5])
        ex_str = "; ".join(self.example_tasks[:2])
        return (
            f"- Shortcut `{self.name}` (app={self.app_name}, used={self.frequency}x): "
            f"when [{self.precondition}] (e.g. {ex_str}) => {seq_str}"
        )


class MobileAgentEAgent(BasePersonalizedGUIAgent):
    """`Mobile-Agent-E` (`X-PLUG/MobileAgent` MIT): Per-user `Tips` + `Shortcuts` memory."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        top_k_shortcuts: int = 5,
        max_tips: int = 8,
        prompt_mode: str = "format_fewshot",
        constrained_decoding: bool = False,
        max_history_actions: int = 2,
        user_profiles: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            agent_name="Mobile-Agent-E",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=0.35,
        )
        self.top_k_shortcuts = top_k_shortcuts
        self.max_tips = max_tips
        self.prompt_mode = _validate_prompt_mode(prompt_mode)
        self.max_history_actions = max_history_actions
        self.user_profiles: dict[str, Any] = dict(user_profiles or {})
        self.user_tips: dict[str, list[str]] = {}
        self.user_shortcuts: dict[str, list[MobileAgentEShortcut]] = {}
        self._shortcut_bm25: dict[str, OkapiBM25Index] = {}

    def evolve_from_history(
        self,
        user_id: str,
        episodes: Sequence[HistoricalEpisodeRecord],
        forbidden_episode_ids: set[str] | None = None,
    ) -> None:
        """Induce self-evolved `Tips` and `Shortcuts` strictly from chronological `train_hist`."""
        uid = str(user_id)
        ordered = sorted(episodes, key=lambda e: (float(e.timestamp), str(e.episode_id)))
        app_counter: Counter[str] = Counter()
        app_intents: dict[str, list[str]] = defaultdict(list)
        macro_groups: dict[tuple[str, str], list[HistoricalEpisodeRecord]] = defaultdict(list)

        for ep in ordered:
            _assert_episode_not_forbidden(ep.episode_id, uid, forbidden_episode_ids)
            app = (ep.app_name or "").strip()
            if not app:
                continue
            app_counter[app] += 1
            if ep.instruction and len(app_intents[app]) < 4:
                app_intents[app].append(ep.instruction)
            acts = [a.strip() for a in ep.action_summary.split("->") if a.strip()]
            sig_types = tuple(a.split("(", 1)[0].strip() for a in acts[:4])
            macro_groups[(app, "_".join(sig_types))].append(ep)

        tips: list[str] = []
        for app, cnt in app_counter.most_common(self.max_tips):
            sample_tasks = "; ".join(app_intents[app][:2])
            tips.append(
                f"Tip: For tasks similar to [{sample_tasks}], this user prefers launching `{app}` (observed {cnt} times)."
            )
        self.user_tips[uid] = tips[: self.max_tips]

        shortcuts: list[MobileAgentEShortcut] = []
        for idx, ((app, sig), group_eps) in enumerate(
            sorted(macro_groups.items(), key=lambda kv: (-len(kv[1]), kv[0][0]))[:24]
        ):
            rep = group_eps[-1]
            acts = [a.strip() for a in rep.action_summary.split("->") if a.strip()]
            shortcuts.append(
                MobileAgentEShortcut(
                    name=f"{app}_routine_{idx + 1}",
                    app_name=app,
                    precondition=f"Desktop or `{app}` home screen ({sig})",
                    example_tasks=[g.instruction for g in group_eps[-3:] if g.instruction],
                    atomic_action_sequence=acts[:6],
                    frequency=len(group_eps),
                )
            )
        self.user_shortcuts[uid] = shortcuts
        docs = [f"{sc.app_name} {' '.join(sc.example_tasks)} {sc.precondition}" for sc in shortcuts]
        self._shortcut_bm25[uid] = OkapiBM25Index(docs) if docs else OkapiBM25Index([""])

    def _format_memory(self, user_id: str, instruction: str) -> tuple[str, int]:
        uid = str(user_id)
        tips = self.user_tips.get(uid, [])
        shortcuts = self.user_shortcuts.get(uid, [])
        selected_sc: list[MobileAgentEShortcut] = []
        if shortcuts and uid in self._shortcut_bm25 and self.top_k_shortcuts > 0:
            idxs = _bm25_top_indices(self._shortcut_bm25[uid], instruction, self.top_k_shortcuts)
            selected_sc = [shortcuts[i] for i in idxs if 0 <= i < len(shortcuts)]

        parts: list[str] = []
        if tips:
            parts.append("### Long-Term Tips (Mobile-Agent-E):\n" + "\n".join(f"- {t}" for t in tips))
        if selected_sc:
            parts.append("### Relevant Shortcuts:\n" + "\n".join(sc.format_entry() for sc in selected_sc))
        block = "\n\n".join(parts)
        return block, estimate_text_tokens(block)

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        mem_block, mem_tok = self._format_memory(obs.user_id, obs.instruction)
        hist = self._resolve_step_history(obs)
        legacy_prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section=mem_block,
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        sw, sh = _resolve_obs_screen_wh(obs)
        off_hist = _format_official_episode_history(hist, max_history_actions=None, screen_width=sw, screen_height=sh)
        prof_str = format_user_profile_dict(self.user_profiles.get(obs.user_id))
        official_prompt = QWEN3_OFFICIAL_USER_PROMPT_GENERALIZED.format(
            user_profile=prof_str,
            history_actions=off_hist,
            retrieved_intent=mem_block or "None",
            instruction=obs.instruction,
        )
        return _make_mode_aware_policy_request(
            prompt_mode=self.prompt_mode,
            legacy_prompt=legacy_prompt,
            official_user_prompt=official_prompt,
            obs=obs,
            lora_adapter_id=None,
            metadata={"memory_tokens": mem_tok, "baseline": "mobile_agent_e"},
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ============================================================================
# 4. AWM (`Agent Workflow Memory`, ICML 2025 — Workflow Induction & Retrieval)
# ============================================================================


@dataclass
class InducedWorkflow:
    """Abstracted reusable workflow induced from a user's historical trajectories (`AWM`)."""

    workflow_id: str
    app_name: str
    goal_template: str
    trigger_keywords: list[str]
    abstracted_steps: list[str]
    support_count: int = 1

    def format_entry(self) -> str:
        steps_str = " -> ".join(self.abstracted_steps[:6])
        kw_str = ", ".join(self.trigger_keywords[:5])
        return (
            f"[Workflow {self.workflow_id}] App={self.app_name} (support={self.support_count}) | "
            f"Goal: {self.goal_template} | Triggers: [{kw_str}] | Steps: {steps_str}"
        )


def _abstract_action_step(act_str: str) -> str:
    s = act_str.strip()
    if s.startswith("type("):
        return "type(text=<user_preferred_query>)"
    return s


class AWMAgent(BasePersonalizedGUIAgent):
    """`Agent Workflow Memory` (`AWM`): Offline workflow induction + hybrid workflow retrieval."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        top_k_workflows: int = 5,
        embedding_model_name: str | None = None,
        prompt_mode: str = "format_fewshot",
        constrained_decoding: bool = False,
        max_history_actions: int = 2,
        user_profiles: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            agent_name="AWM",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=0.40,
        )
        self.top_k_workflows = top_k_workflows
        self.embedding_model_name = embedding_model_name
        self.prompt_mode = _validate_prompt_mode(prompt_mode)
        self.max_history_actions = max_history_actions
        self.user_profiles: dict[str, Any] = dict(user_profiles or {})
        self.user_workflows: dict[str, list[InducedWorkflow]] = {}
        self._bm25: dict[str, OkapiBM25Index] = {}

    def induce_workflows(
        self,
        user_id: str,
        episodes: Sequence[HistoricalEpisodeRecord],
        forbidden_episode_ids: set[str] | None = None,
    ) -> list[InducedWorkflow]:
        """Induce structured multi-step workflows grouped by `(app_name, abstracted_skeleton)`."""
        uid = str(user_id)
        clusters: dict[tuple[str, tuple[str, ...]], list[HistoricalEpisodeRecord]] = defaultdict(list)
        for ep in sorted(episodes, key=lambda e: (float(e.timestamp), str(e.episode_id))):
            _assert_episode_not_forbidden(ep.episode_id, uid, forbidden_episode_ids)
            app = (ep.app_name or "").strip()
            if not app:
                continue
            raw_steps = [x.strip() for x in ep.action_summary.split("->") if x.strip()]
            abs_steps = tuple(_abstract_action_step(x) for x in raw_steps[:5])
            clusters[(app, abs_steps)].append(ep)

        workflows: list[InducedWorkflow] = []
        for idx, ((app, abs_steps), group) in enumerate(
            sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0][0]))[:30]
        ):
            tok_counter: Counter[str] = Counter()
            for g in group:
                for tok in tokenize_bm25(g.instruction):
                    if len(tok) >= 2 and tok.lower() != app.lower():
                        tok_counter[tok] += 1
            kws = [k for k, _ in tok_counter.most_common(6)]
            goal_tmpl = group[-1].instruction or f"Complete `{app}` routine"
            workflows.append(
                InducedWorkflow(
                    workflow_id=f"W{idx + 1}",
                    app_name=app,
                    goal_template=goal_tmpl,
                    trigger_keywords=kws,
                    abstracted_steps=list(abs_steps),
                    support_count=len(group),
                )
            )
        self.user_workflows[uid] = workflows
        docs = [
            f"{wf.app_name} {wf.goal_template} {' '.join(wf.trigger_keywords)} {wf.support_count}"
            for wf in workflows
        ]
        self._bm25[uid] = OkapiBM25Index(docs) if docs else OkapiBM25Index([""])
        return workflows

    def _retrieve_workflows_block(self, user_id: str, instruction: str) -> tuple[str, int]:
        uid = str(user_id)
        wfs = self.user_workflows.get(uid, [])
        if not wfs or uid not in self._bm25 or self.top_k_workflows <= 0:
            return "", 0
        idxs = _bm25_top_indices(self._bm25[uid], instruction, self.top_k_workflows)
        chosen = [wfs[i] for i in idxs if 0 <= i < len(wfs)]
        if not chosen:
            chosen = wfs[: self.top_k_workflows]
        block = "### Agent Workflow Memory (AWM):\n" + "\n".join(w.format_entry() for w in chosen)
        return block, estimate_text_tokens(block)

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        mem_block, mem_tok = self._retrieve_workflows_block(obs.user_id, obs.instruction)
        hist = self._resolve_step_history(obs)
        legacy_prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section=mem_block,
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        sw, sh = _resolve_obs_screen_wh(obs)
        off_hist = _format_official_episode_history(hist, max_history_actions=None, screen_width=sw, screen_height=sh)
        prof_str = format_user_profile_dict(self.user_profiles.get(obs.user_id))
        official_prompt = QWEN3_OFFICIAL_USER_PROMPT_GENERALIZED.format(
            user_profile=prof_str,
            history_actions=off_hist,
            retrieved_intent=mem_block or "None",
            instruction=obs.instruction,
        )
        return _make_mode_aware_policy_request(
            prompt_mode=self.prompt_mode,
            legacy_prompt=legacy_prompt,
            official_user_prompt=official_prompt,
            obs=obs,
            lora_adapter_id=None,
            metadata={"memory_tokens": mem_tok, "baseline": "awm"},
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ============================================================================
# 5. IFRAgent (`arXiv:2508.08645` — SOP Library + Habit Repo + 4B Query Rewriter)
# ============================================================================


IFR_REWRITER_SYSTEM_PROMPT = (
    "You are IFRAgent's Intent Query Rewriter. Given an underspecified user request and the user's "
    "Habit Repository, rewrite the request into a clear, explicit mobile instruction specifying the "
    "preferred target app and concrete parameters grounded in the user's habits. Output ONLY the single-line "
    "rewritten explicit instruction."
)


class IFRQueryRewriterTrainer:
    """Trains fold-specific 4B LoRA Query Rewriter `W_f` strictly on `c1_train_users[f]`'s `train_hist`."""

    def __init__(
        self,
        backbone_model: str = "Qwen/Qwen3-VL-4B-Instruct",
        lora_rank: int = 16,
        lora_alpha: int = 32,
        learning_rate: float = 1e-4,
        max_train_steps: int = 200,
        per_device_batch_size: int = 4,
        gradient_accumulation_steps: int = 4,
        bf16: bool = True,
        seed: int = 42,
    ) -> None:
        self.backbone_model = backbone_model
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.learning_rate = learning_rate
        self.max_train_steps = max_train_steps
        self.per_device_batch_size = per_device_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.bf16 = bf16
        self.seed = seed

    @staticmethod
    def build_user_habit_repo_entries(
        episodes: Sequence[RelabeledEpisode] | Sequence[HistoricalEpisodeRecord],
        exclude_episode_id: str | None = None,
        forbidden_episode_ids: set[str] | None = None,
    ) -> list[str]:
        entries: list[str] = []
        for ep in episodes:
            ep_id = str(getattr(ep, "episode_id", ""))
            uid = str(getattr(ep, "user_id", ""))
            _assert_episode_not_forbidden(ep_id, uid, forbidden_episode_ids)
            if exclude_episode_id and ep_id == exclude_episode_id:
                continue
            if isinstance(ep, RelabeledEpisode):
                raw_q = (ep.raw_instruction or ep.explicit_instruction or "").strip()
                entries.append(f"[{ep.app_name}] {raw_q}")
            else:
                entries.append(f"[{ep.app_name}] {ep.instruction} -> {ep.action_summary[:80]}")
        return entries

    def build_rewriter_sft_pairs(
        self,
        episodes: Sequence[RelabeledEpisode],
        eval_user_ids: Sequence[str] | set[str] | None = None,
        forbidden_episode_ids: set[str] | None = None,
    ) -> list[tuple[str, str]]:
        """Construct `(rewriter_prompt, target_explicit_instruction)` strictly from `c1_train_users[f]`."""
        if eval_user_ids is not None:
            verify_zero_user_leakage([e.user_id for e in episodes], eval_user_ids)

        by_user: dict[str, list[RelabeledEpisode]] = defaultdict(list)
        for ep in episodes:
            _assert_episode_not_forbidden(ep.episode_id, ep.user_id, forbidden_episode_ids)
            by_user[ep.user_id].append(ep)

        pairs: list[tuple[str, str]] = []
        for uid, u_eps in sorted(by_user.items()):
            for ep in u_eps:
                other_entries = self.build_user_habit_repo_entries(
                    u_eps, exclude_episode_id=ep.episode_id, forbidden_episode_ids=forbidden_episode_ids
                )
                if not other_entries:
                    continue
                bm25 = OkapiBM25Index(other_entries)
                # Create underspecified query by stripping app_name from raw_instruction (zero C2 dependency!)
                raw_q = _raw_inst_only(ep)
                underspec_q = raw_q
                if ep.app_name and ep.app_name in raw_q:
                    cand = raw_q.replace(ep.app_name, "").strip(" ，,。:：在用打开去上")
                    if len(cand) >= 2:
                        underspec_q = cand
                elif len(raw_q) > 6:
                    underspec_q = raw_q[: max(3, len(raw_q) // 2)]

                hab_lines = [other_entries[i] for i in _bm25_top_indices(bm25, underspec_q, 5) if 0 <= i < len(other_entries)]
                hab_block = "\n".join(f"- {h}" for h in hab_lines) if hab_lines else "- (none)"
                prompt = (
                    f"{IFR_REWRITER_SYSTEM_PROMPT}\n"
                    f"User Habit Repository:\n{hab_block}\n"
                    f"Underspecified Request: {underspec_q}\n"
                    "Rewritten Explicit Instruction:"
                )
                target = f"在{ep.app_name}中完成：{raw_q}" if ep.app_name and ep.app_name not in raw_q else raw_q
                pairs.append((prompt, target))
        return pairs

    def train_rewriter_gpu(
        self,
        episodes: Sequence[RelabeledEpisode],
        output_dir: str | Path,
        eval_user_ids: Sequence[str] | set[str] | None = None,
        forbidden_episode_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        import torch  # type: ignore
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

        pairs = self.build_rewriter_sft_pairs(
            episodes=episodes,
            eval_user_ids=eval_user_ids,
            forbidden_episode_ids=forbidden_episode_ids,
        )
        if not pairs:
            raise ValueError("Empty IFRAgent rewriter training pairs")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dtype = torch.bfloat16 if (self.bf16 and torch.cuda.is_available()) else torch.float32

        processor = AutoProcessor.from_pretrained(self.backbone_model, trust_remote_code=True)
        base_model = AutoModelForImageTextToText.from_pretrained(
            self.backbone_model,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        freeze_vision_tower_params(base_model)
        if hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable()
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=0.05,
            target_modules=find_language_tower_lora_targets(base_model),
            bias="none",
        )
        model = get_peft_model(base_model, lora_cfg)
        freeze_vision_tower_params(model)
        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        device = next(model.parameters()).device

        rng = random.Random(self.seed)
        shuffled = list(pairs)
        rng.shuffle(shuffled)

        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=build_warmup_cosine_lr_lambda(self.max_train_steps, 0.10)
        )

        model.train()
        optimizer.zero_grad()
        bs = max(1, self.per_device_batch_size)
        ga = max(1, self.gradient_accumulation_steps)
        cursor = 0
        opt_steps = 0
        losses: list[float] = []
        t0 = time.perf_counter()

        while opt_steps < self.max_train_steps:
            for _ in range(ga):
                batch = [shuffled[(cursor + i) % len(shuffled)] for i in range(bs)]
                cursor += bs
                enc = encode_multimodal_sft_batch(
                    processor=processor,
                    tokenizer=tokenizer,
                    batch_items=[(p, t, None) for p, t in batch],
                    max_seq_length=1024,
                )
                moved = {k: v.to(device) for k, v in enc.items()}
                loss = model(**moved, use_cache=False).loss / float(ga)
                loss.backward()
                losses.append(float(loss.detach().cpu().item()) * float(ga))
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            opt_steps += 1

        adapter_dir = out_dir / "ifr_rewriter_lora"
        model.save_pretrained(str(adapter_dir))
        summary = {
            "method": "ifr_agent_4b_rewriter",
            "opt_steps": opt_steps,
            "mean_loss_last20": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "adapter_dir": str(adapter_dir),
        }
        (out_dir / "ifr_rewriter_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


class IFRAgent(BasePersonalizedGUIAgent):
    """`IFRAgent` (`arXiv:2508.08645`): SOP Vector Library + Habit Repo + 4B Query Rewriter."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        rewriter_fn: Callable[[str, str, list[str]], str] | None = None,
        top_k_sop: int = 4,
        prompt_mode: str = "format_fewshot",
        constrained_decoding: bool = False,
        max_history_actions: int = 2,
        user_profiles: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            agent_name="IFRAgent",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=0.50,
        )
        self.rewriter_fn = rewriter_fn
        self.top_k_sop = top_k_sop
        self.prompt_mode = _validate_prompt_mode(prompt_mode)
        self.max_history_actions = max_history_actions
        self.user_profiles: dict[str, Any] = dict(user_profiles or {})
        self.user_habits: dict[str, list[str]] = {}
        self.user_sops: dict[str, list[str]] = {}
        self._habit_bm25: dict[str, OkapiBM25Index] = {}
        self._sop_bm25: dict[str, OkapiBM25Index] = {}
        self._rewrite_cache: dict[tuple[str, str], str] = {}

    def index_user_repositories(
        self,
        user_id: str,
        episodes: Sequence[HistoricalEpisodeRecord],
        forbidden_episode_ids: set[str] | None = None,
    ) -> None:
        uid = str(user_id)
        habits: list[str] = []
        sops: list[str] = []
        seen_app_sop: dict[str, str] = {}
        for ep in sorted(episodes, key=lambda e: (float(e.timestamp), str(e.episode_id))):
            _assert_episode_not_forbidden(ep.episode_id, uid, forbidden_episode_ids)
            habits.append(f"[{ep.app_name}] When user asks '{ep.instruction}', preferred app is {ep.app_name}")
            sop_line = f"SOP({ep.app_name}): task='{ep.instruction}' => {ep.action_summary}"
            sops.append(sop_line)
            seen_app_sop[ep.app_name] = sop_line

        self.user_habits[uid] = habits
        self.user_sops[uid] = sops
        self._habit_bm25[uid] = OkapiBM25Index(habits) if habits else OkapiBM25Index([""])
        self._sop_bm25[uid] = OkapiBM25Index(sops) if sops else OkapiBM25Index([""])

    def rewrite_instruction(self, user_id: str, instruction: str) -> tuple[str, list[str]]:
        uid = str(user_id)
        habits = self.user_habits.get(uid, [])
        top_habits: list[str] = []
        if habits and uid in self._habit_bm25:
            top_habits = [habits[i] for i in _bm25_top_indices(self._habit_bm25[uid], instruction, 5) if 0 <= i < len(habits)]

        cache_key = (uid, instruction)
        if cache_key in self._rewrite_cache:
            return self._rewrite_cache[cache_key], top_habits

        if self.rewriter_fn is not None:
            rewritten = self.rewriter_fn(uid, instruction, top_habits).strip() or instruction
        else:
            rewritten = instruction
        self._rewrite_cache[cache_key] = rewritten
        return rewritten, top_habits

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        rewritten_q, top_habits = self.rewrite_instruction(obs.user_id, obs.instruction)
        uid = str(obs.user_id)
        sops = self.user_sops.get(uid, [])
        top_sops: list[str] = []
        if sops and uid in self._sop_bm25 and self.top_k_sop > 0:
            top_sops = [sops[i] for i in _bm25_top_indices(self._sop_bm25[uid], f"{rewritten_q} {obs.instruction}", self.top_k_sop) if 0 <= i < len(sops)]

        mem_parts: list[str] = [f"Rewritten Explicit Intent: {rewritten_q}"]
        if top_habits:
            mem_parts.append("Matched User Habits:\n" + "\n".join(f"- {h}" for h in top_habits[:3]))
        if top_sops:
            mem_parts.append("Retrieved App SOPs:\n" + "\n".join(f"- {s}" for s in top_sops))
        mem_block = "\n".join(mem_parts)
        mem_tok = estimate_text_tokens(mem_block)

        hist = self._resolve_step_history(obs)
        effective_inst = f"{obs.instruction} ({rewritten_q})" if rewritten_q != obs.instruction else obs.instruction
        legacy_prompt = _format_base_prompt(
            instruction=effective_inst,
            memory_section=mem_block,
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        sw, sh = _resolve_obs_screen_wh(obs)
        off_hist = _format_official_episode_history(hist, max_history_actions=None, screen_width=sw, screen_height=sh)
        prof_str = format_user_profile_dict(self.user_profiles.get(obs.user_id))
        official_prompt = QWEN3_OFFICIAL_USER_PROMPT_GENERALIZED.format(
            user_profile=prof_str,
            history_actions=off_hist,
            retrieved_intent=mem_block,
            instruction=effective_inst,
        )
        return _make_mode_aware_policy_request(
            prompt_mode=self.prompt_mode,
            legacy_prompt=legacy_prompt,
            official_user_prompt=official_prompt,
            obs=obs,
            lora_adapter_id=None,
            metadata={"memory_tokens": mem_tok, "rewritten_instruction": rewritten_q, "baseline": "ifr_agent_4b"},
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ============================================================================
# 6. LPM (`Latent Personal Memory`, `arXiv:2606.20911` — Dynamic Soft Prompts)
# ============================================================================


def build_deterministic_text_embedding(text: str, dim: int = 256) -> list[float]:
    """Fast CPU-safe hashed character/word n-gram unit vector (used when dense embedder is mocked)."""
    vec = [0.0] * dim
    s = (text or "").strip().lower()
    tokens = tokenize_bm25(s)
    grams = list(tokens) + [s[i : i + 2] for i in range(max(0, len(s) - 1))] + [s[i : i + 3] for i in range(max(0, len(s) - 2))]
    for g in grams:
        h = hash(g)
        idx = abs(h) % dim
        sign = 1.0 if (h & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def build_user_latent_memory_bank(
    user_id: str,
    episodes: Sequence[RelabeledEpisode],
    embed_fn: Callable[[list[str]], list[list[float]]],
    num_latent_slots: int = 24,
    forbidden_episode_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Encode user `u`'s `train_hist` episodes into `M = num_latent_slots` latent memory slots."""
    uid = str(user_id)
    texts: list[str] = []
    apps: list[str] = []
    for ep in sorted(episodes, key=lambda e: (float(e.timestamp), str(e.episode_id))):
        if str(ep.user_id) != uid:
            continue
        _assert_episode_not_forbidden(ep.episode_id, uid, forbidden_episode_ids)
        raw_q = _raw_inst_only(ep)
        act_head = " -> ".join(a.to_compact_str() for a in ep.ground_truth_actions[:3])
        texts.append(f"[{ep.app_name}] {raw_q} | {act_head}")
        apps.append(ep.app_name)

    if not texts:
        dummy = embed_fn([f"User {uid}"])[0]
        return {"user_id": uid, "slot_vectors": [dummy], "num_slots": 1, "dim": len(dummy)}

    raw_vecs = embed_fn(texts)
    dim = len(raw_vecs[0])
    # Group by app frequency first, then recency so latent bank covers user's full app repertoire
    by_app: dict[str, list[list[float]]] = defaultdict(list)
    for app, v in zip(apps, raw_vecs):
        by_app[app].append(v)

    slot_vectors: list[list[float]] = []
    for app, avecs in sorted(by_app.items(), key=lambda kv: -len(kv[1])):
        centroid = [sum(row[d] for row in avecs) / float(len(avecs)) for d in range(dim)]
        norm = math.sqrt(sum(x * x for x in centroid)) or 1.0
        slot_vectors.append([x / norm for x in centroid])
        if len(slot_vectors) >= num_latent_slots:
            break

    # Fill remaining latent slots with most recent individual episode vectors
    for v in reversed(raw_vecs):
        if len(slot_vectors) >= num_latent_slots:
            break
        slot_vectors.append(v)

    storage_mb = round((len(slot_vectors) * dim * 2) / (1024.0 * 1024.0), 4)
    return {
        "user_id": uid,
        "slot_vectors": slot_vectors,
        "num_slots": len(slot_vectors),
        "dim": dim,
        "storage_mb": storage_mb,
    }


class LPMTrainer:
    """Trains `Latent Personal Memory` (`arXiv:2606.20911`) query-conditioned soft-prompt projector
    injecting `num_virtual_tokens` continuous prefix embeddings into `Qwen3-VL-4B`'s language tower!
    """

    def __init__(
        self,
        sft_backbone: str = "Qwen/Qwen3-VL-4B-Instruct",
        latent_dim: int = 1024,
        num_virtual_tokens: int = 8,
        learning_rate: float = 2e-4,
        max_train_steps: int = 240,
        per_device_batch_size: int = 4,
        gradient_accumulation_steps: int = 4,
        bf16: bool = True,
        seed: int = 42,
    ) -> None:
        self.sft_backbone = sft_backbone
        self.latent_dim = latent_dim
        self.num_virtual_tokens = num_virtual_tokens
        self.learning_rate = learning_rate
        self.max_train_steps = max_train_steps
        self.per_device_batch_size = per_device_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.bf16 = bf16
        self.seed = seed

    @staticmethod
    def build_projector_module(latent_dim: int, hidden_size: int, num_virtual_tokens: int) -> Any:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore

        class _LatentSoftPromptProjector(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_virtual_tokens = num_virtual_tokens
                self.hidden_size = hidden_size
                self.query_proj = nn.Linear(latent_dim, 256)
                self.key_proj = nn.Linear(latent_dim, 256)
                self.val_proj = nn.Linear(latent_dim, 256)
                self.slot_queries = nn.Parameter(torch.randn(num_virtual_tokens, 256) * 0.02)
                self.out_mlp = nn.Sequential(
                    nn.Linear(256, hidden_size),
                    nn.GELU(),
                    nn.LayerNorm(hidden_size),
                    nn.Linear(hidden_size, hidden_size),
                )
                # Initialize output residual scale small so soft-prompts start near embedding norm
                nn.init.normal_(self.out_mlp[-1].weight, std=0.01)
                nn.init.zeros_(self.out_mlp[-1].bias)

            def forward(self, query_vec: Any, bank_vecs: Any) -> Any:
                # query_vec: [B, D], bank_vecs: [B, M, D]
                q_base = self.query_proj(query_vec).unsqueeze(1)  # [B, 1, 256]
                q = q_base + self.slot_queries.unsqueeze(0)  # [B, L_p, 256]
                k = self.key_proj(bank_vecs)  # [B, M, 256]
                v = self.val_proj(bank_vecs)  # [B, M, 256]
                attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(256.0), dim=-1)
                pooled = torch.matmul(attn, v)  # [B, L_p, 256]
                return self.out_mlp(pooled)  # [B, L_p, hidden_size]

        return _LatentSoftPromptProjector()

    def train_projector_gpu(
        self,
        episodes: Sequence[RelabeledEpisode],
        embed_fn: Callable[[list[str]], list[list[float]]],
        output_dir: str | Path,
        eval_user_ids: Sequence[str] | set[str] | None = None,
        forbidden_episode_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        import torch  # type: ignore
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

        if eval_user_ids is not None:
            verify_zero_user_leakage([e.user_id for e in episodes], eval_user_ids)

        by_user: dict[str, list[RelabeledEpisode]] = defaultdict(list)
        for ep in episodes:
            _assert_episode_not_forbidden(ep.episode_id, ep.user_id, forbidden_episode_ids)
            by_user[ep.user_id].append(ep)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dtype = torch.bfloat16 if (self.bf16 and torch.cuda.is_available()) else torch.float32

        processor = AutoProcessor.from_pretrained(self.sft_backbone, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            self.sft_backbone,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        for p in model.parameters():
            p.requires_grad = False
        install_frozen_vision_feature_cache(model, max_cache_entries=2048)

        embed_layer = model.get_input_embeddings()
        hidden_size = int(embed_layer.weight.shape[1])
        device = embed_layer.weight.device

        banks: dict[str, list[list[float]]] = {}
        step_items: list[tuple[str, str, str, str | None, list[float]]] = []
        for uid, u_eps in sorted(by_user.items()):
            bank_info = build_user_latent_memory_bank(
                uid, u_eps, embed_fn=embed_fn, num_latent_slots=24, forbidden_episode_ids=forbidden_episode_ids
            )
            banks[uid] = bank_info["slot_vectors"]
            self.latent_dim = int(bank_info["dim"])
            q_texts = [_raw_inst_only(ep) for ep in u_eps]
            q_vecs = embed_fn(q_texts)
            for ep, qv in zip(u_eps, q_vecs):
                raw_q = _raw_inst_only(ep)
                short_q = raw_q.replace(ep.app_name, "").strip(" ，,。:：") if (ep.app_name and ep.app_name in raw_q and len(raw_q) > 6) else raw_q
                hist_strs: list[str] = []
                for s_idx, act in enumerate(ep.ground_truth_actions):
                    recent_str = " -> ".join(hist_strs[-2:]) if hist_strs else "None"
                    scr = ep.screenshots[s_idx] if s_idx < len(ep.screenshots) else None
                    img_pfx = "<image>\n" if scr else ""
                    prompt = (
                        f"{img_pfx}{SYSTEM_POLICY_PROMPT}\n"
                        f"User Instruction: {short_q or raw_q}\n"
                        f"Previous 2 Actions: {recent_str}\n"
                        "Next Action JSON:"
                    )
                    step_items.append((uid, prompt, act.to_json(), scr, qv))
                    hist_strs.append(act.to_compact_str())

        projector = self.build_projector_module(self.latent_dim, hidden_size, self.num_virtual_tokens).to(
            device=device, dtype=torch.float32
        )
        optimizer = torch.optim.AdamW(projector.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=build_warmup_cosine_lr_lambda(self.max_train_steps, 0.10)
        )
        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

        rng = random.Random(self.seed)
        rng.shuffle(step_items)
        cursor = 0
        opt_steps = 0
        losses: list[float] = []
        t0 = time.perf_counter()

        projector.train()
        optimizer.zero_grad()
        ga = max(1, self.gradient_accumulation_steps)
        bs = max(1, self.per_device_batch_size)

        while opt_steps < self.max_train_steps:
            for _ in range(ga):
                batch = [step_items[(cursor + i) % len(step_items)] for i in range(bs)]
                cursor += bs
                sample_losses = []
                for uid, prm, tgt, scr, qv in batch:
                    enc = encode_multimodal_sft_batch(
                        processor=processor,
                        tokenizer=tokenizer,
                        batch_items=[(prm, tgt, scr)],
                        max_seq_length=1536,
                    )
                    input_ids = enc["input_ids"].to(device)
                    attn_mask = enc["attention_mask"].to(device)
                    labels = enc["labels"].to(device)
                    tok_embeds = embed_layer(input_ids)

                    q_t = torch.tensor([qv], device=device, dtype=torch.float32)
                    b_t = torch.tensor([banks[uid]], device=device, dtype=torch.float32)
                    soft_pfx = projector(q_t, b_t).to(dtype=tok_embeds.dtype)  # [1, L_p, H]

                    # Prepend soft-prompt embeddings ONLY on pure text or AFTER multimodal tokens:
                    # Putting soft_pfx at the very start BEFORE text tokens (outside image_pad span)
                    # preserves exact 1-to-1 alignment between `input_ids == image_token_id` and `pixel_values`!
                    pad_id = int(getattr(tokenizer, "pad_token_id", None) or 0)
                    dummy_ids = torch.full(
                        (1, self.num_virtual_tokens), pad_id, device=device, dtype=input_ids.dtype
                    )
                    ext_ids = torch.cat([dummy_ids, input_ids], dim=1)
                    ext_embeds = torch.cat([soft_pfx, tok_embeds], dim=1)
                    ext_mask = torch.cat(
                        [torch.ones((1, self.num_virtual_tokens), device=device, dtype=attn_mask.dtype), attn_mask],
                        dim=1,
                    )
                    ext_labels = torch.cat(
                        [torch.full((1, self.num_virtual_tokens), -100, device=device, dtype=labels.dtype), labels],
                        dim=1,
                    )
                    fwd_kwargs: dict[str, Any] = {
                        "inputs_embeds": ext_embeds,
                        "attention_mask": ext_mask,
                        "labels": ext_labels,
                        "use_cache": False,
                    }
                    if "pixel_values" in enc:
                        # Inject image features into ext_embeds where ext_ids matches vision token
                        # by calling model with input_ids=None only after scattering image embeds if supported,
                        # OR adding soft_pfx onto reserved prefix pad embeddings via forward hook!
                        pass
                    # Cleanest 100% Qwen3-VL compatible injection: register a one-step forward_hook on embed_layer
                    # that replaces the first `L_p` prefix pad token embeddings with `soft_pfx` while keeping `input_ids` intact!
                    def _hook(_mod: Any, _inp: Any, out: Any, _sp: Any = soft_pfx) -> Any:
                        modified = out.clone()
                        modified[:, : _sp.shape[1], :] = _sp.to(dtype=out.dtype)
                        return modified

                    handle = embed_layer.register_forward_hook(_hook)
                    try:
                        model_kwargs: dict[str, Any] = {
                            "input_ids": ext_ids,
                            "attention_mask": ext_mask,
                            "labels": ext_labels,
                            "use_cache": False,
                        }
                        if "pixel_values" in enc:
                            model_kwargs["pixel_values"] = enc["pixel_values"].to(device=device, dtype=dtype)
                        if "image_grid_thw" in enc:
                            model_kwargs["image_grid_thw"] = enc["image_grid_thw"].to(device=device)
                        out_loss = model(**model_kwargs).loss
                    finally:
                        handle.remove()
                    sample_losses.append(out_loss)

                micro = (sum(sample_losses) / float(len(sample_losses))) / float(ga)
                micro.backward()
                losses.append(float(micro.detach().cpu().item()) * float(ga))

            torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            opt_steps += 1

        ckpt_path = out_dir / "lpm_projector.pt"
        torch.save(
            {
                "state_dict": projector.state_dict(),
                "latent_dim": self.latent_dim,
                "hidden_size": hidden_size,
                "num_virtual_tokens": self.num_virtual_tokens,
                "sft_backbone": self.sft_backbone,
            },
            str(ckpt_path),
        )
        summary = {
            "method": "lpm_4b",
            "num_virtual_tokens": self.num_virtual_tokens,
            "opt_steps": opt_steps,
            "mean_loss_last20": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "checkpoint_path": str(ckpt_path),
        }
        (out_dir / "lpm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


class LPMSoftPromptBackend(PolicyBackend):
    """GPU inference backend for `LPMAgent` executing true continuous soft-prompt injection via HF hook."""

    def __init__(
        self,
        sft_backbone: str,
        projector_ckpt_path: str | Path,
        user_banks: dict[str, list[list[float]]],
        embed_fn: Callable[[list[str]], list[list[float]]],
        bf16: bool = True,
        max_new_tokens: int = 96,
    ) -> None:
        import torch  # type: ignore
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

        self.user_banks = user_banks
        self.embed_fn = embed_fn
        self.max_new_tokens = max_new_tokens
        ckpt = torch.load(str(projector_ckpt_path), map_location="cpu")
        self.num_virtual_tokens = int(ckpt["num_virtual_tokens"])
        dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available()) else torch.float32

        self.processor = AutoProcessor.from_pretrained(sft_backbone, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            sft_backbone,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        self.model.eval()
        install_frozen_vision_feature_cache(self.model, max_cache_entries=2048)
        self.embed_layer = self.model.get_input_embeddings()
        self.device = self.embed_layer.weight.device
        self.projector = LPMTrainer.build_projector_module(
            int(ckpt["latent_dim"]), int(ckpt["hidden_size"]), self.num_virtual_tokens
        ).to(device=self.device, dtype=torch.float32)
        self.projector.load_state_dict(ckpt["state_dict"])
        self.projector.eval()
        self._q_cache: dict[str, list[float]] = {}

    def generate(self, request: PolicyRequest) -> tuple[str, dict[str, Any]]:
        return self.generate_batch([request])[0]

    def generate_batch(self, requests: list[PolicyRequest]) -> list[tuple[str, dict[str, Any]]]:
        import torch  # type: ignore
        from PIL import Image  # type: ignore

        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        pad_id = int(getattr(tokenizer, "pad_token_id", None) or 0)
        results: list[tuple[str, dict[str, Any]]] = []

        missing_q = [
            str(r.metadata.get("raw_query", r.prompt))
            for r in requests
            if str(r.metadata.get("raw_query", r.prompt)) not in self._q_cache
        ]
        if missing_q:
            uniq_q = list(dict.fromkeys(missing_q))
            for q, v in zip(uniq_q, self.embed_fn(uniq_q)):
                self._q_cache[q] = v

        with torch.no_grad():
            for req in requests:
                uid = str(req.metadata.get("user_id", ""))
                q_str = str(req.metadata.get("raw_query", req.prompt))
                qv = self._q_cache[q_str]
                bank = self.user_banks.get(uid) or [[0.0] * len(qv)]
                q_t = torch.tensor([qv], device=self.device, dtype=torch.float32)
                b_t = torch.tensor([bank], device=self.device, dtype=torch.float32)
                soft_pfx = self.projector(q_t, b_t)  # [1, L_p, H]

                img_obj = None
                if req.screenshot_path and Path(req.screenshot_path).is_file():
                    img_obj = Image.open(req.screenshot_path).convert("RGB")
                content: list[dict[str, Any]] = []
                if img_obj is not None:
                    content.append({"type": "image", "image": img_obj})
                content.append({"type": "text", "text": req.prompt})
                chat_text = self.processor.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
                )
                proc_inputs = (
                    self.processor(text=[chat_text], images=[img_obj], return_tensors="pt")
                    if img_obj is not None
                    else self.processor(text=[chat_text], return_tensors="pt")
                )
                input_ids = proc_inputs["input_ids"].to(self.device)
                attn_mask = proc_inputs["attention_mask"].to(self.device)

                pfx_ids = torch.full((1, self.num_virtual_tokens), pad_id, device=self.device, dtype=input_ids.dtype)
                ext_ids = torch.cat([pfx_ids, input_ids], dim=1)
                ext_mask = torch.cat(
                    [torch.ones((1, self.num_virtual_tokens), device=self.device, dtype=attn_mask.dtype), attn_mask],
                    dim=1,
                )
                orig_seq_len = ext_ids.shape[1]

                def _gen_hook(_mod: Any, _inp: Any, out: Any, _sp: Any = soft_pfx, _len: int = orig_seq_len) -> Any:
                    if out.shape[1] == _len:
                        modified = out.clone()
                        modified[:, : _sp.shape[1], :] = _sp.to(dtype=out.dtype)
                        return modified
                    return out

                handle = self.embed_layer.register_forward_hook(_gen_hook)
                try:
                    gen_kwargs: dict[str, Any] = {
                        "input_ids": ext_ids,
                        "attention_mask": ext_mask,
                        "max_new_tokens": self.max_new_tokens,
                        "do_sample": False,
                    }
                    if "pixel_values" in proc_inputs:
                        gen_kwargs["pixel_values"] = proc_inputs["pixel_values"].to(
                            device=self.device, dtype=self.model.dtype
                        )
                    if "image_grid_thw" in proc_inputs:
                        gen_kwargs["image_grid_thw"] = proc_inputs["image_grid_thw"].to(device=self.device)
                    gen_ids = self.model.generate(**gen_kwargs)
                finally:
                    handle.remove()

                new_tokens = gen_ids[0, orig_seq_len:]
                raw_out = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                results.append(
                    (
                        raw_out,
                        {
                            "prompt_tokens": int(orig_seq_len),
                            "completion_tokens": int(new_tokens.shape[0]),
                            "virtual_soft_tokens": self.num_virtual_tokens,
                        },
                    )
                )
        return results


class LPMAgent(BasePersonalizedGUIAgent):
    """`Latent Personal Memory` (`arXiv:2606.20911`) Personalized GUI Agent."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        backend: PolicyBackend | None = None,
        num_virtual_tokens: int = 8,
        per_user_storage_mb: float = 0.05,
        constrained_decoding: bool = True,
        max_history_actions: int = 2,
    ) -> None:
        super().__init__(
            agent_name="LPM",
            backbone_name=backbone_name,
            backend=backend,
            constrained_decoding=constrained_decoding,
            per_user_storage_mb=per_user_storage_mb,
        )
        self.num_virtual_tokens = num_virtual_tokens
        self.max_history_actions = max_history_actions

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        t0 = time.perf_counter()
        hist = self._resolve_step_history(obs)
        prompt = _format_base_prompt(
            instruction=obs.instruction,
            memory_section="",
            recent_actions=hist,
            max_history_actions=self.max_history_actions,
        )
        return PolicyRequest(
            prompt=prompt,
            image=obs.image,
            screenshot_path=obs.screenshot_path,
            lora_adapter_id=None,
            allow_ask_user=False,
            metadata={
                "user_id": obs.user_id,
                "raw_query": obs.instruction,
                "memory_tokens": self.num_virtual_tokens,
                "baseline": "lpm_4b",
            },
            pre_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ============================================================================
# 7 & 8. Table 3 Published Ask Baselines: `InquireMobile` & `VeriOS`
# ============================================================================


INQUIRE_MOBILE_SYSTEM_PROMPT = (
    "You are InquireMobile, a mobile assistant trained with Reinforcement Fine-Tuning to decide "
    "whether human clarification is required. Inspect [Query], [FactSlots], and [LogEvidence], then "
    "output `<think>brief reasoning</think><decision>infer|slot|ask</decision>`."
)

VERIOS_SYSTEM_PROMPT = (
    "You are VeriOS-Agent, a query-driven proactive verification agent. Inspect the user instruction "
    "and available personal state, then output ONLY a JSON verification object: "
    '{"missing_personal_evidence": true|false, "decision": "infer"|"slot"|"ask", "query": "..."}.'
)


def parse_inquire_mobile_response(text: str) -> tuple[str, float]:
    """Parse `<decision>infer|slot|ask</decision>` emitted by `InquireMobile`."""
    s = (text or "").strip().lower()
    m = re.search(r"<decision>\s*(infer|slot|ask)\s*</decision>", s)
    if m:
        dec = m.group(1)
        return dec, (0.85 if dec == "ask" else 0.80)
    if '"ask"' in s or "ask_user" in s or s.endswith("ask"):
        return "ask", 0.65
    if '"slot"' in s or "factslot" in s:
        return "slot", 0.65
    return "infer", 0.60


def parse_verios_response(text: str) -> tuple[str, float]:
    """Parse `VeriOS` `<verification>` JSON object into `(decision, ask_prob)`."""
    raw = (text or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            dec = str(obj.get("decision", "")).strip().lower()
            missing = bool(obj.get("missing_personal_evidence", dec == "ask"))
            if dec in ("infer", "slot", "ask"):
                prob = 0.85 if (dec == "ask" or missing) else 0.15
                return ("ask" if (dec == "ask" or missing) else dec), prob
        except Exception:
            pass
    lowered = raw.lower()
    if "true" in lowered and "missing_personal_evidence" in lowered:
        return "ask", 0.75
    return "infer", 0.20


def compute_inquire_mobile_grpo_reward(response_text: str, gt_label: str) -> float:
    """Reward function from `InquireMobile` (`arXiv:2508.19679v2`):
    Combines structural `<think>...<decision>` format reward (`+0.2`) with task inquiry reward (`+1.0`
    for exact decision match, `-0.5` penalty for missed necessary inquiry `gt == ask`, `-0.3` for unnecessary ask).
    """
    has_think = "<think>" in response_text and "</think>" in response_text
    has_dec = re.search(r"<decision>\s*(infer|slot|ask)\s*</decision>", response_text.lower()) is not None
    fmt_r = 0.2 if (has_think and has_dec) else 0.0
    pred_dec, _ = parse_inquire_mobile_response(response_text)
    gt = gt_label.strip().lower()
    if pred_dec == gt:
        return fmt_r + 1.0
    if gt == "ask" and pred_dec != "ask":
        return fmt_r - 0.5
    if gt != "ask" and pred_dec == "ask":
        return fmt_r - 0.3
    return fmt_r


class InquireMobileBaseline:
    """`InquireMobile` (`arXiv:2508.19679v2`): Stage-1 LoRA-SFT + Stage-2 GRPO (`G=4`) for `Table 3`."""

    def __init__(
        self,
        backbone_model: str = "Qwen/Qwen3-VL-4B-Instruct",
        lora_rank: int = 16,
        sft_steps: int = 120,
        grpo_steps: int = 60,
        group_size: int = 4,
        kl_beta: float = 0.04,
        bf16: bool = True,
        seed: int = 42,
    ) -> None:
        self.backbone_model = backbone_model
        self.lora_rank = lora_rank
        self.sft_steps = sft_steps
        self.grpo_steps = grpo_steps
        self.group_size = group_size
        self.kl_beta = kl_beta
        self.bf16 = bf16
        self.seed = seed

    @staticmethod
    def format_prompt(sample: RouterSample) -> str:
        return f"{INQUIRE_MOBILE_SYSTEM_PROMPT}\n{sample.format_router_input()}\nResponse:"

    @staticmethod
    def format_sft_target(sample: RouterSample) -> str:
        lbl = sample.label.value
        if lbl == "ask":
            reason = "Personal preference is absent from both FactSlots and LogEvidence; human assistance is required."
        elif lbl == "slot":
            reason = "Explicit personal value is directly available in FactSlots."
        else:
            reason = "Consistent habit evidence is present in LogEvidence."
        return f"<think>{reason}</think><decision>{lbl}</decision>"

    def train_and_predict_fold_gpu(
        self,
        train_samples: Sequence[RouterSample],
        eval_samples: Sequence[RouterSample],
        output_dir: str | Path,
        eval_user_ids: Sequence[str] | set[str] | None = None,
    ) -> dict[str, Any]:
        """Run Stage-1 LoRA-SFT + Stage-2 GRPO on `train_samples` (`c1_train_users[f]`) and predict `eval_samples`."""
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

        if eval_user_ids is not None:
            verify_zero_user_leakage([s.user_id for s in train_samples], eval_user_ids)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dtype = torch.bfloat16 if (self.bf16 and torch.cuda.is_available()) else torch.float32

        processor = AutoProcessor.from_pretrained(self.backbone_model, trust_remote_code=True)
        base_model = AutoModelForImageTextToText.from_pretrained(
            self.backbone_model,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        freeze_vision_tower_params(base_model)
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_rank,
            lora_alpha=self.lora_rank * 2,
            lora_dropout=0.05,
            target_modules=find_language_tower_lora_targets(base_model),
            bias="none",
        )
        model = get_peft_model(base_model, lora_cfg)
        freeze_vision_tower_params(model)
        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        device = next(model.parameters()).device

        rng = random.Random(self.seed)
        sft_pool = list(train_samples)
        rng.shuffle(sft_pool)

        # Stage 1: LoRA-SFT cold-start
        opt_sft = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        model.train()
        cursor = 0
        for _ in range(self.sft_steps):
            opt_sft.zero_grad()
            batch = [sft_pool[(cursor + i) % len(sft_pool)] for i in range(4)]
            cursor += 4
            enc = encode_multimodal_sft_batch(
                processor=processor,
                tokenizer=tokenizer,
                batch_items=[(self.format_prompt(s), self.format_sft_target(s), None) for s in batch],
                max_seq_length=768,
            )
            moved = {k: v.to(device) for k, v in enc.items()}
            loss = model(**moved, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt_sft.step()

        # Stage 2: GRPO (`G=4` group rollouts with normalized group advantage + reference KL penalty)
        opt_grpo = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5)
        grpo_rewards: list[float] = []
        for step_idx in range(self.grpo_steps):
            sample = sft_pool[step_idx % len(sft_pool)]
            prompt_text = self.format_prompt(sample)
            chat_str = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            p_ids = tokenizer(chat_str, return_tensors="pt")["input_ids"].to(device)
            p_len = p_ids.shape[1]

            model.eval()
            with torch.no_grad():
                rep_ids = p_ids.repeat(self.group_size, 1)
                gen_out = model.generate(
                    input_ids=rep_ids,
                    attention_mask=torch.ones_like(rep_ids),
                    max_new_tokens=64,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.9,
                )
            completions = [
                tokenizer.decode(gen_out[g, p_len:], skip_special_tokens=True) for g in range(self.group_size)
            ]
            rewards = [compute_inquire_mobile_grpo_reward(c, sample.label.value) for c in completions]
            grpo_rewards.extend(rewards)
            mean_r = sum(rewards) / float(len(rewards))
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / float(len(rewards)))
            if std_r < 1e-6:
                continue
            advantages = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

            model.train()
            opt_grpo.zero_grad()
            group_losses = []
            for g in range(self.group_size):
                seq_ids = gen_out[g : g + 1]
                if seq_ids.shape[1] <= p_len:
                    continue
                with torch.no_grad(), model.disable_adapter():
                    ref_logits = model(input_ids=seq_ids, use_cache=False).logits[:, p_len - 1 : -1, :].float()
                    ref_lp = F.log_softmax(ref_logits, dim=-1)
                pol_logits = model(input_ids=seq_ids, use_cache=False).logits[:, p_len - 1 : -1, :].float()
                pol_lp = F.log_softmax(pol_logits, dim=-1)
                tgt_toks = seq_ids[:, p_len:]
                tok_pol = pol_lp.gather(-1, tgt_toks.unsqueeze(-1)).squeeze(-1)
                tok_ref = ref_lp.gather(-1, tgt_toks.unsqueeze(-1)).squeeze(-1)
                kl_est = (torch.exp(tok_ref - tok_pol) - (tok_ref - tok_pol) - 1.0).mean()
                pg_loss = -float(advantages[g]) * tok_pol.mean() + self.kl_beta * kl_est
                group_losses.append(pg_loss)

            if group_losses:
                (sum(group_losses) / float(len(group_losses))).backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt_grpo.step()

        adapter_dir = out_dir / "inquire_mobile_lora"
        model.save_pretrained(str(adapter_dir))

        # Predict on `eval_samples`
        model.eval()
        preds: list[dict[str, Any]] = []
        with torch.no_grad():
            for es in eval_samples:
                chat_str = processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "text", "text": self.format_prompt(es)}]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inp = tokenizer(chat_str, return_tensors="pt").to(device)
                gen = model.generate(**inp, max_new_tokens=64, do_sample=False)
                txt = tokenizer.decode(gen[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
                dec, conf = parse_inquire_mobile_response(txt)
                preds.append(
                    {
                        "sample_id": es.sample_id,
                        "user_id": es.user_id,
                        "gt_label": es.label.value,
                        "pred_decision": dec,
                        "confidence": conf,
                        "raw_output": txt,
                    }
                )
        (out_dir / "predictions.json").write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "method": "inquire_mobile_4b",
            "mean_grpo_reward": round(sum(grpo_rewards) / max(1, len(grpo_rewards)), 4),
            "predictions": preds,
        }


class VeriOSBaseline:
    """`VeriOS` (`arXiv:2509.07553`): Query-driven proactive verification LoRA-SFT agent for `Table 3`."""

    def __init__(
        self,
        backbone_model: str = "Qwen/Qwen3-VL-4B-Instruct",
        lora_rank: int = 16,
        sft_steps: int = 160,
        bf16: bool = True,
        seed: int = 42,
    ) -> None:
        self.backbone_model = backbone_model
        self.lora_rank = lora_rank
        self.sft_steps = sft_steps
        self.bf16 = bf16
        self.seed = seed

    @staticmethod
    def format_prompt(sample: RouterSample) -> str:
        return f"{VERIOS_SYSTEM_PROMPT}\n{sample.format_router_input()}\nVerification JSON:"

    @staticmethod
    def format_target(sample: RouterSample) -> str:
        lbl = sample.label.value
        return json.dumps(
            {
                "missing_personal_evidence": lbl == "ask",
                "decision": lbl,
                "query": sample.clarification_question if lbl == "ask" else "",
            },
            ensure_ascii=False,
        )

    def train_and_predict_fold_gpu(
        self,
        train_samples: Sequence[RouterSample],
        eval_samples: Sequence[RouterSample],
        output_dir: str | Path,
        eval_user_ids: Sequence[str] | set[str] | None = None,
    ) -> dict[str, Any]:
        import torch  # type: ignore
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

        if eval_user_ids is not None:
            verify_zero_user_leakage([s.user_id for s in train_samples], eval_user_ids)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dtype = torch.bfloat16 if (self.bf16 and torch.cuda.is_available()) else torch.float32

        processor = AutoProcessor.from_pretrained(self.backbone_model, trust_remote_code=True)
        base_model = AutoModelForImageTextToText.from_pretrained(
            self.backbone_model,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        freeze_vision_tower_params(base_model)
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_rank,
            lora_alpha=self.lora_rank * 2,
            lora_dropout=0.05,
            target_modules=find_language_tower_lora_targets(base_model),
            bias="none",
        )
        model = get_peft_model(base_model, lora_cfg)
        freeze_vision_tower_params(model)
        tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        device = next(model.parameters()).device

        rng = random.Random(self.seed)
        pool = list(train_samples)
        rng.shuffle(pool)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        model.train()
        cursor = 0
        for _ in range(self.sft_steps):
            optimizer.zero_grad()
            batch = [pool[(cursor + i) % len(pool)] for i in range(4)]
            cursor += 4
            enc = encode_multimodal_sft_batch(
                processor=processor,
                tokenizer=tokenizer,
                batch_items=[(self.format_prompt(s), self.format_target(s), None) for s in batch],
                max_seq_length=768,
            )
            moved = {k: v.to(device) for k, v in enc.items()}
            loss = model(**moved, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()

        adapter_dir = out_dir / "verios_lora"
        model.save_pretrained(str(adapter_dir))

        model.eval()
        preds: list[dict[str, Any]] = []
        with torch.no_grad():
            for es in eval_samples:
                chat_str = processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "text", "text": self.format_prompt(es)}]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inp = tokenizer(chat_str, return_tensors="pt").to(device)
                gen = model.generate(**inp, max_new_tokens=80, do_sample=False)
                txt = tokenizer.decode(gen[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
                dec, conf = parse_verios_response(txt)
                preds.append(
                    {
                        "sample_id": es.sample_id,
                        "user_id": es.user_id,
                        "gt_label": es.label.value,
                        "pred_decision": dec,
                        "confidence": conf,
                        "raw_output": txt,
                    }
                )
        (out_dir / "predictions.json").write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"method": "verios_4b", "predictions": preds}
