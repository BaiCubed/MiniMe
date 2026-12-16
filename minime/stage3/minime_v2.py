"""MiniMe-v2: stage-aware habit cue on top of MiniMe (C1 + C3 + C4 + fallback).

Diagnosis from Stage 2 (G1): MiniMe's in-app accuracy (steps > 0) already matches C1 + RAG
(36.05% vs 36.41% SSR), so the whole CSR gap comes from step 0 (choosing the user's app:
46.3% vs 74.6%). Long retrieved trajectories, however, hurt in-app steps for plain backbones
(RAG top-k SSR after step 0: 21.1%).

MiniMe-v2 therefore injects evidence ONLY at step 0, and only in a compact form:
  "Habit cue": the k most similar past requests of this user (from train_hist only),
  each rendered as `<request> -> <app>` (no action trajectories), <= `max_cue_tokens`.
From step 1 on, the prompt is identical to MiniMe (weights only), so in-app behaviour is
unchanged and the per-step context stays constant.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

from minime.agent.base import AgentObservation, PolicyRequest, StepPrediction
from minime.agent.minime_agent import MiniMeAgent
from minime.agent.schema import GUIAction, RouterDecision
from minime.agent.textproc import tokenize_mixed
from minime.ask.router import OkapiBM25Index


@dataclass
class HabitDoc:
    episode_id: str
    text: str
    app: str
    vague: str
    explicit: str


class HabitCueIndex:
    """Per-user BM25 index over (vague + explicit instruction) of train_hist episodes -> app."""

    def __init__(self) -> None:
        self._idx: dict[str, OkapiBM25Index] = {}
        self._docs: dict[str, list[HabitDoc]] = {}
        self._app_freq: dict[str, Counter] = {}

    def index_user(self, user_id: str, episodes: Sequence[Any]) -> None:
        docs: list[HabitDoc] = []
        for ep in episodes:
            app = str(getattr(ep, "app_name", "") or "").strip()
            if not app:
                continue
            vague = str(getattr(ep, "vague_instruction", "") or "").strip()
            explicit = str(getattr(ep, "explicit_instruction", "") or "").strip()
            docs.append(HabitDoc(episode_id=str(getattr(ep, "episode_id", "")), text=f"{vague} {explicit} {app}",
                                 app=app, vague=vague, explicit=explicit))
        self._docs[user_id] = docs
        self._idx[user_id] = OkapiBM25Index(documents=[d.text for d in docs])
        self._app_freq[user_id] = Counter(d.app for d in docs)

    def search(self, user_id: str, query: str, top_k: int, exclude_episode_id: str | None = None) -> list[tuple[float, HabitDoc]]:
        idx = self._idx.get(user_id)
        docs = self._docs.get(user_id, [])
        if idx is None or not docs:
            return []
        scores = idx.score_all(query)
        ranked = [i for i in sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
                  if scores[i] > 0 and docs[i].episode_id != (exclude_episode_id or "\0")]
        return [(float(scores[i]), docs[i]) for i in ranked[:top_k]]

    def top_apps(self, user_id: str, n: int) -> list[str]:
        return [a for a, _ in self._app_freq.get(user_id, Counter()).most_common(n)]


class EpisodeCueIndex:
    """Round 3: per-user BM25 over compact past-episode records, identical to the C1+RAG memory
    (`HistoricalEpisodeRecord.format_entry`: ``[app] task='explicit instruction' -> actions=...``).
    Used only at step 0 in MiniMe-v3 (the app-selection step); later steps keep the plain prompt."""

    def __init__(self, max_actions: int = 0, mode: str = "bm25") -> None:
        # max_actions: 0 = full action summary, >0 = first n actions, -1 = no actions (app + task only)
        # mode (analysis only; MiniMe-v3 = bm25): bm25 | random (seeded by user+query) | recent
        self.max_actions = max_actions
        self.mode = mode
        self._idx: dict[str, OkapiBM25Index] = {}
        self._recs: dict[str, list[Any]] = {}

    def index_user(self, user_id: str, records: Sequence[Any]) -> None:
        recs = list(records)
        self._recs[user_id] = recs
        self._idx[user_id] = OkapiBM25Index(documents=[r.format_entry() for r in recs])

    def render(self, rec: Any) -> str:
        if self.max_actions == 0:
            return rec.format_entry()
        if self.max_actions < 0:
            return f"[{rec.app_name}] task={rec.instruction!r}"
        acts = [a for a in str(rec.action_summary).split(" -> ") if a]
        short = " -> ".join(acts[: self.max_actions]) + (" -> ..." if len(acts) > self.max_actions else "")
        return f"[{rec.app_name}] task={rec.instruction!r} -> actions={short}"

    def _select(self, user_id: str, query: str, top_k: int) -> list[Any]:
        recs = self._recs[user_id]
        if self.mode == "recent":
            return list(reversed(recs[-top_k:]))
        if self.mode == "random":
            import hashlib
            import random as _random

            seed = int(hashlib.sha256(f"{user_id}\x00{query}".encode("utf-8")).hexdigest()[:12], 16)
            return _random.Random(seed).sample(recs, min(top_k, len(recs)))
        idx = self._idx[user_id]
        doc_to_i = {d: i for i, d in enumerate(idx.documents)}
        return [recs[doc_to_i[d]] for _, d, _ in idx.search(query, top_k=top_k)]

    def block(self, user_id: str, query: str, top_k: int) -> str:
        if user_id not in self._recs or top_k <= 0 or not self._recs[user_id]:
            return ""
        lines = [self.render(r) for r in self._select(user_id, query, top_k)]
        if not lines:
            return ""
        return "Retrieved Historical Episodes:\n" + "\n".join(f"- {x}" for x in lines)


class AppPriorHead:
    """D1: per-user parametric intent -> app head (multinomial naive Bayes over mixed CJK/ASCII
    tokens of the user's train_hist vague + explicit instructions). Storage: token-count tables
    (KB per user). Predicts a distribution over apps this user has opened before."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self._app_counts: dict[str, Counter] = {}
        self._tok_counts: dict[str, dict[str, Counter]] = {}
        self._vocab: dict[str, set[str]] = {}

    def fit_user(self, user_id: str, episodes: Sequence[Any]) -> None:
        apps: Counter = Counter()
        toks: dict[str, Counter] = defaultdict(Counter)
        vocab: set[str] = set()
        for ep in episodes:
            app = str(getattr(ep, "app_name", "") or "").strip()
            if not app:
                continue
            text = f"{getattr(ep, 'vague_instruction', '') or ''} {getattr(ep, 'explicit_instruction', '') or ''}"
            ts = [t for t in tokenize_mixed(text) if t.strip() and t not in app]
            apps[app] += 1
            toks[app].update(ts)
            vocab.update(ts)
        self._app_counts[user_id] = apps
        self._tok_counts[user_id] = dict(toks)
        self._vocab[user_id] = vocab

    def predict(self, user_id: str, text: str) -> list[tuple[str, float]]:
        apps = self._app_counts.get(user_id)
        if not apps:
            return []
        vocab = self._vocab[user_id]
        q = [t for t in tokenize_mixed(text) if t in vocab]
        total = sum(apps.values())
        V = max(1, len(vocab))
        logp: dict[str, float] = {}
        for app, n in apps.items():
            tc = self._tok_counts[user_id].get(app, Counter())
            denom = sum(tc.values()) + self.alpha * V
            lp = math.log(n / total)
            for t in q:
                lp += math.log((tc.get(t, 0) + self.alpha) / denom)
            logp[app] = lp
        m = max(logp.values())
        z = sum(math.exp(v - m) for v in logp.values())
        return sorted(((a, math.exp(v - m) / z) for a, v in logp.items()), key=lambda x: -x[1])


class MiniMeV2Agent(MiniMeAgent):
    """MiniMe + step-0-only compact habit cue (see module docstring)."""

    def __init__(
        self,
        *args: Any,
        habit_index: HabitCueIndex | None = None,
        cue_top_k: int = 3,
        cue_use_explicit: bool = False,
        cue_add_frequent_apps: int = 0,
        max_cue_tokens: int = 128,
        cue_steps: int = 1,
        app_head: AppPriorHead | None = None,
        head_in_cue: int = 0,
        force_app_threshold: float = 0.0,
        cue_diverse_pool: int = 0,
        episode_index: "EpisodeCueIndex | None" = None,
        episode_top_k: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.episode_index = episode_index
        self.episode_top_k = episode_top_k
        self.habit_index = habit_index
        self.cue_top_k = cue_top_k
        self.cue_use_explicit = cue_use_explicit
        self.cue_add_frequent_apps = cue_add_frequent_apps
        self.max_cue_tokens = max_cue_tokens
        self.cue_steps = cue_steps
        self.app_head = app_head
        self.head_in_cue = head_in_cue
        self.force_app_threshold = force_app_threshold
        # D3 app-diverse cue: retrieve `cue_diverse_pool` hits, keep the best hit per distinct app,
        # show `cue_top_k` distinct apps (raises candidate-app recall at the same token budget).
        self.cue_diverse_pool = cue_diverse_pool

    def build_habit_cue(self, user_id: str, instruction: str) -> str:
        if self.habit_index is None or (self.cue_top_k <= 0 and self.head_in_cue <= 0):
            return ""
        if self.cue_top_k > 0 and self.cue_diverse_pool > 0:
            pool = self.habit_index.search(user_id, instruction, max(self.cue_diverse_pool, self.cue_top_k))
            hits, apps_seen = [], set()
            pool_counts = Counter(h[1].app for h in pool)
            for h in pool:
                if h[1].app in apps_seen:
                    continue
                apps_seen.add(h[1].app)
                hits.append(h)
                if len(hits) >= self.cue_top_k:
                    break
        else:
            pool_counts = None
            hits = self.habit_index.search(user_id, instruction, self.cue_top_k) if self.cue_top_k > 0 else []
        lines: list[str] = []
        seen: set[tuple[str, str]] = set()
        for _, d in hits:
            req = d.explicit if (self.cue_use_explicit and d.explicit) else (d.vague or d.explicit)
            key = (req, d.app)
            if key in seen:
                continue
            seen.add(key)
            if pool_counts is not None:
                n_pool = sum(pool_counts.values())
                lines.append(f"- \"{req}\" -> {d.app} ({pool_counts[d.app]}/{n_pool} similar past requests)")
            else:
                lines.append(f"- \"{req}\" -> {d.app}")
        if self.app_head is not None and self.head_in_cue > 0:
            preds = self.app_head.predict(user_id, instruction)[: self.head_in_cue]
            if preds:
                lines.append("- Most likely apps for this request: " + ", ".join(f"{a} ({p:.0%})" for a, p in preds))
        if self.cue_add_frequent_apps > 0:
            freq = self.habit_index.top_apps(user_id, self.cue_add_frequent_apps)
            if freq:
                lines.append("- Frequently used apps: " + ", ".join(freq))
        if not lines:
            return ""
        text = CUE_HEADER + "\n" + "\n".join(lines)
        # Hard token budget (approximate with the agent tokenizer helper used elsewhere).
        from minime.agent.base import estimate_text_tokens

        while lines and estimate_text_tokens(text, tokenizer=self.tokenizer) > self.max_cue_tokens:
            lines.pop()
            text = CUE_HEADER + "\n" + "\n".join(lines)
        return text if lines else ""

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest | StepPrediction:
        if obs.step_idx == 0 and self.app_head is not None and self.force_app_threshold > 0:
            t0 = time.perf_counter()
            preds = self.app_head.predict(obs.user_id, obs.instruction)
            if preds and preds[0][1] >= self.force_app_threshold:
                act = GUIAction.open_app(preds[0][0])
                return StepPrediction(
                    predicted_action=act,
                    router_decision=RouterDecision.INFER,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    peak_vram_mb=0.0,
                    raw_output=act.to_json(),
                    retrieved_slots=[],
                    metadata={"app_head_forced": True, "app_head_p": round(preds[0][1], 4),
                              "lora_adapter_id": None},
                )
        req = super()._build_policy_request(obs)
        if not isinstance(req, PolicyRequest) or obs.step_idx >= self.cue_steps:
            return req
        t_rec = time.perf_counter()  # step-0 recall overhead counts toward latency
        if self.episode_index is not None and self.episode_top_k > 0:
            blk = self.episode_index.block(obs.user_id, obs.instruction.strip(), self.episode_top_k)
            if blk:
                m = "\nUser Instruction:"
                p = req.prompt.find(m)
                req.prompt = req.prompt + "\n" + blk if p < 0 else req.prompt[:p] + "\n" + blk + req.prompt[p:]
                req.metadata = {**req.metadata, "episode_cue_chars": len(blk)}
        cue = self.build_habit_cue(obs.user_id, obs.instruction)
        req.pre_latency_ms += (time.perf_counter() - t_rec) * 1000.0
        if not cue:
            return req
        marker = "\nPrevious "
        pos = req.prompt.rfind(marker)
        if pos < 0:
            req.prompt = req.prompt + "\n" + cue
        else:
            req.prompt = req.prompt[:pos] + "\n" + cue + req.prompt[pos:]
        req.metadata = {**req.metadata, "habit_cue_chars": len(cue)}
        return req


# ---------------------------------------------------------------------------
# Round 2 (D2): cue-aware C3 training
# ---------------------------------------------------------------------------

CUE_HEADER = "User Habit Cue (this user's past similar requests -> app they opened):"


def format_habit_cue(hits: Sequence[tuple[float, HabitDoc]], max_lines: int) -> str:
    """Same rendering as `MiniMeV2Agent.build_habit_cue` (vague request -> app, de-duplicated)."""
    lines: list[str] = []
    seen: set[tuple[str, str]] = set()
    for _, d in hits:
        req = d.vague or d.explicit
        if (req, d.app) in seen:
            continue
        seen.add((req, d.app))
        lines.append(f"- \"{req}\" -> {d.app}")
        if len(lines) >= max_lines:
            break
    return (CUE_HEADER + "\n" + "\n".join(lines)) if lines else ""


def insert_cue_into_prompt(prompt: str, cue: str) -> str:
    if not cue:
        return prompt
    pos = prompt.rfind("\nPrevious ")
    return prompt + "\n" + cue if pos < 0 else prompt[:pos] + "\n" + cue + prompt[pos:]


def make_cue_aware_trainer_class(base_cls: type, cue_top_k: int = 3, cue_dropout: float = 0.1, seed: int = 0) -> type:
    """Subclass `PerUserLoRATrainer` so step-0 vague prompts carry a leave-one-out habit cue
    retrieved from the user's OTHER train_hist episodes (never the episode itself), matching the
    inference-time cue. A small fraction of step-0 samples (`cue_dropout`) keep no cue so the
    policy stays robust when retrieval finds nothing."""
    import random

    from minime.train.c3_user_lora import select_and_weight_user_episodes

    class CueAwareTrainer(base_cls):  # type: ignore[misc, valid-type]
        cue_index: HabitCueIndex | None = None

        def build_multitask_steps(self, user_id, episodes, anchor_samples=None, fact_store=None,
                                  episode_weights=None, apply_window_and_recency=True):
            items = super().build_multitask_steps(
                user_id, episodes, anchor_samples=anchor_samples, fact_store=fact_store,
                episode_weights=episode_weights, apply_window_and_recency=apply_window_and_recency,
            )
            if self.cue_index is None:
                return items
            if apply_window_and_recency:
                user_eps, _ = select_and_weight_user_episodes(
                    episodes=episodes, user_id=user_id, history_window=self.config.history_window,
                    recency_decay=self.config.recency_decay, recency_decay_rate=self.config.recency_decay_rate,
                    base_episode_weights=episode_weights,
                )
            else:
                user_eps = [e for e in episodes if str(e.user_id) == str(user_id)]
            rng = random.Random(seed + hash(str(user_id)) % 10_000)
            cursor = 0
            for ep in user_eps:
                n = len(ep.ground_truth_actions)
                if n == 0:
                    continue
                it = items[cursor]
                if rng.random() >= cue_dropout:
                    hits = self.cue_index.search(user_id, ep.vague_instruction, cue_top_k + 2,
                                                 exclude_episode_id=ep.episode_id)
                    it.vague_prompt = insert_cue_into_prompt(it.vague_prompt, format_habit_cue(hits, cue_top_k))
                cursor += n
            if cursor != sum(1 for _ in items):
                raise RuntimeError(f"cue alignment mismatch for user {user_id}: {cursor} vs {len(items)}")
            return items

    return CueAwareTrainer


# ---------------------------------------------------------------------------
# Ablation A5 (- C1): plain backbone + the same step-0 habit cue
# ---------------------------------------------------------------------------

from minime.baselines.context_agents import ZeroMemAgent  # noqa: E402


class CueZeroMemAgent(ZeroMemAgent):
    """Zero-shot backbone with its own (format_fewshot) prompt plus the MiniMe-v2 step-0 habit cue.

    The C1-format MiniMe prompt is out-of-distribution for an untuned backbone (it never emits
    ``open_app``), so the fair "- C1" ablation keeps the backbone's native prompt and only adds the cue.
    """

    build_habit_cue = MiniMeV2Agent.build_habit_cue

    def __init__(self, *args: Any, habit_index: HabitCueIndex | None = None, cue_top_k: int = 3,
                 cue_diverse_pool: int = 0, max_cue_tokens: int = 128, cue_steps: int = 1,
                 tokenizer: Any = None, episode_index: "EpisodeCueIndex | None" = None,
                 episode_top_k: int = 0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.episode_index = episode_index
        self.episode_top_k = episode_top_k
        self.habit_index = habit_index
        self.cue_top_k = cue_top_k
        self.cue_diverse_pool = cue_diverse_pool
        self.max_cue_tokens = max_cue_tokens
        self.cue_steps = cue_steps
        self.cue_use_explicit = False
        self.cue_add_frequent_apps = 0
        self.app_head = None
        self.head_in_cue = 0
        self.tokenizer = tokenizer

    def _build_policy_request(self, obs: AgentObservation) -> PolicyRequest:
        req = super()._build_policy_request(obs)
        if obs.step_idx >= self.cue_steps:
            return req
        if self.episode_index is not None and self.episode_top_k > 0:
            blk = self.episode_index.block(obs.user_id, obs.instruction.strip(), self.episode_top_k)
            if blk:
                m = "## User's query"
                p = req.prompt.rfind(m)
                req.prompt = req.prompt + "\n" + blk if p < 0 else req.prompt[:p] + blk + "\n" + req.prompt[p:]
                req.metadata = {**req.metadata, "episode_cue_chars": len(blk)}
        cue = self.build_habit_cue(obs.user_id, obs.instruction)
        if cue:
            marker = "## User's query"
            pos = req.prompt.rfind(marker)
            req.prompt = req.prompt + "\n" + cue if pos < 0 else req.prompt[:pos] + cue + "\n" + req.prompt[pos:]
            req.metadata = {**req.metadata, "habit_cue_chars": len(cue)}
        return req
