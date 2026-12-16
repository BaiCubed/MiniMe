"""C5 Lightweight Ask Evidence Router, Pure/Rank-BM25 Index, & Asymmetric Over-Asking Loss.

Key architectural invariant (PDF Page 8):
  - Log evidence retrieved via BM25 / small embeddings enters ONLY the C5 router, NEVER the VLM
    policy prompt, preserving constant `O(1)` policy context length regardless of history size.
  - Asymmetric cross-entropy penalizes false-positive `ask` predictions (`over_ask_penalty > 1.0`)
    when personal evidence actually exists (`infer` or `slot`), preventing vanilla SFT over-asking
    (InquireMobile, `2508.19679`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import re
from typing import TYPE_CHECKING, Any, Sequence

from minime.agent.base import estimate_text_tokens
from minime.agent.schema import RouterDecision
from minime.agent.textproc import tokenize_mixed

if TYPE_CHECKING:
    from minime.ask.counterfactual import RouterSample
    from minime.relabel.fact_slots import FactSlotStore

def tokenize_bm25(text: str) -> list[str]:
    """ASCII words + CJK unigrams + within-run CJK bigrams (see `minime.agent.textproc`)."""
    return tokenize_mixed(text)


class OkapiBM25Index:
    """Uses `rank_bm25.BM25Okapi` when installed, with an exact pure-Python Okapi BM25 fallback."""

    def __init__(self, documents: list[str], metadata: list[dict[str, Any]] | None = None, k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = list(documents)
        self.metadata = list(metadata) if metadata is not None else [{} for _ in documents]
        self.k1 = k1
        self.b = b
        self._tokenized = [tokenize_bm25(doc) for doc in self.documents]
        self._ext_bm25: Any = None

        # Precompute strictly-positive Lucene-BM25 IDF & document lengths so frequent personal habits
        # (`df >= N / 2`, e.g. dominant app used in >50% of a user's logs) NEVER get zero/negative RSJ IDF!
        self._doc_lens = [len(toks) for toks in self._tokenized]
        self._avgdl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0
        df: dict[str, int] = {}
        for toks in self._tokenized:
            for term in set(toks):
                df[term] = df.get(term, 0) + 1
        n_docs = len(self._tokenized)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

        if self._tokenized:
            try:
                from rank_bm25 import BM25Okapi  # type: ignore

                self._ext_bm25 = BM25Okapi(self._tokenized, k1=k1, b=b)
                # Override Robertson-Sparck Jones negative/zero IDF with strictly positive Lucene IDF!
                self._ext_bm25.idf = dict(self._idf)
            except ImportError:
                pass

    def score_all(self, query: str) -> list[float]:
        if not self.documents:
            return []
        q_toks = tokenize_bm25(query)
        if not q_toks:
            return [0.0] * len(self.documents)
        if self._ext_bm25 is not None:
            raw_scores = self._ext_bm25.get_scores(q_toks)
            return [float(x) for x in raw_scores]

        scores: list[float] = []
        for toks, doc_len in zip(self._tokenized, self._doc_lens):
            tf_map: dict[str, int] = {}
            for t in toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            sc = 0.0
            norm_denom = self.k1 * (1.0 - self.b + self.b * (doc_len / max(1e-6, self._avgdl)))
            for qt in q_toks:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(qt, 0.0)
                sc += idf * (tf * (self.k1 + 1.0)) / (tf + norm_denom)
            scores.append(sc)
        return scores

    def search(self, query: str, top_k: int = 5) -> list[tuple[float, str, dict[str, Any]]]:
        if not self.documents or top_k <= 0:
            return []
        scores = self.score_all(query)
        ranked = sorted(
            zip(scores, self.documents, self.metadata),
            key=lambda item: item[0],
            reverse=True,
        )
        return ranked[:top_k]


class AsymmetricRouterLoss:
    """Asymmetric cross-entropy loss for 3-class (`infer`=0, `slot`=1, `ask`=2) Ask Router.

    Loss definition:
        L(z, y) = class_weight[y] * CE(z, y)
                  + over_ask_penalty * (-log(1 - P(ask | z))) * I[y != ask]
                  + under_ask_penalty * (-log(P(ask | z))) * I[y == ask]

    Supports both `torch.Tensor` logits (differentiable autograd for GPU router training)
    and pure-Python `list[list[float]]` logits (deterministic unit tests & CPU calibration).
    """

    ASK_INDEX: int = 2

    def __init__(
        self,
        over_ask_penalty: float = 2.0,
        under_ask_penalty: float = 0.5,
        class_weights: tuple[float, float, float] = (1.0, 1.1, 1.0),
    ) -> None:
        if over_ask_penalty < 0.0 or under_ask_penalty < 0.0:
            raise ValueError("Asymmetric penalties must be non-negative")
        self.over_ask_penalty = over_ask_penalty
        self.under_ask_penalty = under_ask_penalty
        self.class_weights = class_weights

    def __call__(self, logits: Any, targets: Any) -> Any:
        try:
            import torch  # type: ignore

            if isinstance(logits, torch.Tensor):
                return self._forward_torch(logits, targets)
        except ImportError:
            pass
        return self._forward_python(logits, targets)

    def _forward_torch(self, logits: Any, targets: Any) -> Any:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets, dtype=torch.long, device=logits.device)
        weights = torch.tensor(self.class_weights, dtype=logits.dtype, device=logits.device)
        base_ce = F.cross_entropy(logits, targets, weight=weights, reduction="none")

        probs = F.softmax(logits, dim=-1)
        p_ask = probs[:, self.ASK_INDEX].clamp(min=1e-6, max=1.0 - 1e-6)

        not_ask_mask = (targets != self.ASK_INDEX).to(logits.dtype)
        is_ask_mask = (targets == self.ASK_INDEX).to(logits.dtype)

        over_ask_term = -torch.log(1.0 - p_ask) * not_ask_mask * self.over_ask_penalty
        under_ask_term = -torch.log(p_ask) * is_ask_mask * self.under_ask_penalty
        return (base_ce + over_ask_term + under_ask_term).mean()

    def _forward_python(self, logits: list[list[float]], targets: list[int]) -> float:
        if len(logits) != len(targets) or not logits:
            raise ValueError("Non-empty matching `logits` and `targets` required")
        total = 0.0
        for row, y in zip(logits, targets):
            if len(row) != 3 or y not in (0, 1, 2):
                raise ValueError(f"Expected 3-class logits and label in {{0,1,2}}, got row={row}, y={y}")
            m = max(row)
            exps = [math.exp(v - m) for v in row]
            denom = sum(exps)
            probs = [e / denom for e in exps]

            ce = -math.log(max(1e-12, probs[y])) * self.class_weights[y]
            p_ask = min(1.0 - 1e-6, max(1e-6, probs[self.ASK_INDEX]))
            over_term = (-math.log(1.0 - p_ask) * self.over_ask_penalty) if y != self.ASK_INDEX else 0.0
            under_term = (-math.log(p_ask) * self.under_ask_penalty) if y == self.ASK_INDEX else 0.0
            total += ce + over_term + under_term
        return total / len(logits)


@dataclass
class RouterPrediction:
    """Output of C5 `AskEvidenceRouter.predict`."""

    decision: RouterDecision
    probs: dict[str, float]
    clarification_question: str = ""
    evidence_snippets: list[str] = field(default_factory=list)
    router_input_tokens: int = 0


def compute_ask_calibration_metrics(
    pred_ask_probs: list[float],
    gold_is_ask: list[bool],
    threshold: float = 0.5,
    num_bins: int = 10,
) -> dict[str, float]:
    """Compute Ask Precision, Recall, F1, Accuracy, and Expected Calibration Error (ECE) for Table 3."""
    if len(pred_ask_probs) != len(gold_is_ask) or not pred_ask_probs:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0, "ece": 0.0}

    n = len(pred_ask_probs)
    tp = fp = fn = tn = 0
    for p, gold in zip(pred_ask_probs, gold_is_ask):
        pred = p >= threshold
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
        elif not pred and gold:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / n

    # Expected Calibration Error (ECE) over binary confidence on predicted class
    ece = 0.0
    for b_idx in range(num_bins):
        lo = b_idx / num_bins
        hi = (b_idx + 1) / num_bins
        bin_items = [
            (p if p >= 0.5 else 1.0 - p, (p >= 0.5) == gold)
            for p, gold in zip(pred_ask_probs, gold_is_ask)
            if (lo <= (p if p >= 0.5 else 1.0 - p) < hi)
            or (b_idx == num_bins - 1 and (p if p >= 0.5 else 1.0 - p) == 1.0)
        ]
        if not bin_items:
            continue
        avg_conf = sum(c for c, _ in bin_items) / len(bin_items)
        avg_acc = sum(1.0 if ok else 0.0 for _, ok in bin_items) / len(bin_items)
        ece += (len(bin_items) / n) * abs(avg_acc - avg_conf)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "ece": round(ece, 4),
    }


class AskEvidenceRouter:
    """C5 Evidence Router combining per-user BM25 log index, C4 slot match, and asymmetric MLP/encoder head."""

    _STOPWORDS: frozenset[str] = frozenset(
        {
            "the",
            "a",
            "an",
            "to",
            "in",
            "on",
            "for",
            "my",
            "me",
            "please",
            "help",
            "of",
            "and",
            "with",
            "from",
            "at",
            "by",
            "as",
            "into",
            "through",
            "app",
            "open",
            "using",
            "use",
            "is",
            "it",
            "that",
            "this",
            "or",
            "be",
            "up",
            "out",
            "your",
            "user",
            "default",
            "帮我",
            "打开",
            "一下",
            "查看",
            "使用",
        }
    )

    def __init__(
        self,
        encoder_model_name_or_path: str | None = None,
        top_k_evidence: int = 3,
        ask_prob_threshold: float = 0.55,
        bm25_min_evidence_score: float = 1.2,
        slot_min_match_score: float = 1.0,
    ) -> None:
        self.encoder_model_name_or_path = encoder_model_name_or_path
        self.top_k_evidence = top_k_evidence
        self.ask_prob_threshold = ask_prob_threshold
        self.bm25_min_evidence_score = bm25_min_evidence_score
        self.slot_min_match_score = slot_min_match_score
        self._user_indices: dict[str, OkapiBM25Index] = {}
        self._hf_classifier: Any = None
        self._hf_tokenizer: Any = None
        self._trained_mlp: dict[str, Any] | None = None

    def index_user_history(
        self,
        user_id: str,
        episode_texts: list[str],
        metadata: list[dict[str, Any]] | None = None,
    ) -> None:
        """Build or refresh per-user BM25 log index (used solely for C5 routing)."""
        self._user_indices[user_id] = OkapiBM25Index(documents=episode_texts, metadata=metadata)

    def load_hf_encoder_checkpoint(self, checkpoint_path: str) -> None:
        """Load trained ~100M sequence classification router (e.g. fine-tuned BGE-base / DeBERTa)."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

        self._hf_tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        self._hf_classifier = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
        self._hf_classifier.eval()

    @classmethod
    def extract_router_features(
        cls,
        instruction: str,
        evidence_snippets: Sequence[str],
        matched_slots: Sequence[str],
        step_idx: int = 0,
    ) -> list[float]:
        """Extract 8 bounded, scale-invariant lexical + BM25 + slot alignment features."""
        q_toks = [t for t in tokenize_bm25(instruction) if t not in cls._STOPWORDS and len(t) >= 2]
        q_set = set(q_toks)
        ev_list = [str(s) for s in evidence_snippets if str(s).strip()]
        slot_list = [str(s) for s in matched_slots if str(s).strip()]

        ev_best_cov = 0.0
        ev_mean_cov = 0.0
        ev_bm25_top = 0.0
        if ev_list:
            # Pad with 4 empty virtual background docs so a preference term shared across all 3
            # retrieved supporting episodes (`df = 3`) does not suffer `df == n_docs` IDF collapse.
            mini_bm25 = OkapiBM25Index(ev_list + ["", "", "", ""])
            content_query = " ".join(q_toks) if q_toks else instruction
            sc_list = mini_bm25.score_all(content_query)[: len(ev_list)]
            ev_bm25_top = min(1.0, max(0.0, (max(sc_list) if sc_list else 0.0) / 4.0))
            if q_set:
                covs: list[float] = []
                for doc in ev_list:
                    dtoks = {t for t in tokenize_bm25(doc) if t not in cls._STOPWORDS and len(t) >= 2}
                    covs.append(len(q_set & dtoks) / float(len(q_set)))
                ev_best_cov = max(covs)
                ev_mean_cov = sum(covs) / float(len(covs))

        slot_best_cov = 0.0
        if slot_list:
            slot_best_cov = 0.35
            if q_set:
                for sl in slot_list:
                    stoks = {
                        t
                        for t in tokenize_bm25(sl.replace("_", " "))
                        if t not in cls._STOPWORDS and len(t) >= 2
                    }
                    slot_best_cov = max(
                        slot_best_cov, min(1.0, 0.35 + (len(q_set & stoks) / float(len(q_set))))
                    )

        ev_cnt_norm = min(1.0, len(ev_list) / 3.0)
        slot_cnt_norm = min(1.0, len(slot_list) / 3.0)
        has_no_support = 1.0 if (ev_best_cov < 0.22 and ev_bm25_top < 0.20 and not slot_list) else 0.0
        after_step0 = 1.0 if step_idx > 0 else 0.0
        return [
            ev_cnt_norm,
            ev_best_cov,
            ev_bm25_top,
            slot_cnt_norm,
            slot_best_cov,
            ev_mean_cov,
            has_no_support,
            after_step0,
        ]

    @staticmethod
    def _mlp_forward_logits_and_hidden(
        x: list[float],
        w1: list[list[float]],
        b1: list[float],
        w2: list[list[float]],
        b2: list[float],
    ) -> tuple[list[float], list[float]]:
        h_dim = len(b1)
        h: list[float] = []
        for j in range(h_dim):
            s = b1[j]
            for i, xv in enumerate(x):
                s += xv * w1[i][j]
            h.append(math.tanh(s))
        logits: list[float] = []
        for c in range(3):
            s2 = b2[c]
            for j in range(h_dim):
                s2 += h[j] * w2[j][c]
            logits.append(s2)
        return logits, h

    def _predict_mlp_probs(self, feats: list[float]) -> dict[str, float]:
        assert self._trained_mlp is not None
        logits, _ = self._mlp_forward_logits_and_hidden(
            feats,
            self._trained_mlp["W1"],
            self._trained_mlp["b1"],
            self._trained_mlp["W2"],
            self._trained_mlp["b2"],
        )
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        denom = sum(exps)
        return {
            "infer": round(exps[0] / denom, 4),
            "slot": round(exps[1] / denom, 4),
            "ask": round(exps[2] / denom, 4),
        }

    def fit_on_router_samples(
        self,
        train_samples: Sequence[RouterSample],
        val_samples: Sequence[RouterSample] | None = None,
        hidden_dim: int = 16,
        epochs: int = 180,
        learning_rate: float = 0.05,
        batch_size: int = 32,
        momentum: float = 0.9,
        weight_decay: float = 1e-3,
        over_ask_penalty: float = 2.0,
        under_ask_penalty: float = 0.5,
        class_weights: tuple[float, float, float] = (1.0, 1.1, 1.0),
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train a fold-specific 2-layer C5 router head under `AsymmetricRouterLoss` (`S3.4`).

        Uses mini-batch SGD with momentum (`batch_size=32, momentum=0.9, weight_decay=1e-3`)
        and calibrates `ask_prob_threshold` over `[0.05, 0.80]` (`step=0.01`) strictly on
        in-fold `val_samples` (`c1_train_users[fold]` only), accounting for the compressed
        Bayes probability scale `p_ask* = q / (2 - q)` induced by `over_ask_penalty=2.0`.
        """
        if not train_samples:
            raise ValueError("train_samples must be non-empty for C5 router training")

        rng = random.Random(seed)
        in_dim = 8
        scale1 = 1.0 / math.sqrt(in_dim)
        scale2 = 1.0 / math.sqrt(hidden_dim)
        w1 = [[rng.uniform(-scale1, scale1) for _ in range(hidden_dim)] for _ in range(in_dim)]
        b1 = [0.0 for _ in range(hidden_dim)]
        w2 = [[rng.uniform(-scale2, scale2) for _ in range(3)] for _ in range(hidden_dim)]
        b2 = [0.0, 0.0, 0.0]

        vw1 = [[0.0] * hidden_dim for _ in range(in_dim)]
        vb1 = [0.0] * hidden_dim
        vw2 = [[0.0] * 3 for _ in range(hidden_dim)]
        vb2 = [0.0, 0.0, 0.0]

        loss_fn = AsymmetricRouterLoss(
            over_ask_penalty=over_ask_penalty,
            under_ask_penalty=under_ask_penalty,
            class_weights=class_weights,
        )
        train_xy = [
            (
                self.extract_router_features(
                    s.instruction, s.retrieved_evidence, s.matched_slots, step_idx=0
                ),
                int(s.label_id),
            )
            for s in train_samples
        ]
        calib_pool = list(val_samples) if val_samples else list(train_samples)
        val_xy = [
            (
                self.extract_router_features(
                    s.instruction, s.retrieved_evidence, s.matched_slots, step_idx=0
                ),
                int(s.label_id),
            )
            for s in calib_pool
        ]

        def _eval_loss(
            xy_pairs: list[tuple[list[float], int]],
            cur_w1: list[list[float]],
            cur_b1: list[float],
            cur_w2: list[list[float]],
            cur_b2: list[float],
        ) -> float:
            lgs = [
                self._mlp_forward_logits_and_hidden(xv, cur_w1, cur_b1, cur_w2, cur_b2)[0]
                for xv, _ in xy_pairs
            ]
            ys = [yv for _, yv in xy_pairs]
            return float(loss_fn(lgs, ys))

        initial_loss = round(_eval_loss(train_xy, w1, b1, w2, b2), 5)
        loss_history: list[float] = [initial_loss]
        eff_bs = max(1, min(batch_size, max(8, len(train_xy) // 4)))
        total_epochs = max(1, epochs)

        best_val_loss = float("inf")
        best_state = ([r[:] for r in w1], b1[:], [r[:] for r in w2], b2[:])

        for ep_idx in range(total_epochs):
            rng.shuffle(train_xy)
            lr_t = learning_rate * (
                0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * ep_idx / total_epochs))
            )
            for start in range(0, len(train_xy), eff_bs):
                batch = train_xy[start : start + eff_bs]
                bs_f = float(len(batch))
                dw1 = [[0.0] * hidden_dim for _ in range(in_dim)]
                db1 = [0.0] * hidden_dim
                dw2 = [[0.0] * 3 for _ in range(hidden_dim)]
                db2 = [0.0, 0.0, 0.0]

                for x, y in batch:
                    logits, h = self._mlp_forward_logits_and_hidden(x, w1, b1, w2, b2)
                    m = max(logits)
                    exps = [math.exp(v - m) for v in logits]
                    denom = sum(exps)
                    probs = [e / denom for e in exps]
                    p_ask = min(1.0 - 1e-6, max(1e-6, probs[2]))

                    dz = [0.0, 0.0, 0.0]
                    wy = class_weights[y]
                    for c in range(3):
                        ind_y = 1.0 if c == y else 0.0
                        ind_ask = 1.0 if c == 2 else 0.0
                        grad_ce = wy * (probs[c] - ind_y)
                        grad_over = (
                            (over_ask_penalty / (1.0 - p_ask)) * p_ask * (ind_ask - probs[c])
                            if y != 2
                            else 0.0
                        )
                        grad_under = under_ask_penalty * (probs[c] - ind_ask) if y == 2 else 0.0
                        dz[c] = (grad_ce + grad_over + grad_under) / bs_f

                    for c in range(3):
                        db2[c] += dz[c]
                        for j in range(hidden_dim):
                            dw2[j][c] += h[j] * dz[c]

                    for j in range(hidden_dim):
                        dh = (w2[j][0] * dz[0]) + (w2[j][1] * dz[1]) + (w2[j][2] * dz[2])
                        da = dh * (1.0 - h[j] * h[j])
                        db1[j] += da
                        for i in range(in_dim):
                            dw1[i][j] += x[i] * da

                gnorm_sq = sum(db2[c] * db2[c] for c in range(3)) + sum(
                    db1[j] * db1[j] for j in range(hidden_dim)
                )
                for i in range(in_dim):
                    for j in range(hidden_dim):
                        dw1[i][j] += weight_decay * w1[i][j]
                        gnorm_sq += dw1[i][j] * dw1[i][j]
                for j in range(hidden_dim):
                    for c in range(3):
                        dw2[j][c] += weight_decay * w2[j][c]
                        gnorm_sq += dw2[j][c] * dw2[j][c]
                clip_scale = min(1.0, 5.0 / max(1e-9, math.sqrt(gnorm_sq)))

                for i in range(in_dim):
                    for j in range(hidden_dim):
                        vw1[i][j] = momentum * vw1[i][j] + dw1[i][j] * clip_scale
                        w1[i][j] -= lr_t * vw1[i][j]
                for j in range(hidden_dim):
                    vb1[j] = momentum * vb1[j] + db1[j] * clip_scale
                    b1[j] -= lr_t * vb1[j]
                    for c in range(3):
                        vw2[j][c] = momentum * vw2[j][c] + dw2[j][c] * clip_scale
                        w2[j][c] -= lr_t * vw2[j][c]
                for c in range(3):
                    vb2[c] = momentum * vb2[c] + db2[c] * clip_scale
                    b2[c] -= lr_t * vb2[c]

            cur_val_loss = _eval_loss(val_xy, w1, b1, w2, b2)
            if cur_val_loss < best_val_loss:
                best_val_loss = cur_val_loss
                best_state = ([r[:] for r in w1], b1[:], [r[:] for r in w2], b2[:])

            if (ep_idx + 1) % 30 == 0 or (ep_idx + 1) == total_epochs:
                loss_history.append(round(_eval_loss(train_xy, w1, b1, w2, b2), 5))

        w1, b1, w2, b2 = best_state
        final_train_loss = round(_eval_loss(train_xy, w1, b1, w2, b2), 5)
        loss_history[-1] = final_train_loss

        self._trained_mlp = {
            "W1": w1,
            "b1": b1,
            "W2": w2,
            "b2": b2,
            "over_ask_penalty": over_ask_penalty,
            "under_ask_penalty": under_ask_penalty,
            "seed": seed,
        }

        # Calibrate `ask_prob_threshold` over `[0.05, 0.80]` strictly on `val_samples` (or `train_samples`)
        calib_probs = [self._predict_mlp_probs(xv)["ask"] for xv, _ in val_xy]
        calib_gold = [yv == 2 for _, yv in val_xy]
        non_ask_cnt = max(1, sum(1 for g in calib_gold if not g))
        base_ask_rate = sum(1 for g in calib_gold if g) / float(max(1, len(calib_gold)))

        tier1_best = (-1.0, -1.0, -1.0)
        tier1_tied: list[float] = []
        tier2_best = (-1.0, -1.0, -1.0)
        tier2_tied: list[float] = []
        tier3_best = (-1.0, -1.0)
        tier3_tied: list[float] = []

        for cand_i in range(5, 81):
            thr = cand_i / 100.0
            cm = compute_ask_calibration_metrics(calib_probs, calib_gold, threshold=thr)
            fp_cnt = sum(1 for p, g in zip(calib_probs, calib_gold) if (p >= thr) and (not g))
            over_rate = fp_cnt / float(non_ask_cnt)
            key3 = (round(cm["f1"], 4), round(cm["precision"], 4), -round(over_rate, 4))

            if over_rate <= 0.25 and cm["precision"] >= 0.40 and cm["recall"] > 0.0:
                if key3 > tier1_best:
                    tier1_best = key3
                    tier1_tied = [thr]
                elif key3 == tier1_best:
                    tier1_tied.append(thr)

            if over_rate <= 0.40 and cm["precision"] > base_ask_rate + 0.05 and cm["recall"] > 0.0:
                if key3 > tier2_best:
                    tier2_best = key3
                    tier2_tied = [thr]
                elif key3 == tier2_best:
                    tier2_tied.append(thr)

            if thr >= 0.10:
                key2 = (round(cm["f1"], 4), round(cm["precision"], 4))
                if key2 > tier3_best:
                    tier3_best = key2
                    tier3_tied = [thr]
                elif key2 == tier3_best:
                    tier3_tied.append(thr)

        chosen_tied = tier1_tied or tier2_tied or tier3_tied or [0.25]
        best_thr = round(0.5 * (min(chosen_tied) + max(chosen_tied)), 4)
        self.ask_prob_threshold = best_thr
        self._trained_mlp["ask_prob_threshold"] = best_thr

        final_calib = compute_ask_calibration_metrics(
            calib_probs, calib_gold, threshold=self.ask_prob_threshold
        )
        return {
            "num_train_samples": len(train_samples),
            "num_val_samples": len(val_samples) if val_samples else 0,
            "initial_loss": initial_loss,
            "final_loss": final_train_loss,
            "loss_history": loss_history,
            "ask_prob_threshold": self.ask_prob_threshold,
            "val_calibration": final_calib,
        }

    def predict_router_sample(self, sample: RouterSample) -> RouterPrediction:
        """Evaluate router directly on a counterfactual `RouterSample` (`S3.4` / `S5.3` Table 3)."""
        router_text = sample.format_router_input()
        r_tokens = estimate_text_tokens(router_text)
        if self._hf_classifier is not None and self._hf_tokenizer is not None:
            probs = self._predict_hf_probs(router_text)
        elif self._trained_mlp is not None:
            feats = self.extract_router_features(
                sample.instruction, sample.retrieved_evidence, sample.matched_slots, step_idx=0
            )
            probs = self._predict_mlp_probs(feats)
        else:
            feats = self.extract_router_features(
                sample.instruction, sample.retrieved_evidence, sample.matched_slots, step_idx=0
            )
            probs = self._predict_calibrated_evidence_probs(
                top_bm25_score=max(feats[1] * 2.2, feats[2] * 4.0),
                best_slot_score=feats[4] * 2.0 if sample.matched_slots else 0.0,
                step_idx=0,
            )

        if probs["ask"] >= self.ask_prob_threshold:
            decision = RouterDecision.ASK
        elif probs["slot"] >= probs["infer"] and sample.matched_slots:
            decision = RouterDecision.SLOT
        else:
            decision = RouterDecision.INFER

        q = sample.clarification_question or f"Could you clarify your preference for '{sample.instruction}'?"
        return RouterPrediction(
            decision=decision,
            probs=probs,
            clarification_question=q if decision == RouterDecision.ASK else "",
            evidence_snippets=list(sample.retrieved_evidence),
            router_input_tokens=r_tokens,
        )

    def save_checkpoint(self, path_or_dir: str | Path, extra_metadata: dict[str, Any] | None = None) -> Path:
        """Save trained C5 router parameters and threshold to `router_checkpoint.json`."""
        target = Path(path_or_dir)
        out_file = (target / "router_checkpoint.json") if (not target.suffix) else target
        out_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ask_prob_threshold": self.ask_prob_threshold,
            "bm25_min_evidence_score": self.bm25_min_evidence_score,
            "slot_min_match_score": self.slot_min_match_score,
            "top_k_evidence": self.top_k_evidence,
            "trained_mlp": self._trained_mlp,
            "metadata": dict(extra_metadata or {}),
        }
        out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_file

    @classmethod
    def load_checkpoint(cls, path_or_dir: str | Path) -> AskEvidenceRouter:
        """Load a saved C5 `router_checkpoint.json`."""
        p = Path(path_or_dir)
        ckpt_file = (p / "router_checkpoint.json") if p.is_dir() else p
        raw = json.loads(ckpt_file.read_text(encoding="utf-8"))
        router = cls(
            top_k_evidence=int(raw.get("top_k_evidence", 3)),
            ask_prob_threshold=float(raw.get("ask_prob_threshold", 0.55)),
            bm25_min_evidence_score=float(raw.get("bm25_min_evidence_score", 1.2)),
            slot_min_match_score=float(raw.get("slot_min_match_score", 1.0)),
        )
        router._trained_mlp = raw.get("trained_mlp")
        return router

    def predict(
        self,
        user_id: str,
        instruction: str,
        fact_store: FactSlotStore | None = None,
        step_idx: int = 0,
    ) -> RouterPrediction:
        """Route `(user_id, instruction)` to `infer`, `slot`, or `ask` without polluting policy prompt."""
        # After step 0 of an episode, action execution continues without re-asking unless explicitly configured
        bm25 = self._user_indices.get(user_id)
        hits = bm25.search(instruction, top_k=self.top_k_evidence) if bm25 is not None else []
        positive_hits = [doc for sc, doc, _ in hits if sc > 0.0]
        raw_bm25 = hits[0][0] if hits else 0.0

        # Guard against BM25 IDF dampening when a user repeats the same habit across >=80% of episodes:
        # combine raw BM25 with content-token coverage in the top historical episode.
        q_content = {t for t in tokenize_bm25(instruction) if t not in self._STOPWORDS and len(t) >= 2}
        coverage_score = 0.0
        if q_content and positive_hits:
            best_doc_toks = set(tokenize_bm25(positive_hits[0]))
            overlap_cnt = len(q_content & best_doc_toks)
            if overlap_cnt >= 2 or (len(q_content) == 1 and overlap_cnt == 1):
                coverage_score = (overlap_cnt / len(q_content)) * 2.2
        top_bm25_score = max(raw_bm25, coverage_score)

        best_slot_score = 0.0
        matched_slot_lines: list[str] = []
        if fact_store is not None and len(fact_store) > 0:
            for s in fact_store.slots:
                best_slot_score = max(best_slot_score, fact_store.score_slot(instruction, s))
            if best_slot_score >= self.slot_min_match_score:
                chosen = fact_store.retrieve(instruction, top_k=3, max_tokens=256)
                matched_slot_lines = [c.format_line() for c in chosen]

        router_text = (
            f"[Query] {instruction}\n"
            f"[FactSlots] {' | '.join(matched_slot_lines) or '(none)'}\n"
            f"[LogEvidence] {' | '.join(positive_hits) or '(none)'}"
        )
        r_tokens = estimate_text_tokens(router_text)

        if self._hf_classifier is not None and self._hf_tokenizer is not None:
            probs = self._predict_hf_probs(router_text)
        elif self._trained_mlp is not None:
            feats = self.extract_router_features(
                instruction, positive_hits, matched_slot_lines, step_idx=step_idx
            )
            probs = self._predict_mlp_probs(feats)
        else:
            probs = self._predict_calibrated_evidence_probs(
                top_bm25_score=top_bm25_score,
                best_slot_score=best_slot_score,
                step_idx=step_idx,
            )

        if step_idx == 0 and probs["ask"] >= self.ask_prob_threshold:
            decision = RouterDecision.ASK
        elif probs["slot"] >= probs["infer"] and matched_slot_lines:
            decision = RouterDecision.SLOT
        else:
            decision = RouterDecision.INFER

        question = (
            f"Could you clarify your specific preference for: '{instruction}'?"
            if decision == RouterDecision.ASK
            else ""
        )
        return RouterPrediction(
            decision=decision,
            probs=probs,
            clarification_question=question,
            evidence_snippets=positive_hits,
            router_input_tokens=r_tokens,
        )

    def _predict_hf_probs(self, router_text: str) -> dict[str, float]:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        encoded = self._hf_tokenizer(
            router_text, truncation=True, max_length=512, return_tensors="pt"
        )
        device = next(self._hf_classifier.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            logits = self._hf_classifier(**encoded).logits[0]
            p = F.softmax(logits, dim=-1).detach().cpu().tolist()
        return {
            "infer": round(float(p[0]), 4),
            "slot": round(float(p[1]), 4),
            "ask": round(float(p[2]), 4),
        }

    def _predict_calibrated_evidence_probs(
        self,
        top_bm25_score: float,
        best_slot_score: float,
        step_idx: int,
    ) -> dict[str, float]:
        z_infer = (top_bm25_score - self.bm25_min_evidence_score) * 1.5
        z_slot = (best_slot_score - self.slot_min_match_score) * 1.6
        has_any_evidence = (top_bm25_score >= self.bm25_min_evidence_score) or (
            best_slot_score >= self.slot_min_match_score
        )
        z_ask = -1.8 if (has_any_evidence or step_idx > 0) else 1.4
        m = max(z_infer, z_slot, z_ask)
        exps = [math.exp(z_infer - m), math.exp(z_slot - m), math.exp(z_ask - m)]
        s = sum(exps)
        return {
            "infer": round(exps[0] / s, 4),
            "slot": round(exps[1] / s, 4),
            "ask": round(exps[2] / s, 4),
        }
