#!/opt/anaconda3/bin/python3
"""
feedback_dataset_builder.py — Verified Reranker Triplet Builder & Adaptive Flag
===============================================================================
Task 5 — Prepare Adaptive Retrieval:
  1. Analyzes ONLY mentor/admin-VERIFIED feedback + verified corrections to
     identify useful (positive) passages and irrelevant (hard-negative) passages
     for specific queries.
  2. Builds verified `(query, positive_passage, negative_passage)` training
     examples ready for future offline cross-encoder fine-tuning.
     Does NOT retrain the existing `ms-marco-MiniLM-L-6-v2` cross-encoder.
  3. Implements an experimental feedback-based ranking adjustment strictly
     behind a **disabled-by-default** feature flag (`ENABLE_ADAPTIVE_RANKING=False`),
     plus an offline evaluator (`evaluate_adaptive_vs_baseline`) comparing it
     against the frozen Configuration A baseline before enabling.
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_MEM_DIR = os.path.join(_PROJ, "conversation_memory")
for _p in (_HERE, _MEM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from conversation_models import FeedbackRecord, VerifiedCorrection
from database import DatabaseManager

# Strictly disabled by default (Task 5)
DEFAULT_ENABLE_ADAPTIVE_RANKING = False


class FeedbackDatasetBuilder:
    """Builds verified (query, positive_passage, negative_passage) cross-encoder training triplets."""

    def __init__(self, db: DatabaseManager, rag_interface: Any = None):
        self.db = db
        self.rag = rag_interface
        self._chunks_by_id: Dict[str, Dict[str, Any]] = {}
        if rag_interface is not None and hasattr(rag_interface, "retriever"):
            for ch in getattr(rag_interface.retriever, "chunks", []):
                cid = ch.get("chunk_id")
                if cid:
                    self._chunks_by_id[cid] = ch

    def _chunk_text(self, chunk_id: str) -> str:
        ch = self._chunks_by_id.get(chunk_id)
        return (ch.get("text") or "").strip() if ch else ""

    def analyze_passage_utility(self) -> Dict[str, Any]:
        """
        Compute per-chunk verified positive/negative utility signals strictly from
        APPROVED feedback & verified corrections (never from unverified feedback!).
        """
        pos_counts: Dict[str, int] = {}
        neg_counts: Dict[str, int] = {}
        per_query_signals: List[Dict[str, Any]] = []

        with self.db.session_scope() as session:
            approved_fbs = list(
                session.scalars(
                    select(FeedbackRecord).where(FeedbackRecord.verification_status == "approved")
                ).all()
            )
            active_corrs = {
                c.feedback_id: c.to_dict()
                for c in session.scalars(
                    select(VerifiedCorrection).where(
                        VerifiedCorrection.verification_status == "approved",
                        VerifiedCorrection.is_active == True,  # noqa: E712
                    )
                ).all()
                if c.feedback_id
            }

        for fb_row in approved_fbs:
            fb = fb_row.to_dict()
            corr = active_corrs.get(fb["id"])
            pos_ids: List[str] = list(corr["supporting_chunk_ids"]) if corr else []
            orig_ids: List[str] = list(fb.get("retrieved_chunk_ids") or [])

            # Chunks retrieved in a verified retrieval/ranking failure that are NOT supporting positives
            # serve as informative hard negatives
            neg_ids: List[str] = []
            if fb.get("failure_classification") in ("retrieval_failure", "ranking_failure") or fb.get("category") == "irrelevant_retrieved_chunks":
                pos_set = set(pos_ids)
                neg_ids = [cid for cid in orig_ids if cid and cid not in pos_set]
            elif pos_ids:
                # For LLM/citation errors where verified positives exist, lower-ranked non-supporting chunks
                # provide weak negatives for contrastive pairing
                pos_set = set(pos_ids)
                neg_ids = [cid for cid in orig_ids[-3:] if cid and cid not in pos_set]

            for pid in pos_ids:
                pos_counts[pid] = pos_counts.get(pid, 0) + 1
            for nid in neg_ids:
                neg_counts[nid] = neg_counts.get(nid, 0) + 1

            if pos_ids or neg_ids:
                per_query_signals.append({
                    "feedback_id": fb["id"],
                    "query": fb["original_query"],
                    "failure_classification": fb.get("failure_classification"),
                    "positive_chunk_ids": pos_ids,
                    "negative_chunk_ids": neg_ids,
                })

        return {
            "total_verified_feedback_analyzed": len(approved_fbs),
            "positive_chunk_counts": pos_counts,
            "negative_chunk_counts": neg_counts,
            "per_query_signals": per_query_signals,
        }

    def build_reranker_triplets(self, max_negatives_per_positive: int = 3) -> List[Dict[str, Any]]:
        """
        Generate verified `(query, positive_passage, negative_passage)` triplets
        ready for future offline cross-encoder fine-tuning.
        """
        analysis = self.analyze_passage_utility()
        triplets: List[Dict[str, Any]] = []
        seen = set()

        for sig in analysis["per_query_signals"]:
            q = sig["query"]
            pos_ids = sig["positive_chunk_ids"]
            neg_ids = sig["negative_chunk_ids"][:max_negatives_per_positive]
            for pid in pos_ids:
                p_txt = self._chunk_text(pid)
                if not p_txt:
                    continue
                for nid in neg_ids:
                    n_txt = self._chunk_text(nid)
                    if not n_txt or pid == nid:
                        continue
                    key = (q.strip().lower(), pid, nid)
                    if key in seen:
                        continue
                    seen.add(key)
                    triplets.append({
                        "feedback_id": sig["feedback_id"],
                        "query": q,
                        "positive_chunk_id": pid,
                        "positive_passage": p_txt,
                        "negative_chunk_id": nid,
                        "negative_passage": n_txt,
                        "failure_classification": sig["failure_classification"],
                    })
        return triplets

    def export_triplets_jsonl(self, out_path: str) -> Dict[str, Any]:
        triplets = self.build_reranker_triplets()
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for t in triplets:
                f.write(json.dumps(t) + "\n")
        return {"exported_count": len(triplets), "path": out_path}


class AdaptiveRankingAdjuster:
    """
    Experimental feedback-based post-rerank adjustment guarded strictly behind
    `enabled=False` by default. Must pass independent offline evaluation against
    frozen Configuration A before ever being enabled.
    """

    def __init__(
        self,
        dataset_builder: FeedbackDatasetBuilder,
        enabled: bool = DEFAULT_ENABLE_ADAPTIVE_RANKING,
        boost_alpha: float = 0.25,
        penalty_beta: float = 0.25,
        max_abs_delta: float = 0.75,
    ):
        self.builder = dataset_builder
        self.enabled = bool(enabled)
        self.boost_alpha = float(boost_alpha)
        self.penalty_beta = float(penalty_beta)
        self.max_abs_delta = float(max_abs_delta)

    def adjust_candidates(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        force_enable_for_eval: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Apply bounded score adjustments ONLY when `self.enabled` (or `force_enable_for_eval`)
        is True. When disabled (default), returns candidates completely unmodified.
        """
        if not (self.enabled or force_enable_for_eval) or not candidates:
            return list(candidates)

        utility = self.builder.analyze_passage_utility()
        pos_c = utility["positive_chunk_counts"]
        neg_c = utility["negative_chunk_counts"]

        adjusted = []
        for c in candidates:
            cid = c.get("chunk_id")
            base_score = float(
                (c.get("scores") or {}).get("rerank_score")
                if isinstance(c.get("scores"), dict) and (c.get("scores") or {}).get("rerank_score") is not None
                else (c.get("rerank_score") or 0.0)
            )
            delta = self.boost_alpha * pos_c.get(cid, 0) - self.penalty_beta * neg_c.get(cid, 0)
            delta = max(-self.max_abs_delta, min(self.max_abs_delta, delta))
            item = dict(c)
            item["adaptive_delta"] = round(delta, 4)
            item["adaptive_score"] = round(base_score + delta, 4)
            adjusted.append(item)

        adjusted.sort(key=lambda x: x["adaptive_score"], reverse=True)
        return adjusted

    def evaluate_adaptive_vs_baseline(
        self,
        eval_items: List[Dict[str, Any]],
        rag_interface: Any,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """
        Offline A/B comparison of experimental adaptive ranking vs frozen
        Configuration A baseline on labelled `(query, relevant_chunk_ids)` items.
        """
        if not eval_items:
            return {"n_queries": 0, "baseline_hit_rate": 0.0, "adaptive_hit_rate": 0.0, "improved": False}

        base_hits = 0
        adap_hits = 0
        base_mrr = 0.0
        adap_mrr = 0.0

        for item in eval_items:
            q = item["query"]
            rel = set(item["relevant_chunk_ids"])
            ret = rag_interface.retrieve(q, top_k=top_k)
            base_list = [e.to_dict() for e in ret.evidence]
            adap_list = self.adjust_candidates(q, base_list, force_enable_for_eval=True)

            b_ids = [x["chunk_id"] for x in base_list]
            a_ids = [x["chunk_id"] for x in adap_list]

            if any(c in rel for c in b_ids):
                base_hits += 1
                base_mrr += 1.0 / next(i + 1 for i, c in enumerate(b_ids) if c in rel)
            if any(c in rel for c in a_ids):
                adap_hits += 1
                adap_mrr += 1.0 / next(i + 1 for i, c in enumerate(a_ids) if c in rel)

        n = len(eval_items)
        return {
            "n_queries": n,
            "adaptive_flag_currently_enabled": self.enabled,
            "baseline_hit_at_k": round(base_hits / n, 4),
            "adaptive_hit_at_k": round(adap_hits / n, 4),
            "baseline_mrr": round(base_mrr / n, 4),
            "adaptive_mrr": round(adap_mrr / n, 4),
            "delta_mrr": round((adap_mrr - base_mrr) / n, 4),
            "improved": (adap_mrr > base_mrr) and (adap_hits >= base_hits),
        }
