#!/opt/anaconda3/bin/python3
"""
engine_reasoning_tests.py — Verification Suite for Tasks 1–8
=============================================================
Tests:
  1. Context-aware single-query rewriting (typos, contextual "rules"->"RUL",
     negative controls for literal FAA/prognostic rules, genuine ambiguity
     clarification, sensor aliases, physical life vs. TCN model accuracy,
     unsupported exact post-maintenance RUL intent, verbatim user preservation).
  2. Maintenance retrieval alignment on the real unmodified 1,932-chunk KB
     (Engine #16 "improve the rules" retrieves degradation/condition monitoring/
     inspection/PdM and does NOT retrieve `faa_01147` fuel-control adjustment).
  3. Explainable AI (XAI) module on real `fd001_ensemble_v2` checkpoints
     (IG completeness axiom, Coupled Sensor Ablation pipeline fidelity, Temporal
     Occlusion recency sensitivity, stability, and Drift != XAI verification).
  4. Citation merging & ID-vs-claim validation (`Saved Engine Contextpdm_...`,
     `[Saved Engine Context, E2]`, `[Saved Engine Context][E1]`, `(E1)`, zero
     unresolved temp IDs, explicit `claim_level_verified=False` separation).
  5. Centralized Gemini retry & mid-stream 503 recovery (preserves exact prompt,
     emits `stream_reset`, persists zero duplicate or partial assistant rows).
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
torch.set_num_threads(1)

import re
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (
    _HERE,
    os.path.join(_PROJ, "rag_improved"),
    os.path.join(_PROJ, "tcn_rag_integration"),
    os.path.join(_PROJ, "tcn_optimized"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from attachment_manager import AttachmentManager
from citation_validator import build_evidence_map, validate_and_resolve_citations
from contextual_query_rewriter import rewrite_query_with_context
from conversation_manager import ConversationManager
from custom_engine_inference import CustomEngineInferencePipeline
from database import DatabaseManager
from gemini_client import (
    generate_content_with_retry,
    is_transient_gemini_error,
    stream_content_with_retry,
)
from memory_manager import ConversationMemoryManager
from sensor_mapping import TEMPLATE_ORDERED_COLS
from tcn_core import DATA_DIR, RAW_COLUMNS, SUBSET
from tcn_xai import TCNEnsembleExplainer


@pytest.fixture(scope="module")
def shared_rag():
    from retriever_interface import AeroEngineRAGInterface
    return AeroEngineRAGInterface(verbose=False)


@pytest.fixture(scope="module")
def shared_tcn():
    pipe = CustomEngineInferencePipeline()
    explainer = TCNEnsembleExplainer(inference_pipeline=pipe)
    df_test = pd.read_csv(
        os.path.join(DATA_DIR, f"test_{SUBSET}.txt"),
        sep=r"\s+", header=None, names=RAW_COLUMNS, usecols=range(26),
    )
    return pipe, explainer, df_test


class TestContextualQueryRewriterAndRetrieval:
    def test_01_rules_typo_disambiguation_and_negative_controls(self):
        eng16_ctx = {
            "engine_id": 16,
            "selected_cycle": 113,
            "sensor_trends": [
                {"sensor": "sensor_20", "symbol": "W31", "description": "HPT coolant bleed", "subsystem": "High-Pressure Turbine (HPT) Cooling"},
                {"sensor": "sensor_11", "symbol": "Ps30", "description": "Static pressure at HPC outlet", "subsystem": "High-Pressure Compressor (HPC)"},
            ],
        }
        eng16_pred = {"success": True, "pred_rul_cycles": 93.84}

        # Observed user failure: "rules" in active engine context -> RUL + physical engine life intent
        r_bug = rewrite_query_with_context(
            "how can we improve the rules of this aero engine",
            active_engine_ctx=eng16_ctx,
            active_prediction=eng16_pred,
        )
        assert r_bug.original_query == "how can we improve the rules of this aero engine"
        assert r_bug.intent == "improve_physical_engine_life"
        assert r_bug.needs_clarification is False
        assert any(t["from"].lower() == "rules" and "RUL" in t["to"] for t in r_bug.typo_resolutions)
        assert isinstance(r_bug.rewritten_query, str) and len(r_bug.rewritten_query) > 20

        # Negative controls: NEVER blindly rewrite literal rules to RUL!
        for literal_q in [
            "What are the FAA rules for turbine blade inspection?",
            "Explain rule-based prognostic rules versus deep learning",
            "What are the safety rules when inspecting an oil chip detector?",
            "What are the rules of thumb for compressor stall troubleshooting?",
        ]:
            r_lit = rewrite_query_with_context(literal_q, active_engine_ctx=eng16_ctx, active_prediction=eng16_pred)
            assert not any(t["from"].lower() in ("rule", "rules") for t in r_lit.typo_resolutions), f"False rewrite on: {literal_q}"

        # Ambiguous queries with NO engine/chat context -> ask for clarification
        r_amb1 = rewrite_query_with_context("How can we improve the rules?", None, None, [])
        assert r_amb1.needs_clarification is True and r_amb1.clarification_question

        r_amb2 = rewrite_query_with_context("Why did it drop?", None, None, [])
        assert r_amb2.needs_clarification is True and r_amb2.clarification_question

        # Physical engine life vs TCN model accuracy vs unsupported exact post-maintenance RUL
        r_acc = rewrite_query_with_context(
            "How can we improve the TCN prediction accuracy for this engine?", eng16_ctx, eng16_pred
        )
        assert r_acc.intent == "improve_tcn_model_accuracy"

        r_abs = rewrite_query_with_context(
            "If we wash the compressor now, how many cycles will its RUL increase?", eng16_ctx, eng16_pred
        )
        assert r_abs.intent == "unsupported_post_maintenance_rul"

        # Sensor shorthand & technical spelling fixes
        r_s11 = rewrite_query_with_context(
            "Why is s11 compresor pressre drifting on this engin?", eng16_ctx, eng16_pred
        )
        assert r_s11.intent == "sensor_specific"
        assert "Ps30" in r_s11.rewritten_query and "compressor" in r_s11.normalized_query

    def test_02_maintenance_retrieval_avoids_fuel_control_trim_leakage(self, shared_rag):
        eng16_ctx = {"engine_id": 16, "selected_cycle": 113, "sensor_trends": []}
        eng16_pred = {"success": True, "pred_rul_cycles": 93.84}

        rw = rewrite_query_with_context(
            "how can we improve the rules of this aero engine",
            active_engine_ctx=eng16_ctx,
            active_prediction=eng16_pred,
        )
        ret = shared_rag.retrieve(rw.rewritten_query, top_k=8)
        cids = [e.chunk_id for e in ret.evidence]
        sections = " | ".join((e.section or "") for e in ret.evidence).lower()

        assert len(cids) == 8
        assert "faa_01147" not in cids, "Unrelated fuel-control trim adjustment chunk leaked!"
        assert "adjusting the fuel control" not in sections
        # Must retrieve real monitoring / checks / maintenance / degradation passages
        assert any(cid.startswith("faa_") for cid in cids)
        assert any(cid.startswith("pdm_") for cid in cids)
        assert any(kw in sections for kw in ("condition monitoring", "engine checks", "analyzer", "maintenance", "prognostics"))


class TestCitationMergingAndValidation:
    def test_03_splits_merged_citations_and_separates_id_vs_claim_support(self):
        ev_map = build_evidence_map([
            {
                "chunk_id": "pdm_00262",
                "source": "Remadna (2022-2023) - Deep Learning for Predictive Maintenance",
                "section": "V.3 Discussion",
                "page_citation": "PDF 98 (Thesis 82)",
                "text": "Predictive maintenance combines continuous condition monitoring with remaining useful life estimation.",
            },
            {
                "chunk_id": "faa_01097",
                "source": "FAA-H-8083-32B (2023)",
                "section": "Turbine Engine Condition Monitoring Programs",
                "page_citation": "PDF 329 (Handbook 8-2)",
                "text": "Turbine engine condition monitoring programs track gas path parameters and trend data.",
            },
        ])

        messy_llm_output = (
            "Engine #16 has predicted RUL of 93.84 cycles [Saved Engine Context][E1]. "
            "Condition monitoring tracks gas path trends [Saved Engine Context, E2]. "
            "Legacy glued artifact Saved Engine Contextpdm_00262 and parenthesized (E2) also resolve cleanly."
        )
        res = validate_and_resolve_citations(messy_llm_output, ev_map, flag_invalid=True)

        assert res.valid is True
        assert res.citation_id_valid is True
        assert res.unresolved_temp_ids == []
        assert res.merged_citation_artifacts == []
        assert "Saved Engine Contextpdm_00262" not in res.resolved_text
        assert "][" not in res.resolved_text
        assert "[E1]" not in res.resolved_text and "[E2]" not in res.resolved_text and "(E2)" not in res.resolved_text
        assert "[Saved Engine Context] [pdm_00262" in res.resolved_text
        assert "[Saved Engine Context] [faa_01097" in res.resolved_text

        # Explicit claim-level evidence verifier & FAA Source-Type Guard
        csa = res.claim_support_assessment
        assert csa["citation_id_valid"] is True
        assert csa["verification_scope"] == "citation_id_and_claim_lexical_source_verifier"
        assert csa["sentences_with_kb_citations_checked"] >= 1
        assert csa["has_faa_misattribution"] is False

        # Compact numbered citation style (`[1]`, `[2]`) + distinct `[Saved Engine Context]`
        res_num = validate_and_resolve_citations(
            "Engine #16 RUL is 93.84 [Saved Engine Context] [E2]. Predictive maintenance tracks RUL [E1].",
            ev_map,
            flag_invalid=True,
            citation_style="numbered",
        )
        assert res_num.valid is True
        assert "[Saved Engine Context] [1]" in res_num.resolved_text
        assert "[2]" in res_num.resolved_text
        assert "faa_01097" not in res_num.resolved_text and "pdm_00262" not in res_num.resolved_text
        assert res_num.citation_number_map == {"E2": 1, "E1": 2}
        assert res_num.resolved_citations[0]["citation_number"] == 1
        assert res_num.resolved_citations[0]["chunk_id"] == "faa_01097"

        # FAA Source-Type Misattribution Guard: labeling PDM-only passage as FAA guidance MUST be flagged!
        misattrib = validate_and_resolve_citations(
            "Per FAA guidance, predictive maintenance combines condition monitoring with RUL estimation [E1].",
            ev_map,
            flag_invalid=True,
            citation_style="numbered",
        )
        assert misattrib.claim_support_assessment["has_faa_misattribution"] is True
        assert len(misattrib.claim_support_assessment["faa_misattribution_flags"]) == 1

        # Labeling an actual FAA chunk as FAA guidance MUST pass cleanly!
        proper_faa = validate_and_resolve_citations(
            "Per FAA guidance, turbine engine condition monitoring programs track gas path parameters [E2].",
            ev_map,
            flag_invalid=True,
            citation_style="numbered",
        )
        assert proper_faa.claim_support_assessment["has_faa_misattribution"] is False

        # Bare numeric citations emitted directly by LLM (e.g., copying `[1]` from prior turn) MUST be flagged
        bare_num = validate_and_resolve_citations(
            "Early cycles are excluded [1] and calibrated on >= 31 [8].",
            ev_map,
            flag_invalid=True,
            citation_style="numbered",
        )
        assert bare_num.valid is False
        assert "[1]" in bare_num.invalid_citations and "[8]" in bare_num.invalid_citations

        # Invalid citations MUST still be flagged (never silently stripped)
        bad = validate_and_resolve_citations("Unsupported claim [E9] and [faa_99999].", ev_map, flag_invalid=True)
        assert bad.valid is False
        assert bad.citation_id_valid is False
        assert "E9" in bad.invalid_citations and "faa_99999" in bad.invalid_citations


class TestExplainableAIOnOptimizedTCN:
    def test_04_xai_completeness_stability_and_drift_vs_attribution(self, shared_tcn):
        pipe, explainer, df_test = shared_tcn
        df16 = df_test[df_test["engine_id"] == 16][TEMPLATE_ORDERED_COLS].sort_values("cycle").reset_index(drop=True)
        df20 = df_test[df_test["engine_id"] == 20][TEMPLATE_ORDERED_COLS].sort_values("cycle").reset_index(drop=True)

        # Engine #16 exact observed prediction + real XAI
        res16 = pipe.predict(df_raw=df16, checkpoint_id="fd001_ensemble_v2", selected_engine_id=16, include_xai=True)
        assert res16.success and abs(res16.prediction["pred_rul_cycles"] - 93.84) < 0.05
        assert res16.model_attribution is not None
        assert res16.model_attribution["ig_completeness_abs_error"] < 0.25
        assert res16.model_attribution["ablation_vs_ig_spearman_rho"] > 0.85

        # Temporal occlusion confirms recent cycles dominate early cycles on Engine #16
        ts = res16.model_attribution["temporal_sensitivity"]
        assert ts["recent_window_third"] > ts["early_window_third"]

        # Engine #20 proves highest statistical drift sensor != top TCN XAI sensor!
        res20 = pipe.predict(df_raw=df20, checkpoint_id="fd001_ensemble_v2", selected_engine_id=20, include_xai=True)
        assert res20.model_attribution["top_drift_sensor"] == "sensor_7"
        assert res20.model_attribution["top_xai_sensor"] == "sensor_2"
        assert res20.model_attribution["top_drift_matches_top_xai"] is False

        # Validate IG step convergence & noise stability on Engine #16
        stab = explainer.validate_stability(df16, checkpoint_id="fd001_ensemble_v2", noise_trials=3, noise_scale=0.02)
        assert stab["ig_step_convergence"]["rho_50_vs_100"] > 0.98
        assert stab["noise_perturbation_stability"]["ig_mean_spearman_rho"] > 0.95
        assert stab["noise_perturbation_stability"]["ablation_mean_spearman_rho"] > 0.95

    def test_04b_early_cycle_hiding_engine51_ensemble_math_and_xai_percentages(self, shared_tcn):
        pipe, explainer, df_test = shared_tcn
        for eid in (3, 16, 51, 58):
            df_e = df_test[df_test["engine_id"] == eid][TEMPLATE_ORDERED_COLS].sort_values("cycle").reset_index(drop=True)
            res = pipe.predict(df_raw=df_e, checkpoint_id="fd001_ensemble_v2", selected_engine_id=eid, include_xai=True)
            assert res.success and res.prediction is not None
            # Early cycles (<30) MUST be excluded from reported trajectory (no cycle 1!)
            assert min(pt["cycle"] for pt in res.rul_trajectory) >= 30
            assert all(pt["supported"] is True for pt in res.rul_trajectory)
            assert res.prediction["early_cycle_policy"]["cycles_below_min_status"] == "hidden_insufficient_history"
            # Verify exact ensemble arithmetic
            mp = res.prediction["member_predictions"]
            calc = round(0.3458 * mp["TCN_40"] + 0.6542 * mp["TCN_60"], 2)
            assert abs(calc - res.prediction["pred_rul_cycles"]) <= 0.02

        # Verify Engine #51 exact values & baseline sensitivity + 100% percentage sum check
        df51 = df_test[df_test["engine_id"] == 51][TEMPLATE_ORDERED_COLS].sort_values("cycle").reset_index(drop=True)
        res51 = pipe.predict(df_raw=df51, checkpoint_id="fd001_ensemble_v2", selected_engine_id=51, include_xai=True)
        assert abs(res51.prediction["member_predictions"]["TCN_40"] - 107.281) < 0.02
        assert abs(res51.prediction["member_predictions"]["TCN_60"] - 97.936) < 0.02
        assert abs(res51.prediction["pred_rul_cycles"] - 101.17) < 0.02
        assert "0.3458" in res51.prediction["ensemble_aggregation"]["formula"]
        bs51 = explainer.evaluate_baseline_sensitivity(df51, checkpoint_id="fd001_ensemble_v2", n_steps=30)
        assert bs51["percentage_checks_all_valid"] is True
        assert abs(bs51["ab_init_pct_sum"] - 100.0) <= 0.15
        assert abs(bs51["ig_init_pct_sum"] - 100.0) <= 0.15

        # Follow-up conciseness guidance triggers on follow-up turns
        rw_fu = rewrite_query_with_context(
            "How was the 101.17 prediction calculated?",
            active_engine_ctx={"engine_id": 51, "selected_cycle": 144, "sensor_trends": []},
            active_prediction={"success": True, "pred_rul_cycles": 101.17},
            recent_messages=[{"role": "user", "content": "Diagnose Engine 51"}, {"role": "assistant", "content": "Full report..."}],
        )
        assert "FOLLOW-UP CONCISENESS" in rw_fu.guidance_note_for_llm


class TestGeminiReliabilityAndStreamRecovery:
    def test_05_sync_503_retry_preserves_exact_prompt_and_succeeds(self):
        seen_prompts = []

        class FakeModels:
            def __init__(self):
                self.calls = 0

            def generate_content(self, model, contents, config):
                self.calls += 1
                seen_prompts.append(contents)
                if self.calls <= 2:
                    raise RuntimeError("503 UNAVAILABLE: Service temporarily overloaded")
                return SimpleNamespace(text="Recovered grounded answer for Engine #16 [Saved Engine Context] [E1].")

        fake_client = SimpleNamespace(models=FakeModels())
        prompt_text = "ENGINE #16 | RUL=93.84 | EVIDENCE [E1]"
        res = generate_content_with_retry(
            client=fake_client,
            model="gemini-3.5-flash-lite",
            contents=prompt_text,
            config={"temp": 0.0},
            fallback_models=["gemini-3.5-flash-lite"],
            max_attempts=4,
            base_delay=0.01,
            sleep_fn=lambda _: None,
        )
        assert res.attempts == 3 and res.retries == 2
        assert "Engine #16" in res.text
        assert all(p == prompt_text for p in seen_prompts)
        assert is_transient_gemini_error(RuntimeError("503 UNAVAILABLE")) is True
        assert is_transient_gemini_error(ValueError("Invalid API key")) is False

    def test_06_midstream_503_emits_stream_reset_and_persists_single_clean_message(self, tmp_path, shared_rag):
        class FlakyStreamModels:
            def __init__(self):
                self.stream_calls = 0
                self.captured_prompts = []

            def generate_content_stream(self, model, contents, config):
                self.stream_calls += 1
                self.captured_prompts.append(contents)
                if self.stream_calls == 1:
                    def _broken():
                        yield SimpleNamespace(text="Partial corrupted start ")
                        raise RuntimeError("503 UNAVAILABLE: stream interrupted mid-response")
                    return _broken()
                def _good():
                    yield SimpleNamespace(text="Complete recovered answer for Engine #16 ")
                    yield SimpleNamespace(text="[Saved Engine Context] [E1].")
                return _good()

            def generate_content(self, model, contents, config):
                return SimpleNamespace(text="Fallback complete answer [E1].")

        fake_models = FlakyStreamModels()
        fake_assistant = SimpleNamespace(
            rag=shared_rag,
            client=SimpleNamespace(models=fake_models),
            model="gemini-3.5-flash-lite",
        )
        db = DatabaseManager(db_path=str(tmp_path / "retry_test.db"))
        att = AttachmentManager(db=db, storage_root=str(tmp_path / "mem"))
        cm = ConversationManager(db=db, attachments=att)
        mm = ConversationMemoryManager(db=db, conv_manager=cm, att_manager=att, rag_assistant=fake_assistant)

        conv = cm.create_conversation(owner_id="u_retry")
        cm.save_engine_context_and_prediction(
            conversation_id=conv["id"], owner_id="u_retry", engine_id=16, source_kind="custom_csv",
            dataset_or_checkpoint="fd001_ensemble_v2", model_version="FD001 Ensemble",
            selected_cycle=113, cycles_supplied=113, success=True, pred_rul_cycles=93.84,
            pred_rul_capped=93.84, uncertainty_calibrated=True, conformal_95_low=68.8,
            conformal_95_high=118.88, conformal_90_low=77.03, conformal_90_high=110.65,
            risk_level="LOW",
        )

        # Patch sleep inside stream_content_with_retry via monkeypatch? Not needed because base_delay runs fast (~0.5s)
        events = list(mm.stream_chat_turn(
            conversation_id=conv["id"],
            owner_id="u_retry",
            user_question="how can we improve the rules of this aero engine",
        ))
        types_seen = [e["type"] for e in events]
        assert "stream_reset" in types_seen
        assert "resolved" in types_seen and "done" in types_seen

        # Verify exact prompt preservation across stream retries
        assert len(fake_models.captured_prompts) >= 2
        assert fake_models.captured_prompts[0] == fake_models.captured_prompts[1]
        assert "93.84" in fake_models.captured_prompts[1]

        # Verify SQLite has EXACTLY 1 user message (verbatim!) and 1 complete assistant message (zero partial/duplicates!)
        detail = cm.get_conversation_detail(conv["id"], owner_id="u_retry")
        users = [m for m in detail["messages"] if m["role"] == "user"]
        assts = [m for m in detail["messages"] if m["role"] == "assistant"]
        assert len(users) == 1
        assert users[0]["content"] == "how can we improve the rules of this aero engine"
        assert len(assts) == 1
        assert "Partial corrupted start" not in assts[0]["content"]
        assert "Complete recovered answer for Engine #16" in assts[0]["content"]
        assert assts[0]["metadata"]["rewritten_query"] is not None
        assert assts[0]["metadata"]["rewrite_metadata"]["intent"] == "improve_physical_engine_life"
        db.dispose()
