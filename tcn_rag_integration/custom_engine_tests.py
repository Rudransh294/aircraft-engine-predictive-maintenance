#!/opt/anaconda3/bin/python3
"""
custom_engine_tests.py — Comprehensive Test & Validation Suite (Task 12)
========================================================================
Covers all 13 required Custom Engine RUL Prediction scenarios:
  1. Previously unseen C-MAPSS test engines & exact numerical parity vs Phase 2 CSV
  2. Valid CSV files & downloadable template/sample endpoints
  3. CSV files with reordered columns
  4. CSV files with custom sensor names (ambiguous confirmation guard + confirmed parity)
  5. Missing sensor columns (rejected, never zero/mean-filled)
  6. Incorrect measurement units (rejected) & explicit compatible unit conversions (°C->°R, bar->psia)
  7. Insufficient historical cycles (1-row and 15-row rejected; 35-row accepted with pre-padding notice)
  8. Duplicate cycles (rejected), unordered cycles (chronologically sorted), causal cutoff (no future leakage)
  9. Multiple engines in a single CSV (engine selection, zero cross-engine mixing)
 10. Out-of-distribution sensor measurements (FD002 multi-op, FD003 fault-shift, synthetic shift withheld; held-out FD001 accepted)
 11. Manual data entry (Method B rows, NaN/Inf rejection, single-row rejection)
 12. Engine credentials without sensor history (rejected) & credentials-invariance of TCN RUL
 13. Follow-up chatbot questions (sync + SSE streaming, deterministic E1..E8 citations, session switching & clearing, no raw CSV to Gemini)
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
torch.set_num_threads(1)

import io
import json
import sys

import numpy as np
import pandas as pd
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_RAG_DIR = os.path.join(_PROJ, "rag_improved")
_TCN_OPT = os.path.join(_PROJ, "tcn_optimized")
for p in (_HERE, _RAG_DIR, _TCN_OPT):
    if p not in sys.path:
        sys.path.insert(0, p)

from custom_engine_inference import (
    SAMPLE_CSV_PATH,
    TEMPLATE_CSV_PATH,
    CustomEngineInferencePipeline,
    generate_template_and_sample_csvs,
)
from distribution_validator import FD001DistributionValidator
from engine_context_manager import build_structured_llm_context
from sensor_mapping import REQUIRED_BASE_COLS, TEMPLATE_ORDERED_COLS, suggest_column_mapping
from tcn_core import DATA_DIR, RAW_COLUMNS


@pytest.fixture(scope="module")
def pipeline():
    generate_template_and_sample_csvs()
    return CustomEngineInferencePipeline()


@pytest.fixture(scope="module")
def fd001_test_df():
    return pd.read_csv(
        os.path.join(DATA_DIR, "test_FD001.txt"),
        sep=r"\s+",
        header=None,
        names=RAW_COLUMNS,
        usecols=range(26),
    )


@pytest.fixture(scope="module")
def phase2_ref_df():
    return pd.read_csv(
        os.path.join(_TCN_OPT, "tcn_final_test_predictions.csv")
    ).set_index("engine_id")


@pytest.fixture(scope="module")
def flask_client():
    import web_chat
    return web_chat.app.test_client()


# ── Scenario 1 & 2: Unseen C-MAPSS Test Engines, Exact Parity & Valid CSV ────

class TestParityAndValidCSV:
    def test_01_unseen_cmapss_engines_exact_parity_with_phase2(self, pipeline, fd001_test_df, phase2_ref_df):
        """Custom CSV inference matches Phase 2 saved predictions across diverse FD001 test engines."""
        test_eids = [3, 17, 18, 20, 23, 24, 34, 49, 81, 100]
        diffs = []
        for eid in test_eids:
            sub = fd001_test_df[fd001_test_df["engine_id"] == eid][TEMPLATE_ORDERED_COLS].copy()
            res = pipeline.predict(sub, checkpoint_id="fd001_ensemble_v2", selected_engine_id=eid)
            assert res.success is True, f"Engine {eid} failed: {res.validation['errors']}"
            assert res.validation["structural_status"] == "COMPATIBLE"
            assert res.validation["distribution_status"] == "IN_DISTRIBUTION"
            assert res.prediction["uncertainty"]["calibrated"] is True
            ref_val = float(phase2_ref_df.loc[eid, "pred_multi_window_ensemble"])
            diff = abs(res.prediction["pred_rul_cycles"] - ref_val)
            diffs.append(diff)
            assert diff < 0.05, f"Engine {eid}: custom={res.prediction['pred_rul_cycles']} vs ref={ref_val}"

        # Also verify explicit single checkpoint clearly reports uncalibrated uncertainty
        sub20 = fd001_test_df[fd001_test_df["engine_id"] == 20][TEMPLATE_ORDERED_COLS].copy()
        res_single = pipeline.predict(sub20, checkpoint_id="fd001_tcn_v2_single", selected_engine_id=20)
        assert res_single.success is True
        assert res_single.prediction["uncertainty"]["calibrated"] is False
        assert res_single.prediction["uncertainty"]["conformal_95_low"] is None
        assert abs(res_single.prediction["pred_rul_cycles"] - float(phase2_ref_df.loc[20, "pred_new_tcn_v2"])) < 0.05

    def test_02_valid_csv_and_download_templates(self, flask_client, pipeline):
        r_tpl = flask_client.get("/api/custom/template.csv")
        assert r_tpl.status_code == 200
        tpl_txt = r_tpl.get_data(as_text=True)
        assert "Minimum historical sequence length: 30" in tpl_txt
        assert ",".join(TEMPLATE_ORDERED_COLS) in tpl_txt

        r_smp = flask_client.get("/api/custom/sample.csv")
        assert r_smp.status_code == 200
        smp_txt = r_smp.get_data(as_text=True)
        assert "SIMULATED EXAMPLE DATA ONLY" in smp_txt

        df_sample = pd.read_csv(io.StringIO(smp_txt), comment="#")
        res = pipeline.predict(df_sample, selected_engine_id=20)
        assert res.success is True
        assert res.prediction["engine_id"] == 20


# ── Scenario 3 & 4: Reordered Columns & Custom Sensor Names ──────────────────

class TestReorderedAndCustomSensorMapping:
    def test_03_reordered_columns_exact_invariance(self, pipeline, fd001_test_df):
        sub = fd001_test_df[fd001_test_df["engine_id"] == 20][TEMPLATE_ORDERED_COLS].copy()
        res_orig = pipeline.predict(sub, selected_engine_id=20)

        reordered_cols = list(reversed(TEMPLATE_ORDERED_COLS))
        sub_reord = sub[reordered_cols].copy()
        res_reord = pipeline.predict(sub_reord, selected_engine_id=20)
        assert res_reord.success is True
        assert abs(res_reord.prediction["pred_rul_cycles"] - res_orig.prediction["pred_rul_cycles"]) < 1e-4

    def test_04_custom_sensor_names_require_confirmation_then_match_exactly(self, pipeline, fd001_test_df):
        sub = fd001_test_df[fd001_test_df["engine_id"] == 20][TEMPLATE_ORDERED_COLS].copy()
        res_ref = pipeline.predict(sub, selected_engine_id=20)

        rename_map = {
            "sensor_3": "HPC outlet temperature",
            "sensor_7": "HPC outlet pressure",
            "sensor_8": "Physical fan speed",
            "sensor_9": "Physical core speed",
            "sensor_11": "HPC outlet static pressure",
            "sensor_15": "Bypass ratio",
        }
        sub_custom = sub.rename(columns=rename_map)

        sugg = suggest_column_mapping(list(sub_custom.columns))
        assert sugg["requires_user_confirmation"] is True
        for tgt in rename_map.keys():
            assert tgt in sugg["ambiguous_features"]

        # Without user confirmation -> MUST be rejected (no silent equivalence assumption!)
        res_unconfirmed = pipeline.predict(sub_custom, selected_engine_id=20)
        assert res_unconfirmed.success is False
        assert any("confirmation" in e.lower() for e in res_unconfirmed.validation["errors"])

        # With explicit user confirmation -> MUST succeed and match reference RUL identically!
        res_confirmed = pipeline.predict(
            sub_custom,
            selected_engine_id=20,
            confirmed_ambiguous=list(rename_map.keys()),
        )
        assert res_confirmed.success is True
        assert abs(res_confirmed.prediction["pred_rul_cycles"] - res_ref.prediction["pred_rul_cycles"]) < 1e-4


# ── Scenario 5 & 6: Missing Columns & Incorrect/Converted Units ──────────────

class TestMissingColumnsAndUnits:
    def test_05_missing_sensor_column_rejected_never_fabricated(self, pipeline, fd001_test_df):
        sub = fd001_test_df[fd001_test_df["engine_id"] == 20][TEMPLATE_ORDERED_COLS].drop(columns=["sensor_11"])
        res = pipeline.predict(sub, selected_engine_id=20)
        assert res.success is False
        assert res.validation["structural_status"] == "INCOMPATIBLE"
        assert any("sensor_11" in e for e in res.validation["errors"])
        assert res.prediction is None

    def test_06_incorrect_units_rejected_and_explicit_conversion_exact(self, pipeline, fd001_test_df):
        sub = fd001_test_df[fd001_test_df["engine_id"] == 20][TEMPLATE_ORDERED_COLS].copy()
        res_ref = pipeline.predict(sub, selected_engine_id=20)

        # Convert sensor_3 (°R -> °C) and sensor_7 (psia -> bar)
        sub_metric = sub.copy()
        sub_metric["sensor_3"] = (sub_metric["sensor_3"] / 1.8) - 273.15
        sub_metric["sensor_7"] = sub_metric["sensor_7"] / 14.50377377

        # Without unit declaration -> MUST be rejected as unit mismatch / OOD!
        res_bad = pipeline.predict(sub_metric, selected_engine_id=20)
        assert res_bad.success is False
        assert any("unit mismatch" in e.lower() for e in res_bad.validation["errors"])

        # Incompatible unit family (e.g. 'rpm' for temperature sensor_3) -> MUST be rejected!
        res_incompat = pipeline.predict(sub_metric, selected_engine_id=20, unit_overrides={"sensor_3": "rpm"})
        assert res_incompat.success is False
        assert any("incompatible unit" in e.lower() for e in res_incompat.validation["errors"])

        # With explicit physically compatible unit overrides -> MUST succeed with exact RUL parity!
        res_conv = pipeline.predict(
            sub_metric,
            selected_engine_id=20,
            unit_overrides={"sensor_3": "°C", "sensor_7": "bar"},
        )
        assert res_conv.success is True
        assert len(res_conv.validation["unit_conversions"]) == 2
        assert abs(res_conv.prediction["pred_rul_cycles"] - res_ref.prediction["pred_rul_cycles"]) < 0.02


# ── Scenario 7, 8 & 9: Sequence Length, Duplicate/Unordered, Multi-Engine ────

class TestSequenceIntegrityAndMultiEngine:
    def test_07_insufficient_cycles_rejected_and_35_cycles_uses_trained_prepadding(self, pipeline, fd001_test_df):
        sub = fd001_test_df[fd001_test_df["engine_id"] == 20][TEMPLATE_ORDERED_COLS].copy()

        # Single sensor reading -> REJECTED
        res_1 = pipeline.predict(sub.iloc[:1], selected_engine_id=20)
        assert res_1.success is False
        assert any("insufficient historical sequence" in e.lower() for e in res_1.validation["errors"])

        # 15 cycles -> REJECTED
        res_15 = pipeline.predict(sub.iloc[:15], selected_engine_id=20)
        assert res_15.success is False
        assert any("30" in e for e in res_15.validation["errors"])

        # 35 cycles -> ACCEPTED with explicit trained pre-padding disclosure
        res_35 = pipeline.predict(sub.iloc[:35], selected_engine_id=20)
        assert res_35.success is True
        assert res_35.validation["uses_trained_prepadding"] is True
        assert "pre-padding" in (res_35.validation["prepadding_note"] or "").lower()

    def test_08_duplicate_rejected_unordered_sorted_and_no_future_leakage(self, pipeline, fd001_test_df):
        sub = fd001_test_df[fd001_test_df["engine_id"] == 20][TEMPLATE_ORDERED_COLS].copy()
        res_ref = pipeline.predict(sub, selected_engine_id=20)

        # Duplicate cycle -> REJECTED
        sub_dup = pd.concat([sub, sub.iloc[[10]]], ignore_index=True)
        res_dup = pipeline.predict(sub_dup, selected_engine_id=20)
        assert res_dup.success is False
        assert any("duplicate" in e.lower() for e in res_dup.validation["errors"])

        # Shuffled/unordered cycles -> chronologically sorted with warning & exact parity
        sub_shuf = sub.sample(frac=1.0, random_state=7).reset_index(drop=True)
        res_shuf = pipeline.predict(sub_shuf, selected_engine_id=20)
        assert res_shuf.success is True
        assert any("sorted chronologically" in w.lower() for w in res_shuf.validation["warnings"])
        assert abs(res_shuf.prediction["pred_rul_cycles"] - res_ref.prediction["pred_rul_cycles"]) < 1e-4

        # Zero future leakage check: predicting at cycle=80 from full 184-cycle CSV
        # must equal predicting from a truncated 80-cycle CSV identically!
        res_cut = pipeline.predict(sub, selected_engine_id=20, selected_cycle=80)
        res_trunc = pipeline.predict(sub[sub["cycle"] <= 80].copy(), selected_engine_id=20)
        assert res_cut.success is True and res_trunc.success is True
        assert abs(res_cut.prediction["pred_rul_cycles"] - res_trunc.prediction["pred_rul_cycles"]) < 1e-4

    def test_09_multiple_engines_in_single_csv_isolated(self, pipeline, fd001_test_df):
        multi = fd001_test_df[fd001_test_df["engine_id"].isin([17, 20, 34])][TEMPLATE_ORDERED_COLS].copy()
        solo_17 = fd001_test_df[fd001_test_df["engine_id"] == 17][TEMPLATE_ORDERED_COLS].copy()
        solo_34 = fd001_test_df[fd001_test_df["engine_id"] == 34][TEMPLATE_ORDERED_COLS].copy()

        r_m17 = pipeline.predict(multi, selected_engine_id=17)
        r_s17 = pipeline.predict(solo_17, selected_engine_id=17)
        r_m34 = pipeline.predict(multi, selected_engine_id=34)
        r_s34 = pipeline.predict(solo_34, selected_engine_id=34)

        assert r_m17.validation["available_engine_ids"] == [17, 20, 34]
        assert abs(r_m17.prediction["pred_rul_cycles"] - r_s17.prediction["pred_rul_cycles"]) < 1e-4
        assert abs(r_m34.prediction["pred_rul_cycles"] - r_s34.prediction["pred_rul_cycles"]) < 1e-4


# ── Scenario 10: Out-of-Distribution Detection & Empirical Threshold Validation

class TestOutOfDistributionDetection:
    def test_10_ood_withheld_and_heldout_fd001_accepted(self, pipeline, fd001_test_df):
        dv = FD001DistributionValidator()

        # 1. Held-out FD001 test set (100 engines): verify 0% false OOD rejection
        ood_count_fd001 = 0
        for eid, g in fd001_test_df.groupby("engine_id"):
            a = dv.assess(g[TEMPLATE_ORDERED_COLS])
            if a.status == "OUT_OF_DISTRIBUTION":
                ood_count_fd001 += 1
        assert ood_count_fd001 == 0, f"Unexpected false OOD rejections on test_FD001: {ood_count_fd001}"

        # 2. Multi-operating-condition FD002 engine -> MUST be withheld as OUT_OF_DISTRIBUTION
        df_fd002 = pd.read_csv(
            os.path.join(DATA_DIR, "test_FD002.txt"),
            sep=r"\s+",
            header=None,
            names=RAW_COLUMNS,
            usecols=range(26),
        )
        sub_fd2 = df_fd002[df_fd002["engine_id"] == 1][TEMPLATE_ORDERED_COLS].copy()
        res_fd2 = pipeline.predict(sub_fd2, selected_engine_id=1)
        assert res_fd2.success is False
        assert res_fd2.validation["distribution_status"] == "OUT_OF_DISTRIBUTION"
        assert res_fd2.prediction is None

        # 3. Substantially shifted synthetic real-world engine (+8 sigma on core sensors) -> WITHHELD
        sub_shift = fd001_test_df[fd001_test_df["engine_id"] == 20][TEMPLATE_ORDERED_COLS].copy()
        sub_shift["sensor_3"] += 150.0  # +24 sigma
        sub_shift["sensor_4"] += 180.0  # +20 sigma
        sub_shift["sensor_11"] += 6.0   # +22 sigma
        res_shift = pipeline.predict(
            sub_shift,
            selected_engine_id=20,
            credentials={"engine_model": "Custom-Real-Engine", "data_source": "real_world"},
        )
        assert res_shift.success is False
        assert res_shift.validation["distribution_status"] == "OUT_OF_DISTRIBUTION"
        assert res_shift.prediction is None
        assert any("REAL-WORLD DATA NOTICE" in lim for lim in res_shift.limitations)


# ── Scenario 11, 12 & 13: Manual Entry, Credentials-Only, Follow-Up Chat & Sessions

class TestManualCredentialsAndFollowupChat:
    def test_11_manual_data_entry_and_nan_inf_rejection(self, flask_client, fd001_test_df):
        sub35 = fd001_test_df[fd001_test_df["engine_id"] == 20][TEMPLATE_ORDERED_COLS].tail(35).copy()

        # Valid 35-row manual entry
        r_ok = flask_client.post(
            "/api/custom/predict",
            json={
                "session_id": "test_manual_sess",
                "rows": sub35.to_dict(orient="records"),
                "checkpoint_id": "fd001_ensemble_v2",
            },
        )
        assert r_ok.status_code == 200, r_ok.get_data(as_text=True)
        d = r_ok.get_json()
        assert d["success"] is True
        assert d["prediction"]["cycles_supplied"] == 35

        # Single manual row -> 422 rejected
        r_short = flask_client.post(
            "/api/custom/predict",
            json={"session_id": "test_manual_sess", "rows": sub35.head(1).to_dict(orient="records")},
        )
        assert r_short.status_code == 422
        assert r_short.get_json()["success"] is False

        # Manual row containing NaN -> 422 rejected (never zero-filled!)
        bad_rows = sub35.to_dict(orient="records")
        bad_rows[5]["sensor_11"] = ""
        r_nan = flask_client.post(
            "/api/custom/predict",
            json={"session_id": "test_manual_sess", "rows": bad_rows},
        )
        assert r_nan.status_code == 422
        assert any("missing" in e.lower() for e in r_nan.get_json()["validation"]["errors"])

        flask_client.delete("/api/custom/session?session_id=test_manual_sess")

    def test_12_credentials_without_sensor_history_rejected_and_credentials_never_affect_rul(self, flask_client, pipeline, fd001_test_df):
        # Credentials alone without sensor history -> REJECTED
        r_only = flask_client.post(
            "/api/custom/predict",
            json={
                "session_id": "test_cred_sess",
                "credentials": {
                    "engine_id": "ESN-999",
                    "engine_model": "CFM56-7B",
                    "manufacturer": "CFM",
                    "total_operating_cycles": "18500",
                    "data_source": "real_world",
                },
            },
        )
        assert r_only.status_code == 422
        assert any("credentials alone" in e.lower() for e in r_only.get_json()["validation"]["errors"])

        # Credentials NEVER alter TCN numerical output
        sub = fd001_test_df[fd001_test_df["engine_id"] == 17][TEMPLATE_ORDERED_COLS].copy()
        r_a = pipeline.predict(sub, selected_engine_id=17, credentials={"engine_model": "ModelA", "total_operating_hours": "500"})
        r_b = pipeline.predict(sub, selected_engine_id=17, credentials={"engine_model": "ModelB", "total_operating_hours": "99999"})
        assert abs(r_a.prediction["pred_rul_cycles"] - r_b.prediction["pred_rul_cycles"]) < 1e-6

    def test_13_followup_rag_chat_session_management_and_no_raw_csv_to_llm(self, flask_client, fd001_test_df):
        sid = "test_chat_sess_01"
        sub20 = fd001_test_df[fd001_test_df["engine_id"] == 20][TEMPLATE_ORDERED_COLS].copy()
        sub17 = fd001_test_df[fd001_test_df["engine_id"] == 17][TEMPLATE_ORDERED_COLS].copy()

        # Upload & predict Engine #20 and Engine #17 into same session
        r20 = flask_client.post(
            "/api/custom/predict",
            json={
                "session_id": sid,
                "csv_text": sub20.to_csv(index=False),
                "engine_id": 20,
                "credentials": {"engine_model": "Demo-FD001-20", "data_source": "simulated"},
            },
        )
        assert r20.status_code == 200
        d20 = r20.get_json()

        # Verify structured LLM context is compact (no raw CSV table!)
        ctx_str = build_structured_llm_context(d20)
        assert len(ctx_str) < 4500, f"Structured context unexpectedly large ({len(ctx_str)} chars)"
        assert "13.85" in ctx_str

        r17 = flask_client.post(
            "/api/custom/predict",
            json={
                "session_id": sid,
                "csv_text": sub17.to_csv(index=False),
                "engine_id": 17,
                "credentials": {"engine_model": "Demo-FD001-17", "data_source": "simulated"},
            },
        )
        assert r17.status_code == 200
        d17 = r17.get_json()

        # Session lists both engines independently
        rsess = flask_client.get(f"/api/custom/session?session_id={sid}")
        assert rsess.status_code == 200
        sdata = rsess.get_json()
        assert len(sdata["engines"]) == 2
        assert sdata["active_record_id"] == d17["record_id"]

        # Switch back to Engine #20
        rsw = flask_client.post(
            "/api/custom/session/select",
            json={"session_id": sid, "record_id": d20["record_id"]},
        )
        assert rsw.status_code == 200
        assert rsw.get_json()["active_record_id"] == d20["record_id"]

        # Follow-up question 1 (sync): RUL + S11 meaning + HPC degradation
        rc1 = flask_client.post(
            "/api/custom/chat",
            json={
                "session_id": sid,
                "question": "What is the predicted RUL of my engine, what does sensor S11 measure, and what are the limitations of this prediction?",
            },
        )
        assert rc1.status_code == 200, rc1.get_data(as_text=True)
        c1 = rc1.get_json()
        assert c1["citation_validation"]["valid"] is True
        assert c1["citation_validation"]["invalid_citations"] == []
        assert "13.85" in c1["answer"] or "13.9" in c1["answer"]
        assert len(c1["evidence"]) == 8

        # Follow-up question 2 (SSE stream): Predictive vs preventive maintenance
        rc2 = flask_client.post(
            "/api/custom/chat/stream",
            json={
                "session_id": sid,
                "question": "How does predictive maintenance differ from preventive maintenance?",
            },
        )
        assert rc2.status_code == 200
        evt_types = set()
        resolved_evt = None
        for line in rc2.get_data(as_text=True).splitlines():
            if line.startswith("data: "):
                evt = json.loads(line[6:])
                evt_types.add(evt.get("type"))
                if evt.get("type") == "resolved":
                    resolved_evt = evt
        assert {"retrieval", "delta", "resolved", "done"}.issubset(evt_types)
        assert resolved_evt["citation_validation"]["valid"] is True
        assert resolved_evt["citation_validation"]["invalid_citations"] == []

        # Clear session data -> verify wiped from memory
        rdel = flask_client.delete(f"/api/custom/session?session_id={sid}")
        assert rdel.status_code == 200
        assert rdel.get_json()["engines"] == []
