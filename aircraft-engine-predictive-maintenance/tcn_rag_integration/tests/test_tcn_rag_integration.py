"""
test_tcn_rag_integration.py — Unit, Numerical Parity & API Tests for TCN-RAG Integration
=========================================================================================
Verifies:
  1. Exact numerical parity of live TCNEnsemblePredictor against saved Phase 2
     `tcn_final_test_predictions.csv` across all 100 FD001 test engines
     (point RUL, 95% conformal intervals, capped RMSE == 13.621).
  2. Strict no-ground-truth-leakage guarantee inside TCN predictor & query builder.
  3. Risk stratification & mid-life uncertainty warning rules.
  4. Causal C-MAPSS sensor drift & subsystem attribution.
  5. Telemetry-to-RAG query plan generation & formatting.
  6. Balanced FAA + PDM evidence merging & deterministic citation resolution.
  7. Live Flask endpoints (`/api/health`, `/api/tcn/fleet`, `/api/tcn/predict/20`,
     `/api/tcn/diagnose`, `/api/tcn/diagnose/stream`, `/api/tcn/diagnose/csv`).
"""

import io
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_INT_DIR = os.path.abspath(os.path.join(_TESTS_DIR, ".."))
_PROJ_DIR = os.path.abspath(os.path.join(_INT_DIR, ".."))
_RAG_DIR = os.path.join(_PROJ_DIR, "rag_improved")
if _INT_DIR not in sys.path:
    sys.path.insert(0, _INT_DIR)
if _RAG_DIR not in sys.path:
    sys.path.insert(0, _RAG_DIR)

from query_builder import build_diagnostic_query_plan, format_telemetry_block
from tcn_predictor import (
    CMAPSS_SENSOR_CATALOG,
    TCNEnsemblePredictor,
    classify_risk,
)


@pytest.fixture(scope="module")
def predictor():
    return TCNEnsemblePredictor()


class TestTCNNumericalParity:
    def test_fleet_exact_parity_with_phase2_saved_predictions(self, predictor):
        """
        Live batch inference on all 100 test_FD001 engines must match the
        saved Phase 2 `tcn_final_test_predictions.csv` (`Existing_Ensemble`).
        """
        csv_path = os.path.join(_PROJ_DIR, "tcn_optimized", "tcn_final_test_predictions.csv")
        ref = pd.read_csv(csv_path).sort_values("engine_id").reset_index(drop=True)

        fleet = predictor.get_fd001_fleet_summary()
        assert fleet["total_engines"] == 100
        live_by_id = {r["engine_id"]: r for r in fleet["engines"]}

        live_preds = np.array([live_by_id[int(eid)]["pred_rul_cycles"] for eid in ref["engine_id"]])
        ref_preds = ref["pred_multi_window_ensemble"].values
        max_diff = float(np.max(np.abs(live_preds - ref_preds)))
        assert max_diff < 0.05, f"Live ensemble diverged from Phase 2 CSV by {max_diff:.4f} cycles"

        # Check capped RMSE matches reported 13.621
        y_capped = ref["actual_rul_capped"].values
        rmse = float(np.sqrt(np.mean((live_preds - y_capped) ** 2)))
        assert abs(rmse - 13.621) < 0.02, f"Expected RMSE ~13.621, got {rmse:.4f}"

    def test_single_engine_prediction_matches_fleet_and_has_trajectory(self, predictor):
        pred = predictor.predict_fd001_engine(engine_id=20, include_trajectory=True)
        assert pred.engine_id == 20
        assert pred.risk_level == "CRITICAL"
        assert 0.0 <= pred.conformal_95_low <= pred.pred_rul_capped <= pred.conformal_95_high <= 125.0
        assert len(pred.trajectory) >= 5
        assert len(pred.top_drifting_sensors) == 5
        assert len(pred.affected_subsystems) >= 1

    def test_cycle_truncation_replay_is_strictly_causal(self, predictor):
        p_early = predictor.predict_fd001_engine(engine_id=20, max_cycle=50, include_trajectory=True)
        p_late = predictor.predict_fd001_engine(engine_id=20, include_trajectory=True)
        assert p_early.observed_cycles == 50
        assert p_late.observed_cycles > 50
        # Engine 20 degrades toward failure; earlier cycle should predict substantially higher RUL
        assert p_early.pred_rul_cycles > p_late.pred_rul_cycles + 25.0


class TestRiskAndSensorAttribution:
    def test_risk_stratification_uses_conservative_lower_bound(self):
        lvl, _, _, _ = classify_risk(pred_rul=15.0, conf_95_low=3.0, conf_95_width=22.0)
        assert lvl == "CRITICAL"

        # Even if point RUL is 25, a lower bound <= 5 triggers CRITICAL conservatively
        lvl2, _, _, _ = classify_risk(pred_rul=25.0, conf_95_low=4.5, conf_95_width=40.0)
        assert lvl2 == "CRITICAL"

        # Mid-life 60-89 zone always triggers high_uncertainty_warning
        lvl3, _, high_unc, note = classify_risk(pred_rul=72.0, conf_95_low=48.0, conf_95_width=44.0)
        assert lvl3 == "MODERATE"
        assert high_unc is True
        assert "60–89" in note

        lvl4, _, high_unc4, _ = classify_risk(pred_rul=105.0, conf_95_low=82.0, conf_95_width=43.0)
        assert lvl4 == "LOW"
        assert high_unc4 is False

    def test_sensor_catalog_matches_cmapss_table(self):
        assert CMAPSS_SENSOR_CATALOG["sensor_3"]["symbol"] == "T30"
        assert CMAPSS_SENSOR_CATALOG["sensor_4"]["symbol"] == "T50"
        assert CMAPSS_SENSOR_CATALOG["sensor_11"]["symbol"] == "Ps30"
        assert CMAPSS_SENSOR_CATALOG["sensor_20"]["symbol"] == "W31"
        assert CMAPSS_SENSOR_CATALOG["sensor_21"]["symbol"] == "W32"

    def test_query_builder_auto_and_contextual_modes_no_ground_truth(self, predictor):
        pred = predictor.predict_fd001_engine(engine_id=34, include_trajectory=False)
        plan_auto = build_diagnostic_query_plan(pred)
        assert plan_auto.mode == "auto_diagnostic"
        assert "turbine engine" in plan_auto.faa_inspection_query.lower()
        assert "C-MAPSS" in plan_auto.pdm_prognostic_query

        q = "What FAA turbine blade and compressor inspections apply to this engine?"
        plan_qa = build_diagnostic_query_plan(pred, user_question=q)
        assert plan_qa.mode == "contextual_qa"
        assert plan_qa.faa_inspection_query == q
        assert plan_qa.user_question == q

        telemetry_txt = format_telemetry_block(pred)
        assert "actual_rul" not in telemetry_txt.lower()
        assert f"Engine ID: #34" in telemetry_txt
        assert "Calibrated 95% Conformal Interval" in telemetry_txt


class TestFlaskIntegratedEndpoints:
    @pytest.fixture(scope="class")
    def client(self):
        import web_chat
        return web_chat.app.test_client()

    def test_health_reports_tcn_integrated(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        d = r.get_json()
        assert d["status"] == "ok"
        assert d["tcn_integrated"] is True
        assert d["chunks"] == 1932

    def test_tcn_fleet_and_predict_endpoints(self, client):
        rf = client.get("/api/tcn/fleet")
        assert rf.status_code == 200
        fd = rf.get_json()
        assert fd["total_engines"] == 100
        assert sum(fd["risk_counts"].values()) == 100

        rp = client.get("/api/tcn/predict/20")
        assert rp.status_code == 200
        pd_json = rp.get_json()
        assert pd_json["engine_id"] == 20
        assert pd_json["risk_level"] == "CRITICAL"

        rp_early = client.get("/api/tcn/predict/20?cycle=45")
        assert rp_early.status_code == 200
        assert rp_early.get_json()["observed_cycles"] == 45

    def test_tcn_diagnose_sync_stream_and_csv(self, client, predictor):
        # 1. Sync diagnose
        r = client.post("/api/tcn/diagnose", json={"engine_id": 20})
        assert r.status_code == 200, r.get_data(as_text=True)
        d = r.get_json()
        assert d["engine_id"] == 20
        assert len(d["evidence"]) == 8
        assert d["source_counts"]["faa"] >= 2
        assert d["source_counts"]["pdm"] >= 2
        assert d["citation_validation"]["valid"] is True
        assert d["citation_validation"]["invalid_citations"] == []
        assert "[TCN Telemetry]" in d["advisory"]

        # 2. Stream diagnose
        rs = client.post(
            "/api/tcn/diagnose/stream",
            json={
                "engine_id": 18,
                "question": "Why is Engine 18 elevated risk and what FAA hot-section or compressor inspections apply?",
            },
        )
        assert rs.status_code == 200
        evt_types = set()
        resolved_evt = None
        for line in rs.get_data(as_text=True).splitlines():
            if line.startswith("data: "):
                evt = json.loads(line[6:])
                evt_types.add(evt.get("type"))
                if evt.get("type") == "resolved":
                    resolved_evt = evt
        assert {"tcn", "retrieval", "delta", "resolved", "done"}.issubset(evt_types)
        assert resolved_evt["citation_validation"]["valid"] is True
        assert resolved_evt["citation_validation"]["invalid_citations"] == []

        # 3. Custom CSV upload diagnose
        sub_df = predictor.df_test_fd001[predictor.df_test_fd001["engine_id"] == 24].copy()
        csv_bytes = sub_df.to_csv(index=False).encode("utf-8")
        rc = client.post(
            "/api/tcn/diagnose/csv",
            data={
                "file": (io.BytesIO(csv_bytes), "engine_24_sample.csv"),
                "engine_id": "24",
            },
            content_type="multipart/form-data",
        )
        assert rc.status_code == 200, rc.get_data(as_text=True)
        cd = rc.get_json()
        assert cd["engine_id"] == 24
        assert cd["citation_validation"]["valid"] is True
        assert cd["citation_validation"]["invalid_citations"] == []
