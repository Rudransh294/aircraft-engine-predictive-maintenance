#!/opt/anaconda3/bin/python3
"""
tcn_predictor.py — Live Multi-Window TCN RUL Predictor & Sensor Drift Analyzer
==============================================================================
Wraps the retained Phase 2 Multi-Window TCN Ensemble (`Existing_Ensemble`:
TCN-40 [0.3458] + TCN-60 [0.6542], `ema_10` causal features, `asym_huber`)
with calibrated uncertainty-scaled split conformal intervals (`90%` and `95%`),
rolling degradation trajectories, risk-aware urgency stratification, and
causal C-MAPSS sensor-to-subsystem degradation attribution.

IMPORTANT:
- Ground-truth test RUL (`RUL_FD001.txt`) is NEVER loaded or accessed inside
  inference, risk stratification, or sensor attribution.
- Risk bands are research-prototype decision-support tiers, NOT certified FAA
  airworthiness limits or Aircraft Maintenance Manual (AMM) thresholds.
"""

from dataclasses import asdict, dataclass, field
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_TCN_OPT = os.path.join(_PROJ, "tcn_optimized")
if _TCN_OPT not in sys.path:
    sys.path.insert(0, _TCN_OPT)

from tcn_core import (
    ALL_RAW_FEATURES,
    DATA_DIR,
    DEVICE,
    RAW_COLUMNS,
    RUL_CAP,
    SUBSET,
    EngineRULTCN,
    apply_causal_features,
    build_window_at_cycle,
    compute_metrics,
    mc_dropout_predict,
)

# ── Exact C-MAPSS Sensor Metadata (Table II.2, Remadna 2022-2023 / NASA) ──────

CMAPSS_SENSOR_CATALOG: Dict[str, Dict[str, str]] = {
    "sensor_1":  {"symbol": "T2",      "description": "Total temperature at fan inlet",         "unit": "°R",      "subsystem": "Fan / Inlet"},
    "sensor_2":  {"symbol": "T24",     "description": "Total temperature at LPC outlet",        "unit": "°R",      "subsystem": "Low-Pressure Compressor (LPC)"},
    "sensor_3":  {"symbol": "T30",     "description": "Total temperature at HPC outlet",        "unit": "°R",      "subsystem": "High-Pressure Compressor (HPC)"},
    "sensor_4":  {"symbol": "T50",     "description": "Total temperature at LPT outlet (EGT)",  "unit": "°R",      "subsystem": "Low-Pressure Turbine (LPT) / Exhaust"},
    "sensor_5":  {"symbol": "P2",      "description": "Pressure at fan inlet",                  "unit": "psia",    "subsystem": "Fan / Inlet"},
    "sensor_6":  {"symbol": "P15",     "description": "Total pressure in bypass-duct",          "unit": "psia",    "subsystem": "Fan / Bypass Duct"},
    "sensor_7":  {"symbol": "P30",     "description": "Total pressure at HPC outlet",           "unit": "psia",    "subsystem": "High-Pressure Compressor (HPC)"},
    "sensor_8":  {"symbol": "Nf",      "description": "Physical fan speed",                     "unit": "rpm",     "subsystem": "Fan / Low-Pressure Spool"},
    "sensor_9":  {"symbol": "Nc",      "description": "Physical core speed",                    "unit": "rpm",     "subsystem": "Core / High-Pressure Spool"},
    "sensor_10": {"symbol": "epr",     "description": "Engine pressure ratio (P50/P2)",         "unit": "-",       "subsystem": "Overall Gas Path / Thrust"},
    "sensor_11": {"symbol": "Ps30",    "description": "Static pressure at HPC outlet",          "unit": "psia",    "subsystem": "High-Pressure Compressor (HPC)"},
    "sensor_12": {"symbol": "phi",     "description": "Ratio of fuel flow to Ps30",             "unit": "pps/psi", "subsystem": "Fuel / Combustion System"},
    "sensor_13": {"symbol": "NRf",     "description": "Corrected fan speed",                    "unit": "rpm",     "subsystem": "Fan / Low-Pressure Spool"},
    "sensor_14": {"symbol": "NRc",     "description": "Corrected core speed",                   "unit": "rpm",     "subsystem": "Core / High-Pressure Spool"},
    "sensor_15": {"symbol": "BPR",     "description": "Bypass ratio",                           "unit": "-",       "subsystem": "Fan / Bypass Duct"},
    "sensor_16": {"symbol": "farB",    "description": "Burner fuel-air ratio",                  "unit": "-",       "subsystem": "Fuel / Combustion System"},
    "sensor_17": {"symbol": "htBleed", "description": "Bleed enthalpy",                         "unit": "-",       "subsystem": "Compressor Bleed Air System"},
    "sensor_18": {"symbol": "Nf_dmd",  "description": "Demanded fan speed",                     "unit": "rpm",     "subsystem": "Engine Control"},
    "sensor_19": {"symbol": "PCNfR_d", "description": "Demanded corrected fan speed",           "unit": "rpm",     "subsystem": "Engine Control"},
    "sensor_20": {"symbol": "W31",     "description": "HPT coolant bleed airflow",              "unit": "lbm/s",   "subsystem": "High-Pressure Turbine (HPT) Cooling"},
    "sensor_21": {"symbol": "W32",     "description": "LPT coolant bleed airflow",              "unit": "lbm/s",   "subsystem": "Low-Pressure Turbine (LPT) Cooling"},
}

# Diagnostic sensors actually active in FD001 (excluding operational settings)
FD001_ACTIVE_SENSORS: List[str] = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_6", "sensor_7",
    "sensor_8", "sensor_9", "sensor_11", "sensor_12", "sensor_13",
    "sensor_14", "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]


@dataclass
class SensorDriftFinding:
    sensor: str
    symbol: str
    description: str
    unit: str
    subsystem: str
    initial_mean: float
    recent_mean: float
    delta: float
    z_drift: float
    direction: str  # "increasing" | "decreasing" | "stable"
    severity: str   # "SEVERE" | "ELEVATED" | "MILD" | "NOMINAL"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TCNDiagnosticPrediction:
    engine_id: int
    observed_cycles: int
    max_available_cycles: int
    model_name: str
    pred_rul_cycles: float
    pred_rul_capped: float
    pred_tcn40: float
    pred_tcn60: float
    member_disagreement: float
    mc_std: float
    conformal_90_low: float
    conformal_90_high: float
    conformal_95_low: float
    conformal_95_high: float
    conformal_95_width: float
    risk_level: str          # CRITICAL | HIGH | MODERATE | LOW
    risk_rationale: str
    high_uncertainty_warning: bool
    uncertainty_note: str
    degradation_slope_per_cycle: Optional[float]
    top_drifting_sensors: List[Dict[str, Any]] = field(default_factory=list)
    affected_subsystems: List[str] = field(default_factory=list)
    trajectory: List[Dict[str, float]] = field(default_factory=list)
    attention_peak_cycles: List[int] = field(default_factory=list)
    latency_ms: float = 0.0
    dataset_source: str = "NASA C-MAPSS test_FD001"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def classify_risk(
    pred_rul: float,
    conf_95_low: float,
    conf_95_width: float,
) -> Tuple[str, str, bool, str]:
    """
    Conservative risk-aware stratification using BOTH point RUL and the lower
    95% conformal bound (addressing Phase 3 severe-overprediction risk).
    Research-prototype heuristic bands — NOT certified FAA limits.
    """
    if pred_rul < 20.0 or conf_95_low <= 5.0:
        level = "CRITICAL"
        rationale = (
            f"Point RUL={pred_rul:.1f} cycles and conservative 95% lower bound="
            f"{conf_95_low:.1f} cycles indicate near-failure regime."
        )
    elif pred_rul < 40.0 or conf_95_low < 20.0:
        level = "HIGH"
        rationale = (
            f"Point RUL={pred_rul:.1f} cycles with 95% lower bound={conf_95_low:.1f} "
            f"cycles warrants prioritized borescope/trend inspection planning."
        )
    elif pred_rul < 75.0 or conf_95_low < 45.0:
        level = "MODERATE"
        rationale = (
            f"Point RUL={pred_rul:.1f} cycles (95% CI [{conf_95_low:.1f}, ...]) "
            f"indicates progressing degradation; monitor sensor drift trends."
        )
    else:
        level = "LOW"
        rationale = (
            f"Point RUL={pred_rul:.1f} cycles and 95% lower bound={conf_95_low:.1f} "
            f"cycles indicate healthy/early-life operating regime."
        )

    high_unc = (conf_95_width > 45.0) or (60.0 <= pred_rul <= 89.0)
    if 60.0 <= pred_rul <= 89.0:
        unc_note = (
            f"Mid-life high-uncertainty zone (60–89 cycles; 95% CI width={conf_95_width:.1f} cycles). "
            "Phase 3 FD001 error analysis found elevated overprediction risk here; "
            "rely conservatively on the lower 95% conformal bound and ongoing trend checks."
        )
    elif conf_95_width > 45.0:
        unc_note = (
            f"Wide 95% conformal interval ({conf_95_width:.1f} cycles); treat point RUL "
            "cautiously alongside the conservative lower bound."
        )
    else:
        unc_note = (
            f"95% conformal interval width is {conf_95_width:.1f} cycles "
            "(calibrated on 20 independent FD001 engines under exchangeability; "
            "not a deterministic flight-safety guarantee)."
        )
    return level, rationale, high_unc, unc_note


class TCNEnsemblePredictor:
    """
    Production inference wrapper for the retained Phase 2 Multi-Window TCN
    Ensemble (`Existing_Ensemble`: TCN-40 [0.3458] + TCN-60 [0.6542]).
    """

    def __init__(
        self,
        models_dir: Optional[str] = None,
        config_path: Optional[str] = None,
        conformal_path: Optional[str] = None,
        data_dir: Optional[str] = None,
        device: Optional[torch.device] = None,
    ):
        self.models_dir = models_dir or os.path.join(_TCN_OPT, "models")
        self.config_path = config_path or os.path.join(_TCN_OPT, "best_tcn_v2_config.json")
        self.conformal_path = conformal_path or os.path.join(_TCN_OPT, "tcn_conformal_calibration_results.json")
        self.data_dir = data_dir or DATA_DIR
        # Use CPU by default for 69K-param inference: ~1-3 ms latency and avoids
        # macOS MPS + FAISS/OpenMP thread-pool conflicts in unified TCN-RAG processes.
        self.device = device or torch.device("cpu")

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        with open(self.conformal_path, "r", encoding="utf-8") as f:
            self.conformal_cfg = json.load(f)

        self.base_cols: List[str] = list(self.cfg["base_cols"])
        self.feature_cols: List[str] = list(self.cfg["feature_cols"])
        self.feature_mode: str = self.cfg.get("feature_mode", "ema_10")
        self.hidden_size: int = int(self.cfg["hidden_size"])
        self.kernel_size: int = int(self.cfg["kernel_size"])
        self.dropout: float = float(self.cfg["dropout"])

        # Retained Phase 2/3 primary ensemble weights
        self.weights: Dict[int, float] = {40: 0.3458, 60: 0.6542}
        self.q_scaled_90: float = float(
            self.conformal_cfg["methods"]["scaled_conformal_90"]["quantile"]
        )
        self.q_scaled_95: float = float(
            self.conformal_cfg["methods"]["scaled_conformal_95"]["quantile"]
        )

        # Load TCN-40 and TCN-60 checkpoints + scalers
        self.models: Dict[int, EngineRULTCN] = {}
        self.scalers: Dict[int, Any] = {}
        for w, nl in [(40, 4), (60, 5)]:
            m = EngineRULTCN(
                input_size=len(self.feature_cols),
                hidden_size=self.hidden_size,
                num_layers=nl,
                kernel_size=self.kernel_size,
                dropout=self.dropout,
            ).to(self.device)
            ckpt_path = os.path.join(self.models_dir, f"tcn_w{w}.pth")
            sd = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            m.load_state_dict(sd)
            m.eval()
            self.models[w] = m
            self.scalers[w] = joblib.load(os.path.join(self.models_dir, f"scaler_w{w}.pkl"))

        # Healthy sensor normalization scale extracted directly from scaler_w60
        # (StandardScaler.scale_ on training FD001 sensors) — no test leakage.
        self._sensor_scale: Dict[str, float] = {}
        sc60 = self.scalers[60]
        for idx, col in enumerate(self.feature_cols):
            if col in FD001_ACTIVE_SENSORS:
                self._sensor_scale[col] = max(float(sc60.scale_[idx]), 1e-6)

        # Lazy-loaded FD001 test telemetry dataframe (NEVER loads RUL_FD001.txt)
        self._df_test_fd001: Optional[pd.DataFrame] = None
        self._fleet_cache: Optional[List[Dict[str, Any]]] = None

    @property
    def df_test_fd001(self) -> pd.DataFrame:
        if self._df_test_fd001 is None:
            test_path = os.path.join(self.data_dir, f"test_{SUBSET}.txt")
            self._df_test_fd001 = pd.read_csv(
                test_path,
                sep=r"\s+",
                header=None,
                names=RAW_COLUMNS,
                usecols=range(26),
            )
        return self._df_test_fd001

    def list_fd001_engine_ids(self) -> List[int]:
        return sorted(int(x) for x in self.df_test_fd001["engine_id"].unique().tolist())

    def _prepare_engine_features(self, df_engine: pd.DataFrame, window_size: int) -> np.ndarray:
        sub = df_engine.sort_values("cycle").reset_index(drop=True)
        df_fe, _ = apply_causal_features(sub, self.base_cols, feature_mode=self.feature_mode)
        scaled = self.scalers[window_size].transform(df_fe[self.feature_cols]).astype(np.float32)
        return scaled

    def analyze_sensor_drift(self, df_engine: pd.DataFrame, top_n: int = 5) -> Tuple[List[SensorDriftFinding], List[str]]:
        """
        Strictly causal per-engine sensor drift analysis comparing the most recent
        window (up to last 10 cycles) against the engine's own initial healthy
        baseline (first 10 cycles), normalized by the training-set sensor std.
        """
        sub = df_engine.sort_values("cycle").reset_index(drop=True)
        n = len(sub)
        init_k = min(10, max(3, n // 4))
        rec_k = min(10, max(3, n // 4))
        df_init = sub.iloc[:init_k]
        df_rec = sub.iloc[-rec_k:]

        findings: List[SensorDriftFinding] = []
        for s in FD001_ACTIVE_SENSORS:
            if s not in sub.columns:
                continue
            m0 = float(df_init[s].mean())
            m1 = float(df_rec[s].mean())
            delta = m1 - m0
            scale = self._sensor_scale.get(s, 1.0)
            z = delta / scale
            abs_z = abs(z)
            if abs_z >= 2.0:
                sev = "SEVERE"
            elif abs_z >= 1.2:
                sev = "ELEVATED"
            elif abs_z >= 0.6:
                sev = "MILD"
            else:
                sev = "NOMINAL"

            if z > 0.25:
                direction = "increasing"
            elif z < -0.25:
                direction = "decreasing"
            else:
                direction = "stable"

            meta = CMAPSS_SENSOR_CATALOG[s]
            findings.append(
                SensorDriftFinding(
                    sensor=s,
                    symbol=meta["symbol"],
                    description=meta["description"],
                    unit=meta["unit"],
                    subsystem=meta["subsystem"],
                    initial_mean=round(m0, 4),
                    recent_mean=round(m1, 4),
                    delta=round(delta, 4),
                    z_drift=round(z, 3),
                    direction=direction,
                    severity=sev,
                )
            )

        findings.sort(key=lambda f: abs(f.z_drift), reverse=True)
        top = findings[:top_n]

        # Unique affected subsystems from drifting sensors (severity != NOMINAL)
        subsystems: List[str] = []
        for f in findings:
            if f.severity in ("SEVERE", "ELEVATED", "MILD") and f.subsystem not in subsystems:
                subsystems.append(f.subsystem)
        if not subsystems and top:
            subsystems = [top[0].subsystem]
        return top, subsystems[:4]

    def _compute_trajectory(
        self,
        feats_40: np.ndarray,
        feats_60: np.ndarray,
        cycles: np.ndarray,
        stride: int = 1,
    ) -> Tuple[List[Dict[str, float]], Optional[float]]:
        """Fast batched rolling ensemble RUL trajectory across engine cycles."""
        n = len(cycles)
        if n == 0:
            return [], None

        # Start trajectory at cycle >= 30 (min_cycle seen in training/calibration) so
        # untrained early cycles (1..29) are not reported as reliable TCN predictions.
        min_supported = 30
        start_idx = min(n - 1, min_supported - 1)
        indices = list(range(start_idx, n, max(1, stride)))
        if not indices or indices[-1] != n - 1:
            indices.append(n - 1)

        X40 = np.asarray([build_window_at_cycle(feats_40, i + 1, 40) for i in indices], dtype=np.float32)
        X60 = np.asarray([build_window_at_cycle(feats_60, i + 1, 60) for i in indices], dtype=np.float32)

        with torch.no_grad():
            p40 = self.models[40](torch.tensor(X40, dtype=torch.float32, device=self.device))[0].squeeze(-1).cpu().numpy()
            p60 = self.models[60](torch.tensor(X60, dtype=torch.float32, device=self.device))[0].squeeze(-1).cpu().numpy()

        p40 = np.clip(p40, 0.0, None)
        p60 = np.clip(p60, 0.0, None)
        p_ens = self.weights[40] * p40 + self.weights[60] * p60

        traj = [
            {
                "cycle": int(cycles[idx]),
                "history_cycles": int(idx + 1),
                "pred_rul": round(float(p_ens[j]), 2),
                "pred_rul_capped": round(float(min(p_ens[j], RUL_CAP)), 2),
                "window_status": (
                    "insufficient_history"
                    if (idx + 1) < min_supported
                    else ("trained_prepadded" if (idx + 1) < 60 else "full_window")
                ),
                "supported": bool((idx + 1) >= min_supported),
            }
            for j, idx in enumerate(indices)
        ]

        # Recent degradation slope over the last ~20 cycles
        slope: Optional[float] = None
        if len(traj) >= 4:
            recent = traj[-min(15, len(traj)):]
            x = np.array([pt["cycle"] for pt in recent], dtype=np.float64)
            y = np.array([pt["pred_rul"] for pt in recent], dtype=np.float64)
            denom = float(np.sum((x - x.mean()) ** 2))
            if denom > 0:
                slope = round(float(np.sum((x - x.mean()) * (y - y.mean())) / denom), 4)
        return traj, slope

    def predict_dataframe(
        self,
        df_engine: pd.DataFrame,
        engine_id: Optional[int] = None,
        max_cycle: Optional[int] = None,
        mc_samples: int = 50,
        include_trajectory: bool = True,
        dataset_source: str = "Custom Telemetry",
    ) -> TCNDiagnosticPrediction:
        """
        Run live Multi-Window TCN Ensemble inference + conformal uncertainty +
        causal sensor drift analysis on a single engine's telemetry DataFrame.
        """
        t0 = time.perf_counter()
        sub = df_engine.copy()
        if "engine_id" not in sub.columns:
            sub["engine_id"] = int(engine_id or 1)
        if engine_id is not None:
            sub = sub[sub["engine_id"] == int(engine_id)].copy()
        if sub.empty:
            raise ValueError(f"No telemetry rows found for engine_id={engine_id}.")

        sub = sub.sort_values("cycle").reset_index(drop=True)
        eid = int(sub["engine_id"].iloc[0])
        max_avail = int(sub["cycle"].max())
        if max_cycle is not None:
            sub = sub[sub["cycle"] <= int(max_cycle)].reset_index(drop=True)
            if sub.empty:
                raise ValueError(f"No rows with cycle <= {max_cycle} for engine_id={eid}.")

        observed_cycles = len(sub)
        cycles_arr = sub["cycle"].values

        feats_40 = self._prepare_engine_features(sub, 40)
        feats_60 = self._prepare_engine_features(sub, 60)

        x40_np = build_window_at_cycle(feats_40, observed_cycles, 40)[None, :, :]
        x60_np = build_window_at_cycle(feats_60, observed_cycles, 60)[None, :, :]
        x40_t = torch.tensor(x40_np, dtype=torch.float32, device=self.device)
        x60_t = torch.tensor(x60_np, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            p40_t, _ = self.models[40](x40_t)
            p60_t, attn60 = self.models[60](x60_t)

        pred_40 = float(np.clip(p40_t.item(), 0.0, None))
        pred_60 = float(np.clip(p60_t.item(), 0.0, None))
        pred_ens = self.weights[40] * pred_40 + self.weights[60] * pred_60
        pred_capped = float(np.clip(pred_ens, 0.0, float(RUL_CAP)))

        # MC Dropout uncertainty (matches run_phase9_10_final.py exact formula)
        mc40 = mc_dropout_predict(self.models[40], x40_t, n_samples=mc_samples, seed=42)
        mc60 = mc_dropout_predict(self.models[60], x60_t, n_samples=mc_samples, seed=42)
        ens_std = float(
            np.sqrt(
                (self.weights[40] * float(mc40["std"][0])) ** 2
                + (self.weights[60] * float(mc60["std"][0])) ** 2
            )
        )

        # Calibrated uncertainty-scaled split conformal intervals
        half_90 = self.q_scaled_90 * max(ens_std, 1.0)
        half_95 = self.q_scaled_95 * max(ens_std, 1.0)
        c90_lo = float(np.clip(pred_ens - half_90, 0.0, float(RUL_CAP)))
        c90_hi = float(np.clip(pred_ens + half_90, 0.0, float(RUL_CAP)))
        c95_lo = float(np.clip(pred_ens - half_95, 0.0, float(RUL_CAP)))
        c95_hi = float(np.clip(pred_ens + half_95, 0.0, float(RUL_CAP)))
        c95_width = max(0.0, c95_hi - c95_lo)

        # Top attention focus cycles from TCN-60
        attn_w = attn60[0].cpu().numpy()
        top_pos = np.argsort(attn_w)[-3:][::-1]
        # Map window positions back to cycle numbers
        if observed_cycles >= 60:
            win_cycles = cycles_arr[-60:]
        else:
            pad_c = np.repeat(cycles_arr[0], 60 - observed_cycles)
            win_cycles = np.concatenate([pad_c, cycles_arr])
        attn_peak_cycles = sorted(set(int(win_cycles[int(p)]) for p in top_pos))

        # Sensor drift & subsystem attribution
        top_sensors, affected_subsystems = self.analyze_sensor_drift(sub, top_n=5)

        # Trajectory (stride chosen so UI chart gets <= 60 crisp points)
        traj: List[Dict[str, float]] = []
        slope: Optional[float] = None
        if include_trajectory:
            stride = max(1, observed_cycles // 50)
            traj, slope = self._compute_trajectory(feats_40, feats_60, cycles_arr, stride=stride)

        risk_level, risk_rationale, high_unc, unc_note = classify_risk(
            pred_rul=pred_ens,
            conf_95_low=c95_lo,
            conf_95_width=c95_width,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return TCNDiagnosticPrediction(
            engine_id=eid,
            observed_cycles=observed_cycles,
            max_available_cycles=max_avail,
            model_name="Existing_Ensemble (TCN-40 [0.3458] + TCN-60 [0.6542], ema_10)",
            pred_rul_cycles=round(pred_ens, 2),
            pred_rul_capped=round(pred_capped, 2),
            pred_tcn40=round(pred_40, 2),
            pred_tcn60=round(pred_60, 2),
            member_disagreement=round(abs(pred_60 - pred_40), 2),
            mc_std=round(ens_std, 3),
            conformal_90_low=round(c90_lo, 2),
            conformal_90_high=round(c90_hi, 2),
            conformal_95_low=round(c95_lo, 2),
            conformal_95_high=round(c95_hi, 2),
            conformal_95_width=round(c95_width, 2),
            risk_level=risk_level,
            risk_rationale=risk_rationale,
            high_uncertainty_warning=high_unc,
            uncertainty_note=unc_note,
            degradation_slope_per_cycle=slope,
            top_drifting_sensors=[s.to_dict() for s in top_sensors],
            affected_subsystems=affected_subsystems,
            trajectory=traj,
            attention_peak_cycles=attn_peak_cycles,
            latency_ms=latency_ms,
            dataset_source=dataset_source,
        )

    def predict_fd001_engine(
        self,
        engine_id: int,
        max_cycle: Optional[int] = None,
        mc_samples: int = 50,
        include_trajectory: bool = True,
    ) -> TCNDiagnosticPrediction:
        sub = self.df_test_fd001[self.df_test_fd001["engine_id"] == int(engine_id)]
        if sub.empty:
            valid = self.list_fd001_engine_ids()
            raise ValueError(f"Engine {engine_id} not found in test_FD001 (valid: {valid[0]}..{valid[-1]}).")
        return self.predict_dataframe(
            sub,
            engine_id=engine_id,
            max_cycle=max_cycle,
            mc_samples=mc_samples,
            include_trajectory=include_trajectory,
            dataset_source=f"NASA C-MAPSS test_FD001 (Engine #{engine_id})",
        )

    def get_fd001_fleet_summary(self, force_refresh: bool = False) -> Dict[str, Any]:
        """
        Batched inference across all 100 test_FD001 engines for the fleet dashboard.
        Cached after first call (~0.4s total on MPS/CPU).
        """
        if self._fleet_cache is not None and not force_refresh:
            rows = self._fleet_cache
        else:
            t0 = time.perf_counter()
            df = self.df_test_fd001
            eids = self.list_fd001_engine_ids()

            # Vectorized feature prep across all 100 engines at once
            df_fe, _ = apply_causal_features(df.copy(), self.base_cols, feature_mode=self.feature_mode)
            df_40 = df_fe.copy()
            df_60 = df_fe.copy()
            df_40[self.feature_cols] = self.scalers[40].transform(df_40[self.feature_cols]).astype(np.float32)
            df_60[self.feature_cols] = self.scalers[60].transform(df_60[self.feature_cols]).astype(np.float32)

            X40_list, X60_list, cyc_counts = [], [], []
            for eid in eids:
                g40 = df_40[df_40["engine_id"] == eid].sort_values("cycle")[self.feature_cols].values.astype(np.float32)
                g60 = df_60[df_60["engine_id"] == eid].sort_values("cycle")[self.feature_cols].values.astype(np.float32)
                X40_list.append(build_window_at_cycle(g40, len(g40), 40))
                X60_list.append(build_window_at_cycle(g60, len(g60), 60))
                cyc_counts.append(len(g40))

            X40_t = torch.tensor(np.asarray(X40_list, dtype=np.float32), device=self.device)
            X60_t = torch.tensor(np.asarray(X60_list, dtype=np.float32), device=self.device)

            with torch.no_grad():
                p40 = np.clip(self.models[40](X40_t)[0].squeeze(-1).cpu().numpy(), 0.0, None)
                p60 = np.clip(self.models[60](X60_t)[0].squeeze(-1).cpu().numpy(), 0.0, None)
            p_ens = self.weights[40] * p40 + self.weights[60] * p60

            mc40 = mc_dropout_predict(self.models[40], X40_t, n_samples=50, seed=42)["std"]
            mc60 = mc_dropout_predict(self.models[60], X60_t, n_samples=50, seed=42)["std"]
            ens_std = np.sqrt((self.weights[40] * mc40) ** 2 + (self.weights[60] * mc60) ** 2)

            half_95 = self.q_scaled_95 * np.maximum(ens_std, 1.0)
            lo_95 = np.clip(p_ens - half_95, 0.0, float(RUL_CAP))
            hi_95 = np.clip(p_ens + half_95, 0.0, float(RUL_CAP))

            rows = []
            for i, eid in enumerate(eids):
                w95 = float(max(0.0, hi_95[i] - lo_95[i]))
                risk, _, high_unc, _ = classify_risk(float(p_ens[i]), float(lo_95[i]), w95)
                rows.append({
                    "engine_id": eid,
                    "observed_cycles": int(cyc_counts[i]),
                    "pred_rul_cycles": round(float(p_ens[i]), 2),
                    "conformal_95_low": round(float(lo_95[i]), 2),
                    "conformal_95_high": round(float(hi_95[i]), 2),
                    "mc_std": round(float(ens_std[i]), 3),
                    "risk_level": risk,
                    "high_uncertainty_warning": high_unc,
                })
            # Sort most urgent first (lowest conservative 95% lower bound, then pred RUL)
            rows.sort(key=lambda r: (r["conformal_95_low"], r["pred_rul_cycles"]))
            self._fleet_cache = rows

        counts = {"CRITICAL": 0, "HIGH": 0, "MODERATE": 0, "LOW": 0}
        for r in rows:
            counts[r["risk_level"]] += 1

        return {
            "dataset": "NASA C-MAPSS test_FD001",
            "model_name": "Existing_Ensemble (TCN-40 [0.3458] + TCN-60 [0.6542], ema_10)",
            "total_engines": len(rows),
            "risk_counts": counts,
            "engines": rows,
        }


# ══════════════════════════════════════════════════════════════════════════════
# Terminal TUI & CLI Table Display (strictly CLI-only; never used in RAG/API)
# ══════════════════════════════════════════════════════════════════════════════

_TUI_RUL_CRIT = 30.0
_TUI_RUL_WARN = 80.0


def _load_fd001_true_rul_for_cli(data_dir: str) -> Optional[np.ndarray]:
    """
    Load held-out RUL_FD001.txt (capped at RUL_CAP=125) ONLY for terminal
    comparison display. Never called by TCNEnsemblePredictor inference or RAG.
    """
    rul_path = os.path.join(data_dir, f"RUL_{SUBSET}.txt")
    if not os.path.exists(rul_path):
        return None
    vals = np.loadtxt(rul_path, dtype=np.float64).reshape(-1)
    return np.clip(vals, 0.0, float(RUL_CAP))


def _tui_health_bar(v: float, cap: float = float(RUL_CAP), width: int = 18) -> str:
    pct = min(1.0, max(0.0, float(v) / cap))
    n = int(pct * width)
    return "█" * n + "░" * (width - n)


def _tui_err_str(pred: float, true: float) -> str:
    e = float(pred) - float(true)
    return f"{'+' if e >= 0 else ''}{e:.1f}"


def _tui_status_label(v: float) -> str:
    if v <= _TUI_RUL_CRIT:
        return "CRITICAL"
    if v <= _TUI_RUL_WARN:
        return "WARNING "
    return "HEALTHY "


def _collect_cli_engine_rows(
    predictor: TCNEnsemblePredictor,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, float]]]:
    """
    Combine live optimized TCN ensemble predictions with held-out true RUL
    for terminal inspection (without mutating predictor._fleet_cache).
    """
    fleet = predictor.get_fd001_fleet_summary()
    trues = _load_fd001_true_rul_for_cli(predictor.data_dir)
    rows: List[Dict[str, Any]] = []
    for r in fleet["engines"]:
        eid = int(r["engine_id"])
        item = dict(r)
        if trues is not None and 1 <= eid <= len(trues):
            t_val = float(trues[eid - 1])
            item["true_rul"] = round(t_val, 1)
            item["error"] = round(float(r["pred_rul_cycles"]) - t_val, 2)
        else:
            item["true_rul"] = None
            item["error"] = None
        rows.append(item)

    rows.sort(key=lambda x: x["engine_id"])

    metrics: Optional[Dict[str, float]] = None
    if trues is not None and len(rows) == len(trues):
        y_pred = np.array([r["pred_rul_cycles"] for r in rows], dtype=np.float64)
        y_true = np.array([r["true_rul"] for r in rows], dtype=np.float64)
        metrics = compute_metrics(y_true, y_pred)
    return rows, metrics


def print_rul_table(
    predictor: Optional[TCNEnsemblePredictor] = None,
    sort_by: str = "id",
    engine_id: Optional[int] = None,
) -> None:
    """
    Print a tui.py-style True RUL vs Pred RUL table (or single-engine detail)
    directly to stdout — used with --table / --engine or non-TTY terminals.
    """
    pred = predictor or TCNEnsemblePredictor()
    rows, metrics = _collect_cli_engine_rows(pred)

    if engine_id is not None:
        match = next((r for r in rows if r["engine_id"] == int(engine_id)), None)
        if match is None:
            print(f"ERROR: Engine {engine_id} not found in test_{SUBSET}.")
            return
        diag = pred.predict_fd001_engine(int(engine_id), include_trajectory=False)
        t_rul = match["true_rul"]
        p_rul = diag.pred_rul_cycles
        bar = _tui_health_bar(p_rul, width=22)
        print("=" * 88)
        print(f"  AERO ENGINE #{diag.engine_id:>3}  —  OPTIMIZED TCN ENSEMBLE DETAIL  (C-MAPSS {SUBSET})")
        print("=" * 88)
        print(f"  Model      : {diag.model_name}")
        print(f"  Cycles     : {diag.observed_cycles}")
        print(f"  PREDICTED  : {p_rul:6.1f} cycles  [{bar}]  ({diag.risk_level})")
        print(f"  95% CI     : [{diag.conformal_95_low:5.1f}, {diag.conformal_95_high:5.1f}] cycles  "
              f"(TCN-40={diag.pred_tcn40:.1f}, TCN-60={diag.pred_tcn60:.1f})")
        if t_rul is not None:
            print(f"  TRUE RUL   : {t_rul:6.1f} cycles    Error: {_tui_err_str(p_rul, t_rul)} cycles")
        print("-" * 88)
        if diag.top_drifting_sensors:
            print("  Top Drifting Sensors:")
            for s in diag.top_drifting_sensors[:5]:
                print(f"    {s['sensor']:>9} ({s['symbol']:<7}) | {s['direction']:<10} | "
                      f"z={s['z_drift']:+5.2f} [{s['severity']:<8}] | {s['subsystem']}")
        print("=" * 88)
        return

    if sort_by == "risk":
        rows = sorted(rows, key=lambda r: (r["conformal_95_low"], r["pred_rul_cycles"]))
    else:
        rows = sorted(rows, key=lambda r: r["engine_id"])

    has_true = any(r["true_rul"] is not None for r in rows)
    print("=" * 98)
    print(f"  AERO ENGINE  —  OPTIMIZED TCN ENSEMBLE RUL PREDICTIONS  (C-MAPSS {SUBSET})")
    print("  Model: Existing_Ensemble (TCN-40 [0.3458] + TCN-60 [0.6542], ema_10)")
    if metrics:
        print(
            f"  Test Capped Metrics: RMSE={metrics['rmse']:.4f} | MAE={metrics['mae']:.4f} | "
            f"R2={metrics['r2']:.4f} | NASA={metrics['nasa_score']:.2f} | "
            f"NF_RMSE={metrics['near_failure_rmse']:.4f}"
        )
    print("=" * 98)
    if has_true:
        print(
            f"  {'ID':>4}  {'Cycles':>6}  {'True RUL':>8}  {'Pred RUL':>8}  "
            f"{'Error':>7}  {'95% CI':>13}  {'Health (Predicted)':18}  Status"
        )
    else:
        print(
            f"  {'ID':>4}  {'Cycles':>6}  {'Pred RUL':>8}  "
            f"{'95% CI':>13}  {'Health (Predicted)':18}  Status"
        )
    print("-" * 98)
    for r in rows:
        p = float(r["pred_rul_cycles"])
        ci = f"[{r['conformal_95_low']:5.1f},{r['conformal_95_high']:5.1f}]"
        bar = _tui_health_bar(p, width=18)
        st = _tui_status_label(p)
        if has_true and r["true_rul"] is not None:
            t = float(r["true_rul"])
            e_s = _tui_err_str(p, t)
            print(
                f"  {r['engine_id']:>4}  {r['observed_cycles']:>6}  {t:>8.1f}  "
                f"{p:>8.1f}  {e_s:>7}  {ci:>13}  {bar:18}  {st}"
            )
        else:
            print(
                f"  {r['engine_id']:>4}  {r['observed_cycles']:>6}  "
                f"{p:>8.1f}  {ci:>13}  {bar:18}  {st}"
            )
    print("=" * 98)


def launch_terminal_tui(
    predictor: Optional[TCNEnsemblePredictor] = None,
    initial_sort: str = "id",
) -> None:
    """
    Interactive curses TUI integrated directly into tcn_predictor.py
    (modelled on tui.py, upgraded for the optimized Multi-Window TCN Ensemble).

    Controls:
        Up/Down / PgUp/PgDn  Navigate engine list / scroll sensor rows
        Left/Right           Scroll sensor columns (detail view)
        Type digits + Enter  Quick-jump to engine ID
        Enter                Open engine detail view
        s                    Toggle sort (Engine ID vs Risk urgency)
        r / Backspace        Return to engine list
        q / Esc / Ctrl+C     Quit
    """
    import curses

    C_HEADER = 1
    C_TITLE = 2
    C_GOOD = 3
    C_WARN = 4
    C_CRIT = 5
    C_NORM = 6
    C_SELECTED = 7
    C_KEY = 8

    def safe_addstr(win, y: int, x: int, text: str, attr: int = 0) -> None:
        h, w = win.getmaxyx()
        if y < 0 or y >= h or x >= w:
            return
        if x < 0:
            text = text[-x:]
            x = 0
        max_len = w - x - 1
        if max_len <= 0:
            return
        try:
            win.addstr(y, x, text[:max_len], attr)
        except curses.error:
            pass

    def rul_color(v: float) -> int:
        if v <= _TUI_RUL_CRIT:
            return C_CRIT
        if v <= _TUI_RUL_WARN:
            return C_WARN
        return C_GOOD

    def err_color(pred_v: float, true_v: float) -> int:
        e = abs(pred_v - true_v)
        if e <= 10.0:
            return C_GOOD
        if e <= 25.0:
            return C_WARN
        return C_CRIT

    def draw_loading(stdscr, msg: str) -> None:
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        safe_addstr(
            stdscr,
            h // 2,
            max(0, (w - len(msg)) // 2),
            msg,
            curses.color_pair(C_TITLE) | curses.A_BOLD,
        )
        stdscr.refresh()

    def draw_list(win, rows, metrics, sel_idx, list_scroll, search_buf, sort_mode):
        win.erase()
        h, w = win.getmaxyx()

        hdr = f"  AERO ENGINE  —  OPTIMIZED TCN ENSEMBLE RUL PREDICTIONS  (C-MAPSS {SUBSET})"
        safe_addstr(win, 0, 0, " " * w, curses.color_pair(C_HEADER) | curses.A_BOLD)
        safe_addstr(
            win,
            0,
            max(0, (w - len(hdr)) // 2),
            hdr,
            curses.color_pair(C_HEADER) | curses.A_BOLD,
        )

        if metrics:
            status_txt = (
                f"  Model: TCN-40 (0.3458) + TCN-60 (0.6542) [ACTIVE]  |  "
                f"RMSE={metrics['rmse']:.2f}  MAE={metrics['mae']:.2f}  "
                f"R2={metrics['r2']:.3f}  NASA={metrics['nasa_score']:.1f}"
            )
        else:
            status_txt = "  Model: TCN-40 (0.3458) + TCN-60 (0.6542) [ACTIVE]  (RUL ground truth file not found)"
        safe_addstr(win, 1, 0, status_txt, curses.color_pair(C_GOOD) | curses.A_BOLD)

        sb_label = "  Engine ID: "
        sort_tag = f"   [Sort: {'Engine ID' if sort_mode == 'id' else 'Risk Urgency'}]"
        safe_addstr(win, 2, 0, sb_label, curses.color_pair(C_KEY) | curses.A_BOLD)
        safe_addstr(win, 2, len(sb_label), (search_buf or "") + "_", curses.color_pair(C_NORM) | curses.A_BOLD)
        safe_addstr(win, 2, len(sb_label) + len(search_buf or "") + 3, sort_tag, curses.color_pair(C_TITLE))

        col_y = 4
        has_true = any(r["true_rul"] is not None for r in rows)
        if has_true:
            hdr_line = (
                f"  {'ID':>4}  {'Cycles':>6}  {'True RUL':>8}  {'Pred RUL':>8}  "
                f"{'Error':>7}  {'95% CI':>13}  {'Health (Predicted)':18}  Status"
            )
        else:
            hdr_line = (
                f"  {'ID':>4}  {'Cycles':>6}  {'Pred RUL':>8}  "
                f"{'95% CI':>13}  {'Health (Predicted)':18}  Status"
            )
        safe_addstr(win, col_y, 0, " " * w, curses.color_pair(C_SELECTED))
        safe_addstr(win, col_y, 0, hdr_line, curses.color_pair(C_SELECTED) | curses.A_BOLD)

        visible = max(1, h - col_y - 3)
        for i, r in enumerate(rows[list_scroll: list_scroll + visible]):
            abs_i = i + list_scroll
            p = float(r["pred_rul_cycles"])
            ci = f"[{r['conformal_95_low']:5.1f},{r['conformal_95_high']:5.1f}]"
            bar = _tui_health_bar(p, width=18)
            st = _tui_status_label(p)
            rc = rul_color(p)

            if has_true and r["true_rul"] is not None:
                t = float(r["true_rul"])
                e_s = _tui_err_str(p, t)
                line = (
                    f"  {r['engine_id']:>4}  {r['observed_cycles']:>6}  {t:>8.1f}  "
                    f"{p:>8.1f}  {e_s:>7}  {ci:>13}  {bar:18}  {st}"
                )
            else:
                line = (
                    f"  {r['engine_id']:>4}  {r['observed_cycles']:>6}  "
                    f"{p:>8.1f}  {ci:>13}  {bar:18}  {st}"
                )

            row_y = col_y + 1 + i
            if abs_i == sel_idx:
                safe_addstr(win, row_y, 0, " " * min(w - 1, len(line) + 2), curses.color_pair(C_SELECTED))
                safe_addstr(win, row_y, 0, line, curses.color_pair(C_SELECTED) | curses.A_BOLD)
            else:
                safe_addstr(win, row_y, 0, line, curses.color_pair(rc))

        footer = "  Up/Down: Navigate  |  Enter: Detail  |  Type digits: Jump  |  s: Sort  |  q: Quit  "
        safe_addstr(win, h - 1, 0, " " * w, curses.color_pair(C_KEY))
        safe_addstr(win, h - 1, 0, footer, curses.color_pair(C_KEY))
        win.refresh()

    def draw_detail(win, row_summary, diag, sensor_df, data_cols, det_scroll, col_off):
        win.erase()
        h, w = win.getmaxyx()

        eid = row_summary["engine_id"]
        t_rul = row_summary["true_rul"]
        p_rul = diag.pred_rul_cycles
        n_cycles = len(sensor_df)

        hdr = f"  ENGINE {eid:>3}  |  Cycles: {n_cycles}  |  Pred RUL: {p_rul:.1f}"
        if t_rul is not None:
            hdr += f"  |  True RUL: {t_rul:.1f}  |  Error: {_tui_err_str(p_rul, t_rul)}"
        hdr += f"  |  95% CI: [{diag.conformal_95_low:.1f}, {diag.conformal_95_high:.1f}]"
        safe_addstr(win, 0, 0, " " * w, curses.color_pair(C_HEADER) | curses.A_BOLD)
        safe_addstr(win, 0, 0, hdr, curses.color_pair(C_HEADER) | curses.A_BOLD)

        bar = _tui_health_bar(p_rul, width=22)
        safe_addstr(
            win,
            1,
            2,
            f"PREDICTED: {p_rul:6.1f} cycles  [{bar}]  "
            f"(TCN-40={diag.pred_tcn40:.1f}, TCN-60={diag.pred_tcn60:.1f}, Risk={diag.risk_level})",
            curses.color_pair(rul_color(p_rul)) | curses.A_BOLD,
        )
        if t_rul is not None:
            safe_addstr(
                win,
                2,
                2,
                f"TRUE RUL : {t_rul:6.1f} cycles    Error: {_tui_err_str(p_rul, t_rul)} cycles    "
                f"95% CI: [{diag.conformal_95_low:.1f}, {diag.conformal_95_high:.1f}]",
                curses.color_pair(err_color(p_rul, t_rul)) | curses.A_BOLD,
            )
        else:
            safe_addstr(
                win,
                2,
                2,
                f"95% CI   : [{diag.conformal_95_low:.1f}, {diag.conformal_95_high:.1f}] cycles    "
                f"(MC std={diag.mc_std:.2f})",
                curses.color_pair(C_TITLE) | curses.A_BOLD,
            )

        col_y = 4
        COL_W = 11
        vis_n = max(1, (w - 10) // COL_W)
        vis_c = data_cols[col_off: col_off + vis_n]

        hdr_row = f"  {'Cycle':>5}  "
        for c in vis_c:
            hdr_row += f"{c[:COL_W - 1]:>{COL_W - 1}} "
        safe_addstr(win, col_y, 0, " " * w, curses.color_pair(C_SELECTED))
        safe_addstr(win, col_y, 0, hdr_row, curses.color_pair(C_SELECTED) | curses.A_BOLD)

        visible_rows = max(1, h - col_y - 3)
        sub = sensor_df.iloc[det_scroll: det_scroll + visible_rows]
        max_c = int(sensor_df["cycle"].max()) if n_cycles else 0
        for i, (_, srow) in enumerate(sub.iterrows()):
            ry = col_y + 1 + i
            cyc = int(srow["cycle"])
            if t_rul is not None:
                c_rul = min(float(RUL_CAP), float(t_rul) + (max_c - cyc))
                rc2 = rul_color(c_rul)
            else:
                c_rul = None
                rc2 = C_NORM

            line = f"  {cyc:>5}  "
            for c in vis_c:
                if c == "true_rul":
                    val = f"{c_rul:.1f}" if c_rul is not None else "-"
                else:
                    val = f"{float(srow[c]):.2f}"
                line += f"{val[:COL_W - 1]:>{COL_W - 1}} "
            safe_addstr(win, ry, 0, line, curses.color_pair(rc2))

        safe_addstr(
            win,
            h - 2,
            2,
            f"  Columns {col_off + 1}-{col_off + len(vis_c)} / {len(data_cols)}   (Left/Right to scroll)",
            curses.color_pair(C_TITLE),
        )
        footer = "  Up/Down: Scroll rows  |  Left/Right: Scroll cols  |  r: List  |  q: Quit  "
        safe_addstr(win, h - 1, 0, " " * w, curses.color_pair(C_KEY))
        safe_addstr(win, h - 1, 0, footer, curses.color_pair(C_KEY))
        win.refresh()

    def _curses_main(stdscr):
        curses.curs_set(0)
        curses.start_color()
        curses.use_default_colors()

        curses.init_pair(C_HEADER, curses.COLOR_WHITE, curses.COLOR_BLUE)
        curses.init_pair(C_TITLE, curses.COLOR_CYAN, -1)
        curses.init_pair(C_GOOD, curses.COLOR_GREEN, -1)
        curses.init_pair(C_WARN, curses.COLOR_YELLOW, -1)
        curses.init_pair(C_CRIT, curses.COLOR_RED, -1)
        curses.init_pair(C_NORM, curses.COLOR_WHITE, -1)
        curses.init_pair(C_SELECTED, curses.COLOR_BLACK, curses.COLOR_CYAN)
        curses.init_pair(C_KEY, curses.COLOR_MAGENTA, -1)

        stdscr.keypad(True)
        stdscr.timeout(100)

        draw_loading(stdscr, "  Loading Optimized TCN Ensemble (TCN-40 + TCN-60) & running FD001 inference...  ")
        pred_obj = predictor or TCNEnsemblePredictor()
        all_rows, metrics = _collect_cli_engine_rows(pred_obj)

        sort_mode = initial_sort if initial_sort in ("id", "risk") else "id"

        def apply_sort(mode: str):
            if mode == "risk":
                return sorted(all_rows, key=lambda r: (r["conformal_95_low"], r["pred_rul_cycles"]))
            return sorted(all_rows, key=lambda r: r["engine_id"])

        rows = apply_sort(sort_mode)
        by_id = {r["engine_id"]: r for r in all_rows}
        diag_cache: Dict[int, TCNDiagnosticPrediction] = {}
        df_cache: Dict[int, pd.DataFrame] = {}

        has_true = any(r["true_rul"] is not None for r in all_rows)
        data_cols = (["true_rul"] if has_true else []) + list(FD001_ACTIVE_SENSORS)

        view = "list"
        sel_idx = 0
        list_scroll = 0
        det_scroll = 0
        det_col_off = 0
        cur_eid: Optional[int] = None
        search_buf = ""

        def open_engine(eid: int):
            nonlocal cur_eid, view, det_scroll, det_col_off, search_buf
            cur_eid = eid
            if eid not in diag_cache:
                draw_loading(stdscr, f"  Computing detailed TCN diagnostics for Engine #{eid}...  ")
                diag_cache[eid] = pred_obj.predict_fd001_engine(eid, include_trajectory=False)
                df_cache[eid] = (
                    pred_obj.df_test_fd001[pred_obj.df_test_fd001["engine_id"] == eid]
                    .sort_values("cycle")
                    .reset_index(drop=True)
                )
            view = "detail"
            det_scroll = 0
            det_col_off = 0
            search_buf = ""

        while True:
            h, w = stdscr.getmaxyx()
            if view == "list":
                draw_list(stdscr, rows, metrics, sel_idx, list_scroll, search_buf, sort_mode)
            else:
                assert cur_eid is not None
                draw_detail(
                    stdscr,
                    by_id[cur_eid],
                    diag_cache[cur_eid],
                    df_cache[cur_eid],
                    data_cols,
                    det_scroll,
                    det_col_off,
                )

            key = stdscr.getch()
            if key == -1:
                continue
            if key in (ord("q"), ord("Q"), 27):
                break

            if view == "list":
                n = len(rows)
                visible_r = max(1, h - 7)

                if key == curses.KEY_UP:
                    sel_idx = max(0, sel_idx - 1)
                    if sel_idx < list_scroll:
                        list_scroll = sel_idx
                elif key == curses.KEY_DOWN:
                    sel_idx = min(n - 1, sel_idx + 1)
                    if sel_idx >= list_scroll + visible_r:
                        list_scroll = sel_idx - visible_r + 1
                elif key == curses.KEY_PPAGE:
                    sel_idx = max(0, sel_idx - visible_r)
                    list_scroll = max(0, list_scroll - visible_r)
                elif key == curses.KEY_NPAGE:
                    sel_idx = min(n - 1, sel_idx + visible_r)
                    list_scroll = min(max(0, n - visible_r), list_scroll + visible_r)
                elif key in (ord("s"), ord("S")):
                    sort_mode = "risk" if sort_mode == "id" else "id"
                    rows = apply_sort(sort_mode)
                    sel_idx = 0
                    list_scroll = 0
                elif key in (curses.KEY_ENTER, 10, 13):
                    if search_buf.strip() and not search_buf.startswith("?"):
                        try:
                            target = int(search_buf.strip())
                            if target in by_id:
                                sel_idx = next(i for i, r in enumerate(rows) if r["engine_id"] == target)
                                open_engine(target)
                            else:
                                search_buf = f"? No engine {target}"
                        except ValueError:
                            search_buf = "? Invalid ID"
                    else:
                        open_engine(rows[sel_idx]["engine_id"])
                elif key in (curses.KEY_BACKSPACE, 127):
                    search_buf = search_buf[:-1]
                elif 48 <= key <= 57:
                    search_buf = (search_buf + chr(key)) if not search_buf.startswith("?") else chr(key)
            else:
                assert cur_eid is not None
                n_rows = len(df_cache[cur_eid])
                COL_W = 11
                vis_n = max(1, (w - 10) // COL_W)
                max_c_off = max(0, len(data_cols) - vis_n)

                if key == curses.KEY_UP:
                    det_scroll = max(0, det_scroll - 1)
                elif key == curses.KEY_DOWN:
                    det_scroll = min(max(0, n_rows - max(1, h - 7)), det_scroll + 1)
                elif key == curses.KEY_PPAGE:
                    det_scroll = max(0, det_scroll - max(1, h - 7))
                elif key == curses.KEY_NPAGE:
                    det_scroll = min(max(0, n_rows - max(1, h - 7)), det_scroll + max(1, h - 7))
                elif key == curses.KEY_LEFT:
                    det_col_off = max(0, det_col_off - 1)
                elif key == curses.KEY_RIGHT:
                    det_col_off = min(max_c_off, det_col_off + 1)
                elif key in (ord("r"), ord("R"), curses.KEY_BACKSPACE, 127):
                    view = "list"
                    search_buf = ""

    try:
        curses.wrapper(_curses_main)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    import argparse
    import warnings

    warnings.filterwarnings("ignore", message=".*weight_norm.*deprecated.*", category=FutureWarning)

    parser = argparse.ArgumentParser(
        description="Optimized TCN Ensemble (TCN-40 + TCN-60) Terminal TUI & RUL Table Viewer"
    )
    parser.add_argument(
        "--table",
        action="store_true",
        help="Print the True RUL vs Pred RUL table directly to stdout instead of opening curses TUI",
    )
    parser.add_argument(
        "--engine",
        type=int,
        default=None,
        help="Print detailed prediction & sensor drift breakdown for a single FD001 engine ID",
    )
    parser.add_argument(
        "--sort",
        choices=["id", "risk"],
        default="id",
        help="Initial row sort order: 'id' (1..100, default) or 'risk' (most urgent first)",
    )
    args = parser.parse_args()

    if args.table or args.engine is not None or not (sys.stdin.isatty() and sys.stdout.isatty()):
        print_rul_table(sort_by=args.sort, engine_id=args.engine)
    else:
        launch_terminal_tui(initial_sort=args.sort)
