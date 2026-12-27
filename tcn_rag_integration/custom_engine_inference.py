#!/opt/anaconda3/bin/python3
"""
custom_engine_inference.py — Reusable TCN Inference Pipeline for Custom Engine Data
===================================================================================
Implements the full 10-step custom inference pipeline reusing the existing saved
Phase 2 TCN checkpoints and training-time `StandardScaler` artifacts:
  1. Input validation (`CustomEngineInputValidator`)
  2. Sensor mapping & verified unit conversion (`sensor_mapping`)
  3. Feature selection (exact 17 `REQUIRED_BASE_COLS`)
  4. Chronological sorting & causal cutoff (`cycle <= selected_cycle`)
  5. Causal `ema_10` feature engineering + saved `StandardScaler.transform()`
  6. Sliding window construction (`build_window_at_cycle`)
  7. Tensor conversion (`torch.float32`)
  8. TCN inference (`model.eval()` + `torch.no_grad()`)
  9. RUL output processing (rolling trajectory, delta-RUL, calibrated conformal CI
     when supported, explicit uncalibrated notice otherwise)
 10. Structured dashboard result + sensor trend histories

Strict constraints:
  - Never fits a new scaler on uploaded data.
  - Never retrains the TCN.
  - Never combines cycles from different engines into a single window.
  - Never uses future cycles beyond `selected_cycle`.
  - Never feeds engine credentials into TCN model inputs.
  - Never auto-selects checkpoints by engine manufacturer or model name.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
torch.set_num_threads(1)

from dataclasses import asdict, dataclass, field
import json
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_TCN_OPT = os.path.join(_PROJ, "tcn_optimized")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if _TCN_OPT not in sys.path:
    sys.path.insert(0, _TCN_OPT)

from distribution_validator import FD001DistributionValidator
from engine_input_validator import (
    MIN_SUPPORTED_CYCLES,
    CustomEngineInputValidator,
    EngineValidationReport,
)
from sensor_mapping import (
    FEATURE_SPECS,
    REQUIRED_BASE_COLS,
    TEMPLATE_ORDERED_COLS,
    get_feature_specification_table,
)
from tcn_core import (
    DATA_DIR,
    RAW_COLUMNS,
    RUL_CAP,
    SUBSET,
    EngineRULTCN,
    apply_causal_features,
    build_window_at_cycle,
    mc_dropout_predict,
)
from tcn_predictor import CMAPSS_SENSOR_CATALOG, FD001_ACTIVE_SENSORS, classify_risk

TEMPLATE_CSV_PATH = os.path.join(_HERE, "engine_input_template.csv")
SAMPLE_CSV_PATH = os.path.join(_HERE, "sample_engine_input.csv")


# ── Explicit Dataset-Specific Checkpoint Registry ─────────────────────────────

CHECKPOINT_REGISTRY: Dict[str, Dict[str, Any]] = {
    "fd001_ensemble_v2": {
        "checkpoint_id": "fd001_ensemble_v2",
        "display_name": "FD001 Multi-Window Ensemble (TCN-40 [0.3458] + TCN-60 [0.6542], Recommended)",
        "dataset_trained": "NASA C-MAPSS FD001 (single sea-level operating condition, HPC fault mode)",
        "members": [
            {"window_size": 40, "num_layers": 4, "weight": 0.3458, "ckpt": "tcn_w40.pth", "scaler": "scaler_w40.pkl"},
            {"window_size": 60, "num_layers": 5, "weight": 0.6542, "ckpt": "tcn_w60.pth", "scaler": "scaler_w60.pkl"},
        ],
        "full_window_size": 60,
        "min_cycles": MIN_SUPPORTED_CYCLES,
        "rul_cap": RUL_CAP,
        "rul_unit": "operating cycles",
        "feature_mode": "ema_10",
        "num_raw_features": 17,
        "num_engineered_features": 34,
        "input_tensor_shapes": ["(B, 40, 34)", "(B, 60, 34)"],
        "uncertainty_calibrated": True,
        "uncertainty_method": "Uncertainty-scaled split conformal prediction (90% and 95% intervals calibrated on 20 independent FD001 engines)",
        "reported_test_fd001_rmse": 13.621,
        "reported_test_fd001_mae": 10.230,
        "reported_test_fd001_r2": 0.8845,
        "notes": "Retained Phase 2/3 primary model. Lowest FD001 test RMSE/MAE and calibrated 95% conformal bounds.",
    },
    "fd001_tcn_v2_single": {
        "checkpoint_id": "fd001_tcn_v2_single",
        "display_name": "FD001 Single Optimized TCN-60 (best_tcn_v2.pth)",
        "dataset_trained": "NASA C-MAPSS FD001 (single sea-level operating condition, HPC fault mode)",
        "members": [
            {"window_size": 60, "num_layers": 5, "weight": 1.0, "ckpt": "best_tcn_v2.pth", "scaler": "best_tcn_v2_scaler.pkl"},
        ],
        "full_window_size": 60,
        "min_cycles": MIN_SUPPORTED_CYCLES,
        "rul_cap": RUL_CAP,
        "rul_unit": "operating cycles",
        "feature_mode": "ema_10",
        "num_raw_features": 17,
        "num_engineered_features": 34,
        "input_tensor_shapes": ["(B, 60, 34)"],
        "uncertainty_calibrated": False,
        "uncertainty_method": "Uncalibrated — conformal prediction intervals were calibrated for the multi-window ensemble, not this single checkpoint.",
        "reported_test_fd001_rmse": 13.941,
        "reported_test_fd001_mae": 10.373,
        "reported_test_fd001_r2": 0.8790,
        "notes": "Single 5-layer TCN-60 checkpoint (37,889 params). Faster single-model path; uncertainty is not calibrated.",
    },
    "fd001_tcn_w40_single": {
        "checkpoint_id": "fd001_tcn_w40_single",
        "display_name": "FD001 Single TCN-40 (tcn_w40.pth)",
        "dataset_trained": "NASA C-MAPSS FD001 (single sea-level operating condition, HPC fault mode)",
        "members": [
            {"window_size": 40, "num_layers": 4, "weight": 1.0, "ckpt": "tcn_w40.pth", "scaler": "scaler_w40.pkl"},
        ],
        "full_window_size": 40,
        "min_cycles": MIN_SUPPORTED_CYCLES,
        "rul_cap": RUL_CAP,
        "rul_unit": "operating cycles",
        "feature_mode": "ema_10",
        "num_raw_features": 17,
        "num_engineered_features": 34,
        "input_tensor_shapes": ["(B, 40, 34)"],
        "uncertainty_calibrated": False,
        "uncertainty_method": "Uncalibrated — conformal prediction intervals were calibrated for the multi-window ensemble, not this single checkpoint.",
        "reported_test_fd001_rmse": None,
        "reported_test_fd001_mae": None,
        "reported_test_fd001_r2": None,
        "notes": "4-layer TCN-40 checkpoint requiring only 40 cycles for an unpadded window; uncertainty is not calibrated.",
    },
}


@dataclass
class EngineCredentials:
    engine_id: Optional[str] = None
    engine_model: Optional[str] = None
    manufacturer: Optional[str] = None
    engine_type: Optional[str] = None
    manufacturing_year: Optional[str] = None
    total_operating_hours: Optional[str] = None
    total_operating_cycles: Optional[str] = None
    last_maintenance_date: Optional[str] = None
    last_overhaul_date: Optional[str] = None
    known_fault_info: Optional[str] = None
    data_source: str = "simulated"  # "simulated" | "real_world"

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "EngineCredentials":
        if not d:
            return cls()
        ds = str(d.get("data_source") or "simulated").strip().lower()
        if ds not in ("simulated", "real_world"):
            ds = "simulated"
        return cls(
            engine_id=_clean_opt(d.get("engine_id")),
            engine_model=_clean_opt(d.get("engine_model")),
            manufacturer=_clean_opt(d.get("manufacturer")),
            engine_type=_clean_opt(d.get("engine_type")),
            manufacturing_year=_clean_opt(d.get("manufacturing_year")),
            total_operating_hours=_clean_opt(d.get("total_operating_hours")),
            total_operating_cycles=_clean_opt(d.get("total_operating_cycles")),
            last_maintenance_date=_clean_opt(d.get("last_maintenance_date")),
            last_overhaul_date=_clean_opt(d.get("last_overhaul_date")),
            known_fault_info=_clean_opt(d.get("known_fault_info")),
            data_source=ds,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _clean_opt(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


@dataclass
class CustomEnginePredictionResult:
    success: bool
    checkpoint_id: str
    checkpoint_info: Dict[str, Any]
    credentials: Dict[str, Any]
    validation: Dict[str, Any]
    prediction: Optional[Dict[str, Any]] = None
    sensor_trends: List[Dict[str, Any]] = field(default_factory=list)
    sensor_histories: Dict[str, List[Dict[str, float]]] = field(default_factory=dict)
    rul_trajectory: List[Dict[str, float]] = field(default_factory=list)
    rul_changes: List[Dict[str, float]] = field(default_factory=list)
    model_attribution: Optional[Dict[str, Any]] = None
    limitations: List[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def generate_template_and_sample_csvs(
    template_path: str = TEMPLATE_CSV_PATH,
    sample_path: str = SAMPLE_CSV_PATH,
    data_dir: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Generate:
      1. `engine_input_template.csv` — exact required columns in exact training
         order with `#` instruction header specifying expected units & minimum cycles.
      2. `sample_engine_input.csv` — genuine C-MAPSS `test_FD001` example containing
         two unseen test engines (#20 near-failure + #17 moderate degradation) clearly
         labeled as SIMULATED EXAMPLE DATA (NOT real engine telemetry).
    """
    unit_row = ", ".join(
        [f"engine_id (int)", "cycle (int >=1)"]
        + [f"{c} ({FEATURE_SPECS[c]['symbol']}: {FEATURE_SPECS[c]['unit']})" for c in REQUIRED_BASE_COLS]
    )
    header_comments = [
        "# Aero Engine Custom RUL Prediction — CSV Input Template (NASA C-MAPSS FD001 TCN v2 / Ensemble)",
        "# Minimum historical sequence length: 30 consecutive operating cycles per engine (60+ cycles recommended for unpadded TCN-60).",
        "# Do NOT leave missing/NaN cells or duplicate cycle numbers. Single-cycle inputs are rejected.",
        f"# Expected feature order & C-MAPSS native units: {unit_row}",
        "# NOTE: This model was trained exclusively on simulated NASA C-MAPSS FD001 data (sea-level condition, HPC fault mode).",
        "#",
    ]
    with open(template_path, "w", encoding="utf-8") as f:
        for line in header_comments:
            f.write(line + "\n")
        f.write(",".join(TEMPLATE_ORDERED_COLS) + "\n")

    ddir = data_dir or DATA_DIR
    test_txt = os.path.join(ddir, f"test_{SUBSET}.txt")
    if os.path.exists(test_txt):
        df_te = pd.read_csv(test_txt, sep=r"\s+", header=None, names=RAW_COLUMNS, usecols=range(26))
        # Genuine unseen test_FD001 engines (#20 critical near-failure + #17 moderate)
        sample_df = df_te[df_te["engine_id"].isin([20, 17])][TEMPLATE_ORDERED_COLS].copy()
        sample_df = sample_df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
        sample_comments = [
            "# SIMULATED EXAMPLE DATA ONLY — NOT REAL-WORLD AIRCRAFT ENGINE MEASUREMENTS",
            "# Source: NASA C-MAPSS test_FD001.txt (Engines #17 [165 cycles] and #20 [184 cycles]).",
            "# Provided strictly to demonstrate multi-engine CSV upload, validation, and TCN-RAG inference.",
            "#",
        ]
        with open(sample_path, "w", encoding="utf-8") as f:
            for line in sample_comments:
                f.write(line + "\n")
            sample_df.to_csv(f, index=False)

    return template_path, sample_path


class CustomEngineInferencePipeline:
    """
    Reusable custom-engine TCN inference engine supporting explicit checkpoint
    selection, strict validation + OOD gating, and exact parity with Phase 2.
    """

    def __init__(
        self,
        models_dir: Optional[str] = None,
        config_path: Optional[str] = None,
        conformal_path: Optional[str] = None,
        validator: Optional[CustomEngineInputValidator] = None,
    ):
        self.models_dir = models_dir or os.path.join(_TCN_OPT, "models")
        self.config_path = config_path or os.path.join(_TCN_OPT, "best_tcn_v2_config.json")
        self.conformal_path = conformal_path or os.path.join(_TCN_OPT, "tcn_conformal_calibration_results.json")
        self.device = torch.device("cpu")

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.v2_cfg = json.load(f)
        with open(self.conformal_path, "r", encoding="utf-8") as f:
            self.conformal_cfg = json.load(f)

        self.base_cols: List[str] = list(self.v2_cfg["base_cols"])
        self.feature_cols: List[str] = list(self.v2_cfg["feature_cols"])
        self.feature_mode: str = self.v2_cfg.get("feature_mode", "ema_10")
        self.hidden_size: int = int(self.v2_cfg["hidden_size"])
        self.kernel_size: int = int(self.v2_cfg["kernel_size"])
        self.dropout: float = float(self.v2_cfg["dropout"])

        self.q_scaled_90: float = float(self.conformal_cfg["methods"]["scaled_conformal_90"]["quantile"])
        self.q_scaled_95: float = float(self.conformal_cfg["methods"]["scaled_conformal_95"]["quantile"])

        self.dist_validator = FD001DistributionValidator()
        self.validator = validator or CustomEngineInputValidator(self.dist_validator)

        # Lazy cache of loaded (model, scaler) pairs keyed by (ckpt_name, window_size, num_layers)
        self._loaded_members: Dict[str, Tuple[EngineRULTCN, Any]] = {}

        # Training sensor scale for standardized sensor-drift computation
        sc60 = joblib.load(os.path.join(self.models_dir, "scaler_w60.pkl"))
        self._sensor_scale: Dict[str, float] = {}
        for idx, col in enumerate(self.feature_cols):
            if col in FD001_ACTIVE_SENSORS:
                self._sensor_scale[col] = max(float(sc60.scale_[idx]), 1e-6)

    def _get_member(self, member_spec: Dict[str, Any]) -> Tuple[EngineRULTCN, Any]:
        key = member_spec["ckpt"]
        if key not in self._loaded_members:
            m = EngineRULTCN(
                input_size=len(self.feature_cols),
                hidden_size=self.hidden_size,
                num_layers=int(member_spec["num_layers"]),
                kernel_size=self.kernel_size,
                dropout=self.dropout,
            ).to(self.device)
            sd = torch.load(
                os.path.join(self.models_dir, member_spec["ckpt"]),
                map_location=self.device,
                weights_only=True,
            )
            m.load_state_dict(sd)
            m.eval()
            scaler = joblib.load(os.path.join(self.models_dir, member_spec["scaler"]))
            self._loaded_members[key] = (m, scaler)
        return self._loaded_members[key]

    def get_model_specification(self) -> Dict[str, Any]:
        return {
            "default_checkpoint": "fd001_ensemble_v2",
            "checkpoints": CHECKPOINT_REGISTRY,
            "required_base_cols": REQUIRED_BASE_COLS,
            "engineered_feature_mode": self.feature_mode,
            "num_engineered_features": len(self.feature_cols),
            "min_supported_cycles": MIN_SUPPORTED_CYCLES,
            "rul_cap": RUL_CAP,
            "rul_unit": "operating cycles",
            "features": get_feature_specification_table(),
            "ood_thresholds": self.dist_validator.thresholds,
            "scope_warning": (
                "All checkpoints were trained exclusively on simulated NASA C-MAPSS FD001 "
                "turbofan data (single sea-level operating condition, HPC degradation mode). "
                "Predictions are experimental research-prototype outputs and must NEVER be "
                "used for aircraft airworthiness, authorized maintenance intervals, or return-to-service decisions."
            ),
        }

    def _compute_sensor_trends_and_histories(
        self, df_clean: pd.DataFrame
    ) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, float]]]]:
        n = len(df_clean)
        init_k = min(10, max(3, n // 4))
        rec_k = min(10, max(3, n // 4))
        df_init = df_clean.iloc[:init_k]
        df_rec = df_clean.iloc[-rec_k:]

        trends: List[Dict[str, Any]] = []
        for s in FD001_ACTIVE_SENSORS:
            m0 = float(df_init[s].mean())
            m1 = float(df_rec[s].mean())
            delta = m1 - m0
            scale = self._sensor_scale.get(s, 1.0)
            z = delta / scale
            abs_z = abs(z)
            sev = "SEVERE" if abs_z >= 2.0 else ("ELEVATED" if abs_z >= 1.2 else ("MILD" if abs_z >= 0.6 else "NOMINAL"))
            direction = "increasing" if z > 0.25 else ("decreasing" if z < -0.25 else "stable")
            meta = CMAPSS_SENSOR_CATALOG[s]
            trends.append({
                "sensor": s,
                "symbol": meta["symbol"],
                "description": meta["description"],
                "unit": meta["unit"],
                "subsystem": meta["subsystem"],
                "initial_mean": round(m0, 4),
                "recent_mean": round(m1, 4),
                "delta": round(delta, 4),
                "z_drift": round(z, 3),
                "direction": direction,
                "severity": sev,
            })
        trends.sort(key=lambda r: abs(r["z_drift"]), reverse=True)

        # Compact downsampled histories (<= 60 points) for interactive UI plotting
        stride = max(1, n // 60)
        idxs = list(range(0, n, stride))
        if idxs[-1] != n - 1:
            idxs.append(n - 1)
        sub_pts = df_clean.iloc[idxs]
        histories: Dict[str, List[Dict[str, float]]] = {}
        for col in REQUIRED_BASE_COLS:
            histories[col] = [
                {"cycle": int(r["cycle"]), "value": round(float(r[col]), 4)}
                for _, r in sub_pts[["cycle", col]].iterrows()
            ]
        return trends, histories

    def predict(
        self,
        df_raw: Optional[pd.DataFrame],
        checkpoint_id: str = "fd001_ensemble_v2",
        column_mapping: Optional[Dict[str, str]] = None,
        unit_overrides: Optional[Dict[str, str]] = None,
        confirmed_ambiguous: Optional[List[str]] = None,
        selected_engine_id: Optional[int] = None,
        selected_cycle: Optional[int] = None,
        credentials: Optional[Dict[str, Any]] = None,
        mc_samples: int = 50,
        include_xai: bool = True,
    ) -> CustomEnginePredictionResult:
        """
        Execute the full 10-step validated custom-engine RUL inference pipeline.
        Never uses engine credentials as model inputs; withholds predictions
        when input is structurally invalid or out-of-distribution.
        """
        t0 = time.perf_counter()
        if checkpoint_id not in CHECKPOINT_REGISTRY:
            raise ValueError(
                f"Unknown checkpoint_id '{checkpoint_id}'. Available checkpoints: "
                f"{list(CHECKPOINT_REGISTRY.keys())}"
            )
        ckpt_meta = CHECKPOINT_REGISTRY[checkpoint_id]
        creds = EngineCredentials.from_dict(credentials)

        # Steps 1–4: Validate, map, convert units, isolate single engine, sort, truncate causally, check OOD
        df_clean, val_report = self.validator.validate(
            df_raw=df_raw,
            column_mapping=column_mapping,
            unit_overrides=unit_overrides,
            confirmed_ambiguous=confirmed_ambiguous,
            selected_engine_id=selected_engine_id,
            selected_cycle=selected_cycle,
            min_cycles=int(ckpt_meta["min_cycles"]),
            full_window_size=int(ckpt_meta["full_window_size"]),
        )

        # Standard limitations always attached transparently
        limitations: List[str] = [
            f"Checkpoint '{checkpoint_id}' was trained exclusively on simulated NASA C-MAPSS FD001 turbofan trajectories (single sea-level operating condition, HPC degradation mode) and has NOT been universally validated on real-world aero engines.",
            "RUL predictions are clipped/calibrated under a piece-wise linear 125-cycle RUL cap; engines with true RUL > 125 cycles cannot be distinguished above the cap.",
            "Experimental decision-support output ONLY — must NOT be used to determine aircraft airworthiness, authorized maintenance intervals, or return-to-service decisions.",
        ]
        if creds.data_source == "real_world":
            limitations.insert(
                0,
                "REAL-WORLD DATA NOTICE: User indicated data_source='real_world'. Passing format or range checks does NOT establish transfer validity to physical fleet engines; domain shift, sensor calibration, and unmodeled fault modes may cause large RUL errors.",
            )
        if val_report.uses_trained_prepadding and val_report.prepadding_note:
            limitations.append(val_report.prepadding_note)
        if not ckpt_meta["uncertainty_calibrated"]:
            limitations.append(
                f"Uncertainty NOT calibrated for checkpoint '{checkpoint_id}': {ckpt_meta['uncertainty_method']}"
            )
        if val_report.distribution_status == "BORDERLINE_SHIFT":
            limitations.append(
                "BORDERLINE DISTRIBUTION SHIFT: Input statistics deviate moderately from the FD001 training baseline; treat predicted RUL with extra caution."
            )

        if not val_report.valid_for_inference or df_clean is None:
            return CustomEnginePredictionResult(
                success=False,
                checkpoint_id=checkpoint_id,
                checkpoint_info=ckpt_meta,
                credentials=creds.to_dict(),
                validation=val_report.to_dict(),
                prediction=None,
                limitations=limitations,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # Step 5: Causal ema_10 feature engineering (strictly up to selected_cycle) + saved StandardScaler.transform()
        df_fe, _ = apply_causal_features(df_clean.copy(), self.base_cols, feature_mode=self.feature_mode)
        n_rows = len(df_fe)
        cycles_arr = df_fe["cycle"].values

        # Trajectory indices: strictly start at min_cycles (cycle >= 30) so untrained/uncalibrated
        # early-cycle estimates (cycles 1..29) are NOT reported as valid TCN predictions.
        min_supported = int(ckpt_meta["min_cycles"])
        full_w = int(ckpt_meta["full_window_size"])
        start_idx = min(n_rows - 1, max(0, min_supported - 1))
        span_len = max(1, n_rows - start_idx)
        stride = max(1, span_len // 45)
        traj_indices = list(range(start_idx, n_rows, stride))
        if not traj_indices or traj_indices[-1] != n_rows - 1:
            traj_indices.append(n_rows - 1)

        member_preds: Dict[str, float] = {}
        member_mc_stds: Dict[str, float] = {}
        member_trajs: List[Tuple[float, np.ndarray]] = []
        pred_weighted = 0.0
        mc_var_weighted = 0.0

        # Steps 6–8: Sliding window construction, tensor conversion, eval() + no_grad() inference
        for mspec in ckpt_meta["members"]:
            model, scaler = self._get_member(mspec)
            w = int(mspec["window_size"])
            wt = float(mspec["weight"])

            scaled_feats = scaler.transform(df_fe[self.feature_cols]).astype(np.float32)

            # Final endpoint window
            x_end = torch.tensor(
                build_window_at_cycle(scaled_feats, n_rows, w)[None, :, :],
                dtype=torch.float32,
                device=self.device,
            )
            model.eval()
            with torch.no_grad():
                p_end = float(np.clip(model(x_end)[0].item(), 0.0, None))
            member_preds[f"TCN_{w}"] = round(p_end, 3)
            pred_weighted += wt * p_end

            # Trajectory batched forward pass
            X_traj = np.asarray(
                [build_window_at_cycle(scaled_feats, idx + 1, w) for idx in traj_indices],
                dtype=np.float32,
            )
            with torch.no_grad():
                p_traj = np.clip(
                    model(torch.tensor(X_traj, dtype=torch.float32, device=self.device))[0].squeeze(-1).cpu().numpy(),
                    0.0,
                    None,
                )
            member_trajs.append((wt, p_traj))

            # Calibrated conformal uncertainty ONLY for calibrated checkpoints
            if ckpt_meta["uncertainty_calibrated"]:
                mc = mc_dropout_predict(model, x_end, n_samples=mc_samples, seed=42)
                std_m = float(mc["std"][0])
                member_mc_stds[f"TCN_{w}"] = round(std_m, 4)
                mc_var_weighted += (wt * std_m) ** 2

        # Step 9: Post-processing — RUL, trajectory, delta-RUL, calibrated CI (if supported)
        pred_capped = float(np.clip(pred_weighted, 0.0, float(RUL_CAP)))
        traj_vals = np.zeros(len(traj_indices), dtype=np.float64)
        for wt, arr in member_trajs:
            traj_vals += wt * arr

        rul_trajectory = [
            {
                "cycle": int(cycles_arr[idx]),
                "history_cycles": int(idx + 1),
                "pred_rul": round(float(traj_vals[j]), 2),
                "pred_rul_capped": round(float(min(traj_vals[j], RUL_CAP)), 2),
                "window_status": (
                    "insufficient_history"
                    if (idx + 1) < min_supported
                    else ("trained_prepadded" if (idx + 1) < full_w else "full_window")
                ),
                "supported": bool((idx + 1) >= min_supported),
            }
            for j, idx in enumerate(traj_indices)
        ]

        rul_changes: List[Dict[str, float]] = []
        for j in range(1, len(rul_trajectory)):
            dc = max(1, rul_trajectory[j]["cycle"] - rul_trajectory[j - 1]["cycle"])
            dr = rul_trajectory[j]["pred_rul"] - rul_trajectory[j - 1]["pred_rul"]
            rul_changes.append({
                "cycle": rul_trajectory[j]["cycle"],
                "delta_rul": round(float(dr), 2),
                "rate_per_cycle": round(float(dr / dc), 3),
            })

        # Recent degradation slope over last ~15 trajectory points
        slope: Optional[float] = None
        if len(rul_trajectory) >= 4:
            recent = rul_trajectory[-min(15, len(rul_trajectory)):]
            x = np.array([pt["cycle"] for pt in recent], dtype=np.float64)
            y = np.array([pt["pred_rul"] for pt in recent], dtype=np.float64)
            denom = float(np.sum((x - x.mean()) ** 2))
            if denom > 0:
                slope = round(float(np.sum((x - x.mean()) * (y - y.mean())) / denom), 4)

        uncertainty_info: Dict[str, Any]
        if ckpt_meta["uncertainty_calibrated"]:
            ens_std = float(np.sqrt(mc_var_weighted))
            half_90 = self.q_scaled_90 * max(ens_std, 1.0)
            half_95 = self.q_scaled_95 * max(ens_std, 1.0)
            c90_lo = float(np.clip(pred_weighted - half_90, 0.0, float(RUL_CAP)))
            c90_hi = float(np.clip(pred_weighted + half_90, 0.0, float(RUL_CAP)))
            c95_lo = float(np.clip(pred_weighted - half_95, 0.0, float(RUL_CAP)))
            c95_hi = float(np.clip(pred_weighted + half_95, 0.0, float(RUL_CAP)))
            c95_w = max(0.0, c95_hi - c95_lo)
            risk_level, risk_rationale, high_unc, unc_note = classify_risk(pred_weighted, c95_lo, c95_w)
            uncertainty_info = {
                "calibrated": True,
                "method": ckpt_meta["uncertainty_method"],
                "mc_std": round(ens_std, 3),
                "conformal_90_low": round(c90_lo, 2),
                "conformal_90_high": round(c90_hi, 2),
                "conformal_95_low": round(c95_lo, 2),
                "conformal_95_high": round(c95_hi, 2),
                "conformal_95_width": round(c95_w, 2),
                "high_uncertainty_warning": high_unc,
                "note": unc_note,
            }
        else:
            risk_level = (
                "CRITICAL" if pred_weighted < 20.0
                else ("HIGH" if pred_weighted < 40.0 else ("MODERATE" if pred_weighted < 75.0 else "LOW"))
            )
            risk_rationale = (
                f"Point RUL={pred_weighted:.1f} cycles (prototype tier based on point estimate only; "
                "prediction interval is NOT calibrated for this single checkpoint)."
            )
            uncertainty_info = {
                "calibrated": False,
                "method": "Not calibrated",
                "mc_std": None,
                "conformal_90_low": None,
                "conformal_90_high": None,
                "conformal_95_low": None,
                "conformal_95_high": None,
                "conformal_95_width": None,
                "high_uncertainty_warning": True,
                "note": (
                    f"Prediction uncertainty has NOT been calibrated for checkpoint '{checkpoint_id}'. "
                    "Switch to 'fd001_ensemble_v2' for calibrated 90%/95% split conformal intervals."
                ),
            }

        # Step 10: Sensor trends & interactive histories
        sensor_trends, sensor_histories = self._compute_sensor_trends_and_histories(df_clean)
        affected_subsystems: List[str] = []
        for t in sensor_trends:
            if t["severity"] in ("SEVERE", "ELEVATED", "MILD") and t["subsystem"] not in affected_subsystems:
                affected_subsystems.append(t["subsystem"])

        # Explicit ensemble aggregation formula & early-cycle windowing transparency
        weight_map = {f"TCN_{int(m['window_size'])}": float(m["weight"]) for m in ckpt_meta["members"]}
        formula_terms = [f"{w_val:.4f} * {k}" for k, w_val in weight_map.items()]
        calc_terms = [f"{w_val:.4f} * {member_preds.get(k, 0.0):.3f}" for k, w_val in weight_map.items()]
        ensemble_aggregation = {
            "method": "weighted_linear_average_clipped_nonnegative",
            "weights": weight_map,
            "formula": " + ".join(formula_terms),
            "calculation_str": f"{' + '.join(calc_terms)} = {pred_weighted:.2f} cycles",
            "rul_cap": int(ckpt_meta["rul_cap"]),
            "member_mc_stds": member_mc_stds,
            "uncertainty_formula": (
                f"ens_std = sqrt(sum((w_i * mc_std_i)^2)) = {uncertainty_info.get('mc_std')}; "
                f"90% half-width = {self.q_scaled_90:.4f} * max(ens_std, 1.0); "
                f"95% half-width = {self.q_scaled_95:.4f} * max(ens_std, 1.0); clipped to [0, {int(ckpt_meta['rul_cap'])}]"
                if ckpt_meta["uncertainty_calibrated"]
                else "Uncalibrated single-checkpoint prediction (conformal bounds apply only to fd001_ensemble_v2)."
            ),
        }
        cur_window_status = (
            "insufficient_history"
            if n_rows < min_supported
            else ("trained_prepadded" if n_rows < full_w else "full_window")
        )
        early_cycle_policy = {
            "min_supported_cycles": min_supported,
            "full_window_cycles": full_w,
            "current_history_cycles": n_rows,
            "current_window_status": cur_window_status,
            "cycles_below_min_status": "hidden_insufficient_history",
            "trajectory_start_cycle": int(rul_trajectory[0]["cycle"]) if rul_trajectory else None,
            "padding_matches_training": True,
            "future_leakage_prevented": True,
            "calibration_note": (
                f"Both TCN-40 and TCN-60 were trained strictly on cycles >= {min_supported} "
                f"(using causal cycle-1 pre-padding for cycles {min_supported}-{full_w - 1}) and conformal-calibrated "
                f"on endpoints >= 31 cycles. Early cycles (1-{min_supported - 1}) are excluded from reported trajectories "
                "as unsupported insufficient-history estimates."
            ),
        }

        pred_payload = {
            "engine_id": val_report.selected_engine_id,
            "current_cycle": val_report.selected_prediction_cycle,
            "cycles_supplied": val_report.cycles_supplied,
            "max_cycle_available": val_report.max_cycle_available,
            "pred_rul_cycles": round(pred_weighted, 2),
            "pred_rul_capped": round(pred_capped, 2),
            "rul_unit": ckpt_meta["rul_unit"],
            "rul_cap": ckpt_meta["rul_cap"],
            "member_predictions": member_preds,
            "ensemble_aggregation": ensemble_aggregation,
            "early_cycle_policy": early_cycle_policy,
            "degradation_slope_per_cycle": slope,
            "risk_level": risk_level,
            "risk_rationale": risk_rationale,
            "uncertainty": uncertainty_info,
            "affected_subsystems": affected_subsystems[:4],
        }

        # Step 10b: Optional real model-derived XAI attribution (Coupled Ablation + IG cross-check)
        model_attribution: Optional[Dict[str, Any]] = None
        if include_xai:
            try:
                from tcn_xai import TCNEnsembleExplainer
                model_attribution = TCNEnsembleExplainer(inference_pipeline=self).compute_fast_engine_attribution(
                    df_clean=df_clean,
                    checkpoint_id=checkpoint_id,
                    sensor_trends=sensor_trends,
                )
            except Exception:
                model_attribution = None

        return CustomEnginePredictionResult(
            success=True,
            checkpoint_id=checkpoint_id,
            checkpoint_info=ckpt_meta,
            credentials=creds.to_dict(),
            validation=val_report.to_dict(),
            prediction=pred_payload,
            sensor_trends=sensor_trends,
            sensor_histories=sensor_histories,
            rul_trajectory=rul_trajectory,
            rul_changes=rul_changes,
            model_attribution=model_attribution,
            limitations=limitations,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )


if __name__ == "__main__":
    t_path, s_path = generate_template_and_sample_csvs()
    print(f"Generated template CSV -> {t_path}")
    print(f"Generated sample CSV   -> {s_path}")
