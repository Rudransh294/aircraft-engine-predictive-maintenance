#!/opt/anaconda3/bin/python3
"""
engine_input_validator.py — Comprehensive Validation for Custom Engine Telemetry
================================================================================
Validates user-supplied historical engine sensor telemetry (CSV or manual table)
before any TCN inference is permitted.

Explicitly distinguishes three independent assessment tiers:
  1. Structural Compatibility   : Columns, mappings, dtypes, no NaN/Inf, valid cycles, >= 30 cycles.
  2. Data Quality Assessment    : Chronological order, gaps, physical plausibility, likely unit mismatches.
  3. Distribution Compatibility : FD001 training range, operating conditions, z-scores, Mahalanobis OOD.

Strict integrity rules:
  - NEVER silently fills missing columns or NaN/Inf cells with zeros, averages, or fabricated values.
  - NEVER generates predictions from < 30 operating cycles (model was trained with `min_cycle = 30`).
  - Pre-padding for 30..59 cycles is allowed ONLY because `build_training_windows(..., min_cycle=30)`
    explicitly trained TCN-40 and TCN-60 on cycle-0 pre-padded windows; disclosed transparently.
  - Passing format validation alone is NEVER treated as proof of real-world engine compatibility.
"""

from dataclasses import asdict, dataclass, field
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from distribution_validator import DistributionAssessment, FD001DistributionValidator
from sensor_mapping import (
    FEATURE_SPECS,
    REQUIRED_BASE_COLS,
    apply_mapping_and_units,
)

# Extracted directly from tcn_optimized/tcn_core.py (`build_training_windows(min_cycle=30)`)
MIN_SUPPORTED_CYCLES: int = 30
FULL_UNPADDED_CYCLES_BY_WINDOW: Dict[int, int] = {40: 40, 60: 60}


@dataclass
class EngineValidationReport:
    valid_for_inference: bool
    structural_status: str          # "COMPATIBLE" | "INCOMPATIBLE"
    data_quality_status: str        # "PASS" | "WARN" | "FAIL"
    distribution_status: str        # "IN_DISTRIBUTION" | "BORDERLINE_SHIFT" | "OUT_OF_DISTRIBUTION" | "NOT_EVALUATED"
    compatibility_tier: str         # "COMPATIBLE_IN_DISTRIBUTION" | "COMPATIBLE_BORDERLINE_SHIFT" | "OUT_OF_DISTRIBUTION_UNSUPPORTED" | "STRUCTURALLY_INCOMPATIBLE"
    selected_engine_id: Optional[int]
    selected_prediction_cycle: Optional[int]
    available_engine_ids: List[int] = field(default_factory=list)
    cycles_supplied: int = 0
    max_cycle_available: int = 0
    uses_trained_prepadding: bool = False
    prepadding_note: Optional[str] = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    unit_conversions: List[str] = field(default_factory=list)
    mapping_used: Dict[str, str] = field(default_factory=dict)
    distribution_assessment: Optional[Dict[str, Any]] = None
    disclaimer: str = (
        "Passing structural/format validation does NOT guarantee reliable RUL prediction "
        "for arbitrary real-world aero engines. The model was trained exclusively on "
        "simulated NASA C-MAPSS FD001 trajectories."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _detect_physical_and_unit_issues(df_eng: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Check physical plausibility and flag likely un-converted measurement units
    (e.g., Celsius/Kelvin where Rankine is expected, or bar/kPa where psia is expected).
    """
    errors: List[str] = []
    warnings: List[str] = []

    for col in REQUIRED_BASE_COLS:
        vals = df_eng[col].values.astype(np.float64)
        vmin, vmax, vmean = float(np.min(vals)), float(np.max(vals)), float(np.mean(vals))
        sp = FEATURE_SPECS[col]
        lo, hi = sp["plausible_range"]

        # Specific high-signal unit mismatch diagnostics
        if col in ("sensor_2", "sensor_3", "sensor_4"):
            if vmin < 0.0:
                errors.append(
                    f"Physically impossible negative absolute temperature in {col} ({sp['symbol']}): "
                    f"min={vmin:.2f} (expected °R > 0). Check if values are in °C or °F and select unit conversion."
                )
                continue
            if col in ("sensor_3", "sensor_4") and vmax < 1050.0:
                errors.append(
                    f"Likely temperature unit mismatch in {col} ({sp['symbol']}): values range "
                    f"[{vmin:.1f}, {vmax:.1f}], whereas FD001 expects Rankine (°R ~ 1380–1620 °R). "
                    f"If your data is in °C, K, or °F, specify the source unit in the sensor mapping panel."
                )
                continue
            if col == "sensor_2" and vmax < 420.0:
                errors.append(
                    f"Likely temperature unit mismatch in sensor_2 (T24): values range "
                    f"[{vmin:.1f}, {vmax:.1f}], whereas FD001 expects Rankine (°R ~ 641–645 °R). "
                    f"Select °C, K, or °F conversion if applicable."
                )
                continue

        if col in ("sensor_6", "sensor_7", "sensor_11"):
            if vmin <= 0.0:
                errors.append(
                    f"Physically impossible non-positive absolute pressure in {col} ({sp['symbol']}): "
                    f"min={vmin:.3f} (expected psia > 0)."
                )
                continue
            if col == "sensor_7" and (vmax < 60.0 or vmin > 2000.0):
                errors.append(
                    f"Likely pressure unit mismatch in sensor_7 (P30): values range [{vmin:.2f}, {vmax:.2f}], "
                    f"whereas FD001 expects psia (~550–556 psia; bar would be ~38, kPa ~3815). "
                    f"Specify the source pressure unit (psia / kPa / bar) explicitly."
                )
                continue

        if col in ("sensor_8", "sensor_9", "sensor_13", "sensor_14"):
            if vmin <= 0.0:
                errors.append(
                    f"Physically impossible non-positive rotor speed in {col} ({sp['symbol']}): min={vmin:.2f} rpm."
                )
                continue
            if vmax < 400.0:
                errors.append(
                    f"Likely rotational speed unit mismatch in {col} ({sp['symbol']}): values range "
                    f"[{vmin:.2f}, {vmax:.2f}], whereas FD001 expects rpm (~2388 or ~8100–9200 rpm). "
                    f"If values are in rad/s or Hz, specify the source unit explicitly."
                )
                continue

        if col in ("sensor_15", "sensor_20", "sensor_21") and vmin <= 0.0:
            errors.append(
                f"Physically impossible non-positive value in {col} ({sp['symbol']}): min={vmin:.3f}."
            )
            continue

        if vmin < lo or vmax > hi:
            errors.append(
                f"Physically implausible range in {col} ({sp['symbol']}, {sp['unit']}): "
                f"[{vmin:.3f}, {vmax:.3f}] lies outside plausible bounds [{lo}, {hi}]."
            )

    return errors, warnings


class CustomEngineInputValidator:
    """
    Validates custom uploaded CSVs or manual sensor tables end-to-end and
    returns `(validated_engine_df_or_None, EngineValidationReport)`.
    """

    def __init__(self, dist_validator: Optional[FD001DistributionValidator] = None):
        self.dist_validator = dist_validator or FD001DistributionValidator()

    def validate(
        self,
        df_raw: Optional[pd.DataFrame],
        column_mapping: Optional[Dict[str, str]] = None,
        unit_overrides: Optional[Dict[str, str]] = None,
        confirmed_ambiguous: Optional[List[str]] = None,
        selected_engine_id: Optional[int] = None,
        selected_cycle: Optional[int] = None,
        min_cycles: int = MIN_SUPPORTED_CYCLES,
        full_window_size: int = 60,
        allow_borderline: bool = True,
    ) -> Tuple[Optional[pd.DataFrame], EngineValidationReport]:
        errors: List[str] = []
        warnings: List[str] = []

        # 0. Reject missing / empty telemetry (e.g. engine credentials alone)
        if df_raw is None or not isinstance(df_raw, pd.DataFrame) or len(df_raw) == 0:
            rep = EngineValidationReport(
                valid_for_inference=False,
                structural_status="INCOMPATIBLE",
                data_quality_status="FAIL",
                distribution_status="NOT_EVALUATED",
                compatibility_tier="STRUCTURALLY_INCOMPATIBLE",
                selected_engine_id=selected_engine_id,
                selected_prediction_cycle=selected_cycle,
                errors=[
                    "No historical sensor telemetry was provided. RUL cannot be estimated from "
                    "engine credentials alone — upload a CSV or enter at least 30 consecutive "
                    "operating cycles of compatible sensor measurements."
                ],
            )
            return None, rep

        # 1. Column mapping + unit conversion
        default_eid = int(selected_engine_id) if selected_engine_id is not None else 1
        df_mapped, map_info = apply_mapping_and_units(
            df_raw=df_raw,
            column_mapping=column_mapping,
            unit_overrides=unit_overrides,
            confirmed_ambiguous=confirmed_ambiguous,
            default_engine_id=default_eid if "engine_id" not in [str(c).strip().lower() for c in df_raw.columns] and not (column_mapping and column_mapping.get("engine_id")) else None,
        )
        errors.extend(map_info["errors"])
        warnings.extend(map_info["warnings"])
        unit_convs = list(map_info["conversions_applied"])
        mapping_used = dict(map_info["mapping_used"])

        # Check all required columns exist in df_mapped
        missing_mapped = [c for c in (["engine_id", "cycle"] + REQUIRED_BASE_COLS) if c not in df_mapped.columns]
        if missing_mapped:
            rep = EngineValidationReport(
                valid_for_inference=False,
                structural_status="INCOMPATIBLE",
                data_quality_status="FAIL",
                distribution_status="NOT_EVALUATED",
                compatibility_tier="STRUCTURALLY_INCOMPATIBLE",
                selected_engine_id=selected_engine_id,
                selected_prediction_cycle=selected_cycle,
                errors=errors or [f"Missing required mapped columns: {missing_mapped}"],
                warnings=warnings,
                unit_conversions=unit_convs,
                mapping_used=mapping_used,
            )
            return None, rep

        # 2. Parse & verify engine_id and cycle dtypes (no NaN/Inf/non-integer)
        eid_num = pd.to_numeric(df_mapped["engine_id"], errors="coerce")
        cyc_num = pd.to_numeric(df_mapped["cycle"], errors="coerce")
        if eid_num.isna().any() or not np.all(np.isfinite(eid_num.values)):
            errors.append("Column 'engine_id' contains missing, non-numeric, or non-finite values.")
        elif not np.all(np.floor(eid_num.values) == eid_num.values):
            errors.append("Column 'engine_id' must contain integer engine identifiers.")

        if cyc_num.isna().any() or not np.all(np.isfinite(cyc_num.values)):
            errors.append("Column 'cycle' contains missing, non-numeric, or non-finite values.")
        elif not np.all(np.floor(cyc_num.values) == cyc_num.values):
            errors.append("Column 'cycle' must contain integer operating cycle numbers.")
        elif float(np.min(cyc_num.values)) <= 0:
            errors.append("Column 'cycle' must contain positive cycle numbers (>= 1).")

        if errors:
            rep = EngineValidationReport(
                valid_for_inference=False,
                structural_status="INCOMPATIBLE",
                data_quality_status="FAIL",
                distribution_status="NOT_EVALUATED",
                compatibility_tier="STRUCTURALLY_INCOMPATIBLE",
                selected_engine_id=selected_engine_id,
                selected_prediction_cycle=selected_cycle,
                errors=errors,
                warnings=warnings,
                unit_conversions=unit_convs,
                mapping_used=mapping_used,
            )
            return None, rep

        df_mapped["engine_id"] = eid_num.astype(np.int64)
        df_mapped["cycle"] = cyc_num.astype(np.int64)

        available_eids = sorted(int(x) for x in df_mapped["engine_id"].unique().tolist())
        if selected_engine_id is None:
            chosen_eid = available_eids[0]
            if len(available_eids) > 1:
                warnings.append(
                    f"Multiple engines detected ({len(available_eids)} engines: {available_eids[:10]}). "
                    f"Defaulted to Engine #{chosen_eid}; select another engine explicitly if needed."
                )
        else:
            chosen_eid = int(selected_engine_id)
            if chosen_eid not in available_eids:
                errors.append(
                    f"Requested engine_id={chosen_eid} not found in uploaded data "
                    f"(available engine IDs: {available_eids[:20]})."
                )
                rep = EngineValidationReport(
                    valid_for_inference=False,
                    structural_status="INCOMPATIBLE",
                    data_quality_status="FAIL",
                    distribution_status="NOT_EVALUATED",
                    compatibility_tier="STRUCTURALLY_INCOMPATIBLE",
                    selected_engine_id=chosen_eid,
                    selected_prediction_cycle=selected_cycle,
                    available_engine_ids=available_eids,
                    errors=errors,
                    warnings=warnings,
                    unit_conversions=unit_convs,
                    mapping_used=mapping_used,
                )
                return None, rep

        # Strictly isolate ONLY the selected engine (never combine cycles across engines!)
        df_eng = df_mapped[df_mapped["engine_id"] == chosen_eid].copy()

        # 3. Validate numeric values, NaN, and +/-Inf across all 17 required features (NO silent imputation!)
        for col in REQUIRED_BASE_COLS:
            arr = pd.to_numeric(df_eng[col], errors="coerce").values.astype(np.float64)
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            if n_nan > 0:
                errors.append(
                    f"Feature '{col}' ({FEATURE_SPECS[col]['symbol']}) has {n_nan} missing/non-numeric "
                    f"value(s) for Engine #{chosen_eid}. Missing values are NOT silently filled with zeros "
                    f"or averages — provide complete measurements."
                )
            if n_inf > 0:
                errors.append(
                    f"Feature '{col}' ({FEATURE_SPECS[col]['symbol']}) contains {n_inf} infinite (±Inf) "
                    f"value(s) for Engine #{chosen_eid}."
                )
            df_eng[col] = arr

        # 4. Duplicate cycles & chronological ordering
        cyc_vals = df_eng["cycle"].values
        dup_mask = df_eng["cycle"].duplicated(keep=False)
        if dup_mask.any():
            dup_cycles = sorted(set(int(c) for c in df_eng.loc[dup_mask, "cycle"].tolist()))
            errors.append(
                f"Duplicate operating cycle numbers detected for Engine #{chosen_eid}: "
                f"{dup_cycles[:15]}{'...' if len(dup_cycles) > 15 else ''}. "
                "Remove or reconcile duplicate rows before inference."
            )

        if not np.all(np.diff(cyc_vals) > 0) and not dup_mask.any():
            warnings.append(
                f"Operating cycles for Engine #{chosen_eid} were not in strictly ascending order; "
                "sorted chronologically by 'cycle' before causal EMA & window construction."
            )
            df_eng = df_eng.sort_values("cycle").reset_index(drop=True)
        else:
            df_eng = df_eng.sort_values("cycle").reset_index(drop=True)

        max_avail_cycle = int(df_eng["cycle"].max())
        min_avail_cycle = int(df_eng["cycle"].min())

        # Apply causal prediction-cycle truncation BEFORE checking length & OOD (zero future leakage!)
        if selected_cycle is not None:
            sel_cyc = int(selected_cycle)
            if sel_cyc < min_avail_cycle or sel_cyc > max_avail_cycle:
                errors.append(
                    f"Selected prediction cycle {sel_cyc} is outside available range "
                    f"[{min_avail_cycle}, {max_avail_cycle}] for Engine #{chosen_eid}."
                )
            else:
                df_eng = df_eng[df_eng["cycle"] <= sel_cyc].reset_index(drop=True)
        else:
            sel_cyc = max_avail_cycle

        n_cycles = len(df_eng)

        # Check consecutive cycle gaps
        if n_cycles >= 2 and not dup_mask.any():
            diffs = np.diff(df_eng["cycle"].values)
            if np.any(diffs > 1):
                n_gaps = int(np.sum(diffs > 1))
                max_gap = int(np.max(diffs))
                warnings.append(
                    f"Detected {n_gaps} non-consecutive cycle gap(s) (largest jump: +{max_gap} cycles). "
                    "TCN causal convolutions and EMA-10 assume 1-cycle spacing."
                )

        # 5. Minimum historical sequence length check (strictly >= 30 cycles)
        uses_prepad = False
        prepad_note = None
        if n_cycles < min_cycles:
            errors.append(
                f"Insufficient historical sequence length: only {n_cycles} cycle(s) supplied up to "
                f"cycle {sel_cyc} for Engine #{chosen_eid}. The trained FD001 TCN requires at least "
                f"{min_cycles} consecutive historical operating cycles (`min_cycle = 30` during training; "
                f"full unpadded window = {full_window_size} cycles). Cannot predict RUL from a single "
                f"reading or short snippet."
            )
        elif n_cycles < full_window_size:
            uses_prepad = True
            prepad_note = (
                f"{n_cycles} historical cycles supplied (< {full_window_size}). Cycle-0 pre-padding "
                f"will be applied to reach window length {full_window_size}, matching the exact "
                f"training-time methodology (`build_training_windows(..., min_cycle=30)`)."
            )
            warnings.append(prepad_note)

        # If structural errors exist, halt before physical/OOD checks
        if errors:
            rep = EngineValidationReport(
                valid_for_inference=False,
                structural_status="INCOMPATIBLE",
                data_quality_status="FAIL",
                distribution_status="NOT_EVALUATED",
                compatibility_tier="STRUCTURALLY_INCOMPATIBLE",
                selected_engine_id=chosen_eid,
                selected_prediction_cycle=sel_cyc,
                available_engine_ids=available_eids,
                cycles_supplied=n_cycles,
                max_cycle_available=max_avail_cycle,
                uses_trained_prepadding=uses_prepad,
                prepadding_note=prepad_note,
                errors=errors,
                warnings=warnings,
                unit_conversions=unit_convs,
                mapping_used=mapping_used,
            )
            return None, rep

        # 6. Physical plausibility & unit-mismatch checks
        phys_errs, phys_warns = _detect_physical_and_unit_issues(df_eng)
        errors.extend(phys_errs)
        warnings.extend(phys_warns)

        # 7. Distribution / OOD compatibility check against FD001 80-engine training stats
        dist_res: DistributionAssessment = self.dist_validator.assess(df_eng)

        if phys_errs:
            dq_status = "FAIL"
            # Treat unit-mismatch / physically impossible values as OOD/unsupported too
            dist_status = "OUT_OF_DISTRIBUTION"
            tier = "OUT_OF_DISTRIBUTION_UNSUPPORTED"
            valid_inf = False
        elif dist_res.status == "OUT_OF_DISTRIBUTION":
            dq_status = "WARN" if warnings else "PASS"
            dist_status = "OUT_OF_DISTRIBUTION"
            tier = "OUT_OF_DISTRIBUTION_UNSUPPORTED"
            valid_inf = False
            errors.extend(dist_res.trigger_reasons)
        elif dist_res.status == "BORDERLINE_SHIFT":
            dq_status = "WARN"
            dist_status = "BORDERLINE_SHIFT"
            tier = "COMPATIBLE_BORDERLINE_SHIFT"
            valid_inf = bool(allow_borderline)
            warnings.extend(dist_res.trigger_reasons)
        else:
            dq_status = "WARN" if warnings else "PASS"
            dist_status = "IN_DISTRIBUTION"
            tier = "COMPATIBLE_IN_DISTRIBUTION"
            valid_inf = True

        # Ensure exact canonical column order
        ordered_cols = ["engine_id", "cycle"] + REQUIRED_BASE_COLS
        df_clean = df_eng[ordered_cols].copy()

        rep = EngineValidationReport(
            valid_for_inference=valid_inf,
            structural_status="COMPATIBLE",
            data_quality_status=dq_status,
            distribution_status=dist_status,
            compatibility_tier=tier,
            selected_engine_id=chosen_eid,
            selected_prediction_cycle=sel_cyc,
            available_engine_ids=available_eids,
            cycles_supplied=n_cycles,
            max_cycle_available=max_avail_cycle,
            uses_trained_prepadding=uses_prepad,
            prepadding_note=prepad_note,
            errors=errors,
            warnings=warnings,
            unit_conversions=unit_convs,
            mapping_used=mapping_used,
            distribution_assessment=dist_res.to_dict(),
        )
        return df_clean if valid_inf else None, rep
