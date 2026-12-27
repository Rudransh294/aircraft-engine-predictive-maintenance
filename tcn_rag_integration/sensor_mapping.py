#!/opt/anaconda3/bin/python3
"""
sensor_mapping.py — C-MAPSS FD001 Feature Specification, Sensor Mapping & Unit Conversion
=========================================================================================
Defines the exact 17 required input features (2 operational settings + 15 active sensors)
extracted from `tcn_optimized/best_tcn_v2_config.json` and verified against NASA C-MAPSS
Table II.2 (Remadna 2022–2023, `pdm_00071`/`pdm_00072`).

Key safety guarantees:
  1. Never silently assumes similarly named custom columns from arbitrary engine
     architectures are equivalent — any non-exact alias is flagged with
     `requires_confirmation=True` and must be confirmed by the user.
  2. Unit conversion is performed ONLY when both source and target units are
     explicitly known and physically compatible; incompatible units raise ValueError.
  3. Preserves exact training feature ordering (`REQUIRED_BASE_COLS`).
"""

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Exact ordered 17 base features required by the trained FD001 TCN v2 / Ensemble models
# (Extracted directly from tcn_optimized/best_tcn_v2_config.json)
REQUIRED_BASE_COLS: List[str] = [
    "setting_1",
    "setting_2",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]

REQUIRED_META_COLS: List[str] = ["engine_id", "cycle"]
TEMPLATE_ORDERED_COLS: List[str] = REQUIRED_META_COLS + REQUIRED_BASE_COLS

# Complete verified specification for each required feature (NASA C-MAPSS Table II.2)
FEATURE_SPECS: Dict[str, Dict[str, Any]] = {
    "setting_1": {
        "canonical": "setting_1",
        "symbol": "alt",
        "short_code": "OS1",
        "description": "Operational setting 1 — Altitude (FD001 sea-level deviation)",
        "unit": "ft",
        "unit_family": "altitude",
        "subsystem": "Operating Condition",
        "plausible_range": (-1000.0, 60000.0),
        "exact_aliases": ["setting_1", "op_setting_1", "os1", "setting1"],
        "ambiguous_aliases": ["alt", "altitude", "pressure_altitude"],
    },
    "setting_2": {
        "canonical": "setting_2",
        "symbol": "Mach",
        "short_code": "OS2",
        "description": "Operational setting 2 — Mach number (FD001 sea-level static)",
        "unit": "-",
        "unit_family": "dimensionless",
        "subsystem": "Operating Condition",
        "plausible_range": (-0.05, 1.5),
        "exact_aliases": ["setting_2", "op_setting_2", "os2", "setting2"],
        "ambiguous_aliases": ["mach", "mach_number", "mn"],
    },
    "sensor_2": {
        "canonical": "sensor_2",
        "symbol": "T24",
        "short_code": "S2",
        "description": "Total temperature at LPC outlet",
        "unit": "°R",
        "unit_family": "temperature",
        "subsystem": "Low-Pressure Compressor (LPC)",
        "plausible_range": (350.0, 1200.0),
        "exact_aliases": ["sensor_2", "s2", "t24", "sensor2"],
        "ambiguous_aliases": ["lpc_outlet_temp", "lpc_outlet_temperature", "lpc_temp", "t_lpc_out"],
    },
    "sensor_3": {
        "canonical": "sensor_3",
        "symbol": "T30",
        "short_code": "S3",
        "description": "Total temperature at HPC outlet",
        "unit": "°R",
        "unit_family": "temperature",
        "subsystem": "High-Pressure Compressor (HPC)",
        "plausible_range": (800.0, 2600.0),
        "exact_aliases": ["sensor_3", "s3", "t30", "sensor3"],
        "ambiguous_aliases": ["hpc_outlet_temp", "hpc_outlet_temperature", "hpc_temp", "compressor_discharge_temp", "t3"],
    },
    "sensor_4": {
        "canonical": "sensor_4",
        "symbol": "T50",
        "short_code": "S4",
        "description": "Total temperature at LPT outlet (EGT proxy)",
        "unit": "°R",
        "unit_family": "temperature",
        "subsystem": "Low-Pressure Turbine (LPT) / Exhaust",
        "plausible_range": (800.0, 2600.0),
        "exact_aliases": ["sensor_4", "s4", "t50", "sensor4"],
        "ambiguous_aliases": ["lpt_outlet_temp", "lpt_outlet_temperature", "egt", "exhaust_gas_temperature", "t5"],
    },
    "sensor_6": {
        "canonical": "sensor_6",
        "symbol": "P15",
        "short_code": "S6",
        "description": "Total pressure in bypass-duct",
        "unit": "psia",
        "unit_family": "pressure",
        "subsystem": "Fan / Bypass Duct",
        "plausible_range": (1.0, 100.0),
        "exact_aliases": ["sensor_6", "s6", "p15", "sensor6"],
        "ambiguous_aliases": ["bypass_duct_pressure", "bypass_pressure", "fan_duct_pressure"],
    },
    "sensor_7": {
        "canonical": "sensor_7",
        "symbol": "P30",
        "short_code": "S7",
        "description": "Total pressure at HPC outlet",
        "unit": "psia",
        "unit_family": "pressure",
        "subsystem": "High-Pressure Compressor (HPC)",
        "plausible_range": (50.0, 1500.0),
        "exact_aliases": ["sensor_7", "s7", "p30", "sensor7"],
        "ambiguous_aliases": ["hpc_outlet_pressure", "hpc_total_pressure", "cdp", "compressor_discharge_pressure", "p3"],
    },
    "sensor_8": {
        "canonical": "sensor_8",
        "symbol": "Nf",
        "short_code": "S8",
        "description": "Physical fan speed",
        "unit": "rpm",
        "unit_family": "speed",
        "subsystem": "Fan / Low-Pressure Spool",
        "plausible_range": (500.0, 15000.0),
        "exact_aliases": ["sensor_8", "s8", "nf", "sensor8"],
        "ambiguous_aliases": ["physical_fan_speed", "fan_speed", "n1", "lp_rotor_speed"],
    },
    "sensor_9": {
        "canonical": "sensor_9",
        "symbol": "Nc",
        "short_code": "S9",
        "description": "Physical core speed",
        "unit": "rpm",
        "unit_family": "speed",
        "subsystem": "Core / High-Pressure Spool",
        "plausible_range": (2000.0, 30000.0),
        "exact_aliases": ["sensor_9", "s9", "nc", "sensor9"],
        "ambiguous_aliases": ["physical_core_speed", "core_speed", "n2", "hp_rotor_speed"],
    },
    "sensor_11": {
        "canonical": "sensor_11",
        "symbol": "Ps30",
        "short_code": "S11",
        "description": "Static pressure at HPC outlet",
        "unit": "psia",
        "unit_family": "pressure",
        "subsystem": "High-Pressure Compressor (HPC)",
        "plausible_range": (10.0, 1000.0),
        "exact_aliases": ["sensor_11", "s11", "ps30", "sensor11"],
        "ambiguous_aliases": ["hpc_outlet_static_pressure", "hpc_static_pressure", "ps3", "static_cdp"],
    },
    "sensor_12": {
        "canonical": "sensor_12",
        "symbol": "phi",
        "short_code": "S12",
        "description": "Ratio of fuel flow to Ps30",
        "unit": "pps/psi",
        "unit_family": "fuel_pressure_ratio",
        "subsystem": "Fuel / Combustion System",
        "plausible_range": (50.0, 1500.0),
        "exact_aliases": ["sensor_12", "s12", "phi", "sensor12"],
        "ambiguous_aliases": ["fuel_flow_ps30_ratio", "fuel_to_ps30_ratio", "fuel_pressure_ratio"],
    },
    "sensor_13": {
        "canonical": "sensor_13",
        "symbol": "NRf",
        "short_code": "S13",
        "description": "Corrected fan speed",
        "unit": "rpm",
        "unit_family": "speed",
        "subsystem": "Fan / Low-Pressure Spool",
        "plausible_range": (500.0, 15000.0),
        "exact_aliases": ["sensor_13", "s13", "nrf", "sensor13"],
        "ambiguous_aliases": ["corrected_fan_speed", "n1_corrected", "n1c"],
    },
    "sensor_14": {
        "canonical": "sensor_14",
        "symbol": "NRc",
        "short_code": "S14",
        "description": "Corrected core speed",
        "unit": "rpm",
        "unit_family": "speed",
        "subsystem": "Core / High-Pressure Spool",
        "plausible_range": (2000.0, 30000.0),
        "exact_aliases": ["sensor_14", "s14", "nrc", "sensor14"],
        "ambiguous_aliases": ["corrected_core_speed", "n2_corrected", "n2c"],
    },
    "sensor_15": {
        "canonical": "sensor_15",
        "symbol": "BPR",
        "short_code": "S15",
        "description": "Bypass ratio",
        "unit": "-",
        "unit_family": "dimensionless",
        "subsystem": "Fan / Bypass Duct",
        "plausible_range": (0.1, 25.0),
        "exact_aliases": ["sensor_15", "s15", "bpr", "sensor15"],
        "ambiguous_aliases": ["bypass_ratio", "fan_bypass_ratio"],
    },
    "sensor_17": {
        "canonical": "sensor_17",
        "symbol": "htBleed",
        "short_code": "S17",
        "description": "Bleed enthalpy",
        "unit": "-",
        "unit_family": "dimensionless",
        "subsystem": "Compressor Bleed Air System",
        "plausible_range": (100.0, 1000.0),
        "exact_aliases": ["sensor_17", "s17", "htbleed", "sensor17"],
        "ambiguous_aliases": ["bleed_enthalpy", "compressor_bleed_enthalpy"],
    },
    "sensor_20": {
        "canonical": "sensor_20",
        "symbol": "W31",
        "short_code": "S20",
        "description": "HPT coolant bleed airflow",
        "unit": "lbm/s",
        "unit_family": "mass_flow",
        "subsystem": "High-Pressure Turbine (HPT) Cooling",
        "plausible_range": (1.0, 200.0),
        "exact_aliases": ["sensor_20", "s20", "w31", "sensor20"],
        "ambiguous_aliases": ["hpt_coolant_bleed", "hpt_cooling_bleed", "hpt_bleed_flow"],
    },
    "sensor_21": {
        "canonical": "sensor_21",
        "symbol": "W32",
        "short_code": "S21",
        "description": "LPT coolant bleed airflow",
        "unit": "lbm/s",
        "unit_family": "mass_flow",
        "subsystem": "Low-Pressure Turbine (LPT) Cooling",
        "plausible_range": (1.0, 200.0),
        "exact_aliases": ["sensor_21", "s21", "w32", "sensor21"],
        "ambiguous_aliases": ["lpt_coolant_bleed", "lpt_cooling_bleed", "lpt_bleed_flow"],
    },
}

META_ALIASES: Dict[str, Dict[str, List[str]]] = {
    "engine_id": {
        "exact": ["engine_id", "unit_id", "unit_number", "unit", "engine"],
        "ambiguous": ["id", "asset_id", "serial_number", "esn"],
    },
    "cycle": {
        "exact": ["cycle", "time_cycles", "cycles", "time_in_cycles", "operating_cycle"],
        "ambiguous": ["time", "step", "t", "flight_cycle"],
    },
}

# ── Physically Compatible Unit Conversions ────────────────────────────────────

# Map: (unit_family, source_unit_normalized) -> (display_label, converter_fn_to_target)
UNIT_CONVERTERS: Dict[str, Dict[str, Tuple[str, Callable[[np.ndarray], np.ndarray]]]] = {
    "temperature": {
        "r":     ("°R (Rankine — C-MAPSS native)", lambda x: x),
        "deg_r": ("°R (Rankine — C-MAPSS native)", lambda x: x),
        "°r":    ("°R (Rankine — C-MAPSS native)", lambda x: x),
        "rankine": ("°R (Rankine — C-MAPSS native)", lambda x: x),
        "f":     ("°F (Fahrenheit -> °R)", lambda x: x + 459.67),
        "deg_f": ("°F (Fahrenheit -> °R)", lambda x: x + 459.67),
        "°f":    ("°F (Fahrenheit -> °R)", lambda x: x + 459.67),
        "fahrenheit": ("°F (Fahrenheit -> °R)", lambda x: x + 459.67),
        "k":     ("K (Kelvin -> °R)", lambda x: x * 1.8),
        "kelvin": ("K (Kelvin -> °R)", lambda x: x * 1.8),
        "c":     ("°C (Celsius -> °R)", lambda x: (x + 273.15) * 1.8),
        "deg_c": ("°C (Celsius -> °R)", lambda x: (x + 273.15) * 1.8),
        "°c":    ("°C (Celsius -> °R)", lambda x: (x + 273.15) * 1.8),
        "celsius": ("°C (Celsius -> °R)", lambda x: (x + 273.15) * 1.8),
    },
    "pressure": {
        "psia": ("psia (C-MAPSS native)", lambda x: x),
        "psi":  ("psi (treated as psia)", lambda x: x),
        "kpa":  ("kPa (-> psia)", lambda x: x * 0.1450377377),
        "bar":  ("bar (-> psia)", lambda x: x * 14.50377377),
        "pa":   ("Pa (-> psia)", lambda x: x * 0.0001450377),
        "atm":  ("atm (-> psia)", lambda x: x * 14.6959488),
    },
    "speed": {
        "rpm":   ("rpm (C-MAPSS native)", lambda x: x),
        "rad/s": ("rad/s (-> rpm)", lambda x: x * (60.0 / (2.0 * math.pi))),
        "hz":    ("Hz (-> rpm)", lambda x: x * 60.0),
    },
    "mass_flow": {
        "lbm/s": ("lbm/s (C-MAPSS native)", lambda x: x),
        "lb/s":  ("lb/s (C-MAPSS native)", lambda x: x),
        "kg/s":  ("kg/s (-> lbm/s)", lambda x: x * 2.2046226218),
    },
    "altitude": {
        "ft": ("ft (C-MAPSS native)", lambda x: x),
        "m":  ("m (-> ft)", lambda x: x * 3.280839895),
    },
    "fuel_pressure_ratio": {
        "pps/psi": ("pps/psi (C-MAPSS native)", lambda x: x),
    },
    "dimensionless": {
        "-":             ("Dimensionless (C-MAPSS native)", lambda x: x),
        "dimensionless": ("Dimensionless (C-MAPSS native)", lambda x: x),
        "ratio":         ("Dimensionless (C-MAPSS native)", lambda x: x),
    },
}

# Dropdown-friendly unit choices per family
SUPPORTED_UNITS_BY_FAMILY: Dict[str, List[str]] = {
    "temperature": ["°R", "°C", "K", "°F"],
    "pressure": ["psia", "kPa", "bar", "Pa"],
    "speed": ["rpm", "rad/s", "Hz"],
    "mass_flow": ["lbm/s", "kg/s"],
    "altitude": ["ft", "m"],
    "fuel_pressure_ratio": ["pps/psi"],
    "dimensionless": ["-"],
}


def _norm_col(name: str) -> str:
    s = str(name).strip().lower()
    # Strip trailing parenthetical unit annotations like "HPC outlet temperature (°C)"
    s_no_unit = re.sub(r"\s*\([^)]*\)\s*", " ", s)
    s_clean = re.sub(r"[^a-z0-9]+", "_", s_no_unit).strip("_")
    return s_clean


def _extract_unit_hint(col_name: str) -> Optional[str]:
    """Extract parenthetical unit hint like '(°C)' or '(kPa)' if present."""
    m = re.search(r"\(([^)]+)\)", str(col_name))
    if not m:
        return None
    raw = m.group(1).strip()
    low = raw.lower().replace(" ", "")
    for fam_map in UNIT_CONVERTERS.values():
        if low in fam_map:
            return raw
    return None


@dataclass
class ColumnMappingSuggestion:
    target_feature: str
    symbol: str
    description: str
    expected_unit: str
    unit_family: str
    matched_column: Optional[str]
    match_type: str  # "exact" | "ambiguous_alias" | "unmatched"
    requires_confirmation: bool
    detected_unit_hint: Optional[str] = None
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def suggest_column_mapping(columns: List[str]) -> Dict[str, Any]:
    """
    Analyze uploaded CSV headers and suggest mappings to C-MAPSS FD001 features.
    Distinguishes exact C-MAPSS column matches from ambiguous custom names
    (`requires_confirmation=True`) and missing columns (`unmatched`).
    """
    norm_to_orig: Dict[str, str] = {}
    for c in columns:
        nc = _norm_col(c)
        if nc and nc not in norm_to_orig:
            norm_to_orig[nc] = c

    used_cols = set()
    suggestions: List[ColumnMappingSuggestion] = []

    # 1. Meta columns: engine_id, cycle
    for meta_key in REQUIRED_META_COLS:
        matched = None
        mtype = "unmatched"
        req_conf = False
        reason = "Not found in uploaded columns."
        for alias in META_ALIASES[meta_key]["exact"]:
            if alias in norm_to_orig and norm_to_orig[alias] not in used_cols:
                matched = norm_to_orig[alias]
                mtype = "exact"
                reason = f"Exact metadata column match ('{matched}')."
                break
        if matched is None:
            for alias in META_ALIASES[meta_key]["ambiguous"]:
                if alias in norm_to_orig and norm_to_orig[alias] not in used_cols:
                    matched = norm_to_orig[alias]
                    mtype = "ambiguous_alias"
                    req_conf = True
                    reason = (
                        f"Suggested alias '{matched}' for '{meta_key}'. "
                        "Confirm this column represents the exact metadata field."
                    )
                    break
        if matched is not None:
            used_cols.add(matched)
        suggestions.append(
            ColumnMappingSuggestion(
                target_feature=meta_key,
                symbol="ID" if meta_key == "engine_id" else "t",
                description="Engine identifier" if meta_key == "engine_id" else "Consecutive operating cycle number",
                expected_unit="integer",
                unit_family="metadata",
                matched_column=matched,
                match_type=mtype,
                requires_confirmation=req_conf,
                reason=reason,
            )
        )

    # 2. Required 17 TCN features
    for feat in REQUIRED_BASE_COLS:
        spec = FEATURE_SPECS[feat]
        matched = None
        mtype = "unmatched"
        req_conf = False
        reason = f"Required TCN feature '{feat}' ({spec['symbol']}) not found."
        unit_hint = None

        # Pass A: exact canonical / symbol / short code
        for alias in spec["exact_aliases"]:
            if alias in norm_to_orig and norm_to_orig[alias] not in used_cols:
                matched = norm_to_orig[alias]
                mtype = "exact"
                unit_hint = _extract_unit_hint(matched)
                if unit_hint and unit_hint.lower().replace(" ", "") != spec["unit"].lower():
                    req_conf = True
                    reason = (
                        f"Matched '{matched}', but header unit hint '{unit_hint}' differs from "
                        f"C-MAPSS native unit '{spec['unit']}'. Confirm unit conversion."
                    )
                else:
                    reason = f"Exact C-MAPSS match ('{matched}')."
                break

        # Pass B: ambiguous descriptive aliases -> MUST require user confirmation
        if matched is None:
            for alias in spec["ambiguous_aliases"]:
                if alias in norm_to_orig and norm_to_orig[alias] not in used_cols:
                    matched = norm_to_orig[alias]
                    mtype = "ambiguous_alias"
                    req_conf = True
                    unit_hint = _extract_unit_hint(matched)
                    reason = (
                        f"Suggested custom mapping '{matched}' -> {feat} ({spec['symbol']}: "
                        f"{spec['description']}). Confirm physical equivalence and unit ('{spec['unit']}')."
                    )
                    break

        if matched is not None:
            used_cols.add(matched)

        suggestions.append(
            ColumnMappingSuggestion(
                target_feature=feat,
                symbol=spec["symbol"],
                description=spec["description"],
                expected_unit=spec["unit"],
                unit_family=spec["unit_family"],
                matched_column=matched,
                match_type=mtype,
                requires_confirmation=req_conf,
                detected_unit_hint=unit_hint,
                reason=reason,
            )
        )

    unmatched = [s.target_feature for s in suggestions if s.match_type == "unmatched"]
    ambiguous = [s.target_feature for s in suggestions if s.requires_confirmation]
    return {
        "uploaded_columns": list(columns),
        "suggestions": [s.to_dict() for s in suggestions],
        "unmatched_features": unmatched,
        "ambiguous_features": ambiguous,
        "all_exact": (len(unmatched) == 0 and len(ambiguous) == 0),
        "requires_user_confirmation": len(ambiguous) > 0,
    }


def convert_feature_units(
    values: np.ndarray,
    feature_name: str,
    source_unit: Optional[str],
) -> Tuple[np.ndarray, Optional[str]]:
    """
    Convert `values` from `source_unit` into the C-MAPSS native unit for
    `feature_name`. Raises ValueError if `source_unit` is physically incompatible.
    Returns `(converted_array, conversion_note_or_None)`.
    """
    if feature_name not in FEATURE_SPECS:
        return values, None
    spec = FEATURE_SPECS[feature_name]
    native_unit = spec["unit"]
    if source_unit is None or str(source_unit).strip() == "":
        return values, None

    norm_u = str(source_unit).strip().lower().replace(" ", "")
    fam = spec["unit_family"]
    fam_map = UNIT_CONVERTERS.get(fam, {})

    if norm_u not in fam_map:
        allowed = SUPPORTED_UNITS_BY_FAMILY.get(fam, [native_unit])
        raise ValueError(
            f"Incompatible unit '{source_unit}' for {feature_name} ({spec['symbol']}: "
            f"{spec['description']}). Expected unit family '{fam}' ({', '.join(allowed)}; "
            f"C-MAPSS native: '{native_unit}')."
        )

    label, fn = fam_map[norm_u]
    arr = np.asarray(values, dtype=np.float64)
    converted = fn(arr)
    if norm_u in (native_unit.lower(), "r", "deg_r", "rankine", "psia", "rpm", "lbm/s", "lb/s", "ft", "pps/psi", "-", "dimensionless"):
        return converted, None
    return converted, f"{feature_name} ({spec['symbol']}): converted {label}"


def apply_mapping_and_units(
    df_raw: pd.DataFrame,
    column_mapping: Optional[Dict[str, str]] = None,
    unit_overrides: Optional[Dict[str, str]] = None,
    confirmed_ambiguous: Optional[List[str]] = None,
    default_engine_id: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Apply explicit or auto-exact column mapping + verified unit conversions and
    return a normalized DataFrame with canonical columns `['engine_id', 'cycle'] + REQUIRED_BASE_COLS`
    (or partial columns + structured errors if incomplete/unconfirmed).

    `column_mapping`: dict mapping `{target_canonical_feature: source_csv_column_name}`.
    """
    errors: List[str] = []
    warnings: List[str] = []
    conversions_applied: List[str] = []
    confirmed_set = set(confirmed_ambiguous or [])
    mapping_used: Dict[str, str] = {}

    auto = suggest_column_mapping(list(df_raw.columns))
    auto_by_target = {s["target_feature"]: s for s in auto["suggestions"]}

    # Determine final target -> source mapping
    explicit = column_mapping or {}
    for target in TEMPLATE_ORDERED_COLS:
        if target in explicit and explicit[target]:
            src = str(explicit[target]).strip()
            if src not in df_raw.columns:
                errors.append(
                    f"Mapped source column '{src}' for '{target}' does not exist in uploaded data."
                )
            else:
                mapping_used[target] = src
        else:
            s = auto_by_target[target]
            if s["match_type"] == "exact":
                mapping_used[target] = s["matched_column"]
                if s["requires_confirmation"] and target not in confirmed_set and not (unit_overrides and target in unit_overrides):
                    errors.append(
                        f"Column '{s['matched_column']}' for '{target}' has a unit hint "
                        f"('{s['detected_unit_hint']}') that differs from native '{s['expected_unit']}'. "
                        "Explicitly confirm the source unit before running inference."
                    )
            elif s["match_type"] == "ambiguous_alias":
                if target in confirmed_set:
                    mapping_used[target] = s["matched_column"]
                    warnings.append(
                        f"User confirmed custom sensor mapping: '{s['matched_column']}' -> "
                        f"{target} ({s['symbol']})."
                    )
                else:
                    errors.append(
                        f"Ambiguous sensor mapping detected: '{s['matched_column']}' -> "
                        f"'{target}' ({s['symbol']}: {s['description']}). "
                        "Explicit user confirmation is required before using this column."
                    )
            else:
                if target == "engine_id" and default_engine_id is not None:
                    warnings.append(
                        f"No 'engine_id' column supplied; assigned single-engine ID={default_engine_id}."
                    )
                else:
                    errors.append(
                        f"Missing required column for '{target}' "
                        f"({s['symbol']}: {s['description']}, expected unit: {s['expected_unit']})."
                    )

    # Check duplicate source columns mapped to two distinct targets
    seen_src: Dict[str, str] = {}
    for tgt, src in mapping_used.items():
        if src in seen_src:
            errors.append(
                f"Source column '{src}' cannot be mapped to both '{seen_src[src]}' and '{tgt}'."
            )
        seen_src[src] = tgt

    # Assemble canonical DataFrame without fabricating missing columns
    out_cols: Dict[str, Any] = {}
    if "engine_id" in mapping_used:
        out_cols["engine_id"] = df_raw[mapping_used["engine_id"]].values
    elif default_engine_id is not None:
        out_cols["engine_id"] = np.full(len(df_raw), int(default_engine_id), dtype=np.int64)

    if "cycle" in mapping_used:
        out_cols["cycle"] = df_raw[mapping_used["cycle"]].values

    unit_overrides = unit_overrides or {}
    for feat in REQUIRED_BASE_COLS:
        if feat not in mapping_used:
            continue
        raw_series = pd.to_numeric(df_raw[mapping_used[feat]], errors="coerce")
        if raw_series.isna().any():
            n_bad = int(raw_series.isna().sum())
            # Keep NaNs intact so engine_input_validator reports them clearly (never zero-fill!)
            out_cols[feat] = raw_series.values
            continue
        vals = raw_series.values.astype(np.float64)
        src_u = unit_overrides.get(feat)
        if src_u is None:
            # Also check if header carried an explicit unit hint and user confirmed
            hint = _extract_unit_hint(mapping_used[feat])
            if hint and feat in confirmed_set:
                src_u = hint
        try:
            conv_vals, conv_note = convert_feature_units(vals, feat, src_u)
            out_cols[feat] = conv_vals
            if conv_note:
                conversions_applied.append(conv_note)
        except ValueError as exc:
            errors.append(str(exc))
            out_cols[feat] = vals

    df_mapped = pd.DataFrame(out_cols)
    info = {
        "mapping_used": mapping_used,
        "conversions_applied": conversions_applied,
        "errors": errors,
        "warnings": warnings,
        "auto_suggestion": auto,
    }
    return df_mapped, info


def get_feature_specification_table() -> List[Dict[str, Any]]:
    """Return ordered metadata for UI display, manual entry table, and documentation."""
    rows = []
    for idx, feat in enumerate(REQUIRED_BASE_COLS, 1):
        sp = FEATURE_SPECS[feat]
        rows.append({
            "order": idx,
            "feature": feat,
            "symbol": sp["symbol"],
            "short_code": sp["short_code"],
            "description": sp["description"],
            "unit": sp["unit"],
            "unit_family": sp["unit_family"],
            "supported_units": SUPPORTED_UNITS_BY_FAMILY.get(sp["unit_family"], [sp["unit"]]),
            "subsystem": sp["subsystem"],
            "plausible_range": list(sp["plausible_range"]),
        })
    return rows
