#!/opt/anaconda3/bin/python3
"""
distribution_validator.py — Out-of-Distribution (OOD) Detector for FD001 TCN
============================================================================
Computes and caches statistical reference profiles strictly from the 80 FD001
training engines (`train_FD001.txt`, `rng=2026`, `perm[:80]`) used to train
the Phase 2 TCN Ensemble (`tcn_w40.pth`, `tcn_w60.pth`).

Evaluates 5 complementary OOD criteria:
  1. Operating-condition compatibility (`setting_1`, `setting_2` sea-level FD001).
  2. Per-feature training range checks (out-of-range fraction across all 17 features).
  3. Standardized deviation checks (`max |z|` on continuous features).
  4. Multivariate Mahalanobis distance (`mean` and `p95` across the 16 continuous
     features, regularized covariance matrix).
  5. Per-sensor distribution mean/std comparison against training baseline.

Thresholds are empirically calibrated on `train_80` and validated against held-out
`cal_20` (n=20), `test_FD001` (n=100), `test_FD003` (n=100, HPC+Fan OOD), and
`test_FD002` (n=259, 6-operating-condition OOD).

Distinguishes:
  - IN_DISTRIBUTION     : Consistent with FD001 training distribution.
  - BORDERLINE_SHIFT    : Moderate deviation; prediction allowed only with warning.
  - OUT_OF_DISTRIBUTION : Substantial mismatch; prediction withheld by default.
"""

from dataclasses import asdict, dataclass, field
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_TCN_OPT = os.path.join(_PROJ, "tcn_optimized")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if _TCN_OPT not in sys.path:
    sys.path.insert(0, _TCN_OPT)

from sensor_mapping import FEATURE_SPECS, REQUIRED_BASE_COLS
from tcn_core import DATA_DIR, RAW_COLUMNS, SUBSET

STATS_CACHE_PATH = os.path.join(_HERE, "fd001_training_distribution_stats.json")

# Binary-valued FD001 sensor (takes only 21.60 / 21.61 in FD001; std=0.0014)
# Checked via exact range bounds rather than continuous Mahalanobis/z-score.
DISCRETE_SENSORS = {"sensor_6"}
CONTINUOUS_COLS: List[str] = [c for c in REQUIRED_BASE_COLS if c not in DISCRETE_SENSORS]

# Empirically validated thresholds (see custom_engine_validation_report.md):
# - Held-out cal_20 (n=20):    maha_mean max=4.57, maha_p95 max=7.14, oor_frac max=0.0008
# - Held-out test_FD001 (100): maha_mean max=4.25, maha_p95 max=5.37, oor_frac max=0.0039
# - OOD test_FD003 (n=100):    maha_mean p95=16.61, maha_p95 p95=40.69
# - OOD test_FD002 (n=259):    maha_mean p95=15960.9, oor_frac p95=0.8558
OOD_THRESHOLDS = {
    "op_setting_1_in_dist_max_abs": 0.015,
    "op_setting_1_ood_max_abs": 0.050,
    "op_setting_2_in_dist_max_abs": 0.002,
    "op_setting_2_ood_max_abs": 0.010,
    "maha_mean_in_dist": 6.0,
    "maha_mean_ood": 12.0,
    "maha_p95_in_dist": 10.0,
    "maha_p95_ood": 18.0,
    "cont_max_z_in_dist": 10.0,
    "cont_max_z_ood": 15.0,
    "oor_frac_in_dist": 0.05,
    "oor_frac_ood": 0.20,
    "sensor_6_allowed_range": [21.40, 21.80],
}


@dataclass
class DistributionAssessment:
    status: str  # "IN_DISTRIBUTION" | "BORDERLINE_SHIFT" | "OUT_OF_DISTRIBUTION"
    prediction_allowed: bool
    summary: str
    operating_condition_compatible: bool
    maha_mean: float
    maha_p95: float
    cont_max_abs_z: float
    out_of_range_fraction: float
    thresholds_used: Dict[str, Any] = field(default_factory=dict)
    trigger_reasons: List[str] = field(default_factory=list)
    deviating_features: List[Dict[str, Any]] = field(default_factory=list)
    sensor_distribution_comparison: List[Dict[str, Any]] = field(default_factory=list)
    scope_disclosure: str = (
        "This TCN was trained exclusively on simulated NASA C-MAPSS FD001 turbofan "
        "degradation trajectories (single sea-level operating condition, HPC fault mode) "
        "and has NOT been universally validated for arbitrary real-world aero engines."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_and_save_training_stats(
    data_dir: Optional[str] = None,
    out_path: str = STATS_CACHE_PATH,
) -> Dict[str, Any]:
    """
    Compute reference statistics strictly from the exact 80 training engines
    (`rng=2026`, `perm[:80]`) used in Phase 2 (`run_phase9_10_final.py`).
    """
    ddir = data_dir or DATA_DIR
    df_tr = pd.read_csv(
        os.path.join(ddir, f"train_{SUBSET}.txt"),
        sep=r"\s+",
        header=None,
        names=RAW_COLUMNS,
        usecols=range(26),
    )
    all_eids = sorted(df_tr["engine_id"].unique().tolist())
    perm = np.random.default_rng(2026).permutation(all_eids).tolist()
    tr_eids = perm[:80]
    df_tr80 = df_tr[df_tr["engine_id"].isin(tr_eids)]

    per_feature: Dict[str, Dict[str, float]] = {}
    for col in REQUIRED_BASE_COLS:
        vals = df_tr80[col].values.astype(np.float64)
        per_feature[col] = {
            "min": round(float(np.min(vals)), 6),
            "p01": round(float(np.percentile(vals, 1)), 6),
            "p05": round(float(np.percentile(vals, 5)), 6),
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(max(np.std(vals), 1e-6)), 6),
            "p95": round(float(np.percentile(vals, 95)), 6),
            "p99": round(float(np.percentile(vals, 99)), 6),
            "max": round(float(np.max(vals)), 6),
        }

    # Regularized inverse covariance on standardized continuous features
    mu = np.array([per_feature[c]["mean"] for c in CONTINUOUS_COLS], dtype=np.float64)
    sd = np.array([per_feature[c]["std"] for c in CONTINUOUS_COLS], dtype=np.float64)
    Z_tr = (df_tr80[CONTINUOUS_COLS].values.astype(np.float64) - mu) / sd
    cov = np.cov(Z_tr, rowvar=False) + np.eye(len(CONTINUOUS_COLS)) * 1e-3
    inv_cov = np.linalg.inv(cov)

    payload = {
        "dataset": f"NASA C-MAPSS train_{SUBSET} (exact 80-engine training split, rng=2026)",
        "n_training_engines": len(tr_eids),
        "n_training_rows": int(len(df_tr80)),
        "base_cols": REQUIRED_BASE_COLS,
        "continuous_cols": CONTINUOUS_COLS,
        "per_feature": per_feature,
        "continuous_inv_cov": inv_cov.tolist(),
        "thresholds": OOD_THRESHOLDS,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


class FD001DistributionValidator:
    """
    Reusable OOD detector backed by cached FD001 80-engine training statistics.
    """

    def __init__(self, stats_path: str = STATS_CACHE_PATH):
        if os.path.exists(stats_path):
            with open(stats_path, "r", encoding="utf-8") as f:
                self.stats = json.load(f)
        else:
            self.stats = build_and_save_training_stats(out_path=stats_path)

        self.per_feature: Dict[str, Dict[str, float]] = self.stats["per_feature"]
        self.cont_cols: List[str] = list(self.stats["continuous_cols"])
        self.mu_cont = np.array([self.per_feature[c]["mean"] for c in self.cont_cols], dtype=np.float64)
        self.sd_cont = np.array([self.per_feature[c]["std"] for c in self.cont_cols], dtype=np.float64)
        self.inv_cov = np.asarray(self.stats["continuous_inv_cov"], dtype=np.float64)
        self.thresholds = dict(OOD_THRESHOLDS)

    def assess(self, df_engine: pd.DataFrame) -> DistributionAssessment:
        """
        Assess distribution compatibility of a single mapped, validated engine
        DataFrame against the FD001 80-engine training distribution.
        """
        th = self.thresholds
        triggers_ood: List[str] = []
        triggers_warn: List[str] = []

        # 1. Operating condition compatibility (FD001 = single sea-level static condition)
        s1_max = float(np.max(np.abs(df_engine["setting_1"].values.astype(np.float64))))
        s2_max = float(np.max(np.abs(df_engine["setting_2"].values.astype(np.float64))))
        op_compat = True
        if s1_max > th["op_setting_1_ood_max_abs"] or s2_max > th["op_setting_2_ood_max_abs"]:
            op_compat = False
            triggers_ood.append(
                f"Operating conditions incompatible with FD001 sea-level static regime: "
                f"max|setting_1|={s1_max:.4f} (limit {th['op_setting_1_ood_max_abs']}), "
                f"max|setting_2|={s2_max:.4f} (limit {th['op_setting_2_ood_max_abs']}). "
                "Multi-operating-condition flight profiles (e.g., FD002/FD004 or cruise altitude) "
                "are NOT supported by this FD001 checkpoint."
            )
        elif s1_max > th["op_setting_1_in_dist_max_abs"] or s2_max > th["op_setting_2_in_dist_max_abs"]:
            triggers_warn.append(
                f"Mild operating-setting deviation from FD001 sea-level baseline: "
                f"max|setting_1|={s1_max:.4f}, max|setting_2|={s2_max:.4f}."
            )

        # 2. Sensor_6 discrete bypass-pressure range check
        s6_vals = df_engine["sensor_6"].values.astype(np.float64)
        s6_lo, s6_hi = th["sensor_6_allowed_range"]
        if float(np.min(s6_vals)) < s6_lo or float(np.max(s6_vals)) > s6_hi:
            triggers_ood.append(
                f"sensor_6 (P15 bypass pressure) range [{np.min(s6_vals):.3f}, {np.max(s6_vals):.3f}] psia "
                f"lies far outside FD001 training range [21.60, 21.61] psia (allowed [{s6_lo}, {s6_hi}])."
            )

        # 3. Continuous Mahalanobis distance & per-feature standardized deviations
        X_cont = df_engine[self.cont_cols].values.astype(np.float64)
        Z_cont = (X_cont - self.mu_cont) / self.sd_cont
        maha = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", Z_cont, self.inv_cov, Z_cont)))
        maha_mean = float(np.mean(maha))
        maha_p95 = float(np.percentile(maha, 95))
        cont_max_z = float(np.max(np.abs(Z_cont)))

        if maha_mean > th["maha_mean_ood"]:
            triggers_ood.append(
                f"Mean multivariate Mahalanobis distance = {maha_mean:.2f} exceeds OOD threshold "
                f"({th['maha_mean_ood']}; FD001 held-out max ~4.57)."
            )
        elif maha_mean > th["maha_mean_in_dist"]:
            triggers_warn.append(
                f"Elevated mean Mahalanobis distance = {maha_mean:.2f} (in-distribution <= {th['maha_mean_in_dist']})."
            )

        if maha_p95 > th["maha_p95_ood"]:
            triggers_ood.append(
                f"95th-percentile Mahalanobis distance = {maha_p95:.2f} exceeds OOD threshold "
                f"({th['maha_p95_ood']}; FD001 held-out max ~7.14)."
            )
        elif maha_p95 > th["maha_p95_in_dist"]:
            triggers_warn.append(
                f"Elevated 95th-percentile Mahalanobis distance = {maha_p95:.2f} (in-distribution <= {th['maha_p95_in_dist']})."
            )

        if cont_max_z > th["cont_max_z_ood"]:
            triggers_ood.append(
                f"Extreme standardized sensor deviation max|z| = {cont_max_z:.2f} exceeds OOD threshold "
                f"({th['cont_max_z_ood']})."
            )
        elif cont_max_z > th["cont_max_z_in_dist"]:
            triggers_warn.append(
                f"Elevated standardized sensor deviation max|z| = {cont_max_z:.2f} (in-distribution <= {th['cont_max_z_in_dist']})."
            )

        # 4. Per-feature training range & distribution comparisons
        total_cells = 0
        oor_cells = 0
        deviating: List[Dict[str, Any]] = []
        dist_comp: List[Dict[str, Any]] = []

        for col in REQUIRED_BASE_COLS:
            vals = df_engine[col].values.astype(np.float64)
            pf = self.per_feature[col]
            lo, hi = pf["min"], pf["max"]
            # Small 1% margin for sensor_6 discrete tolerance in cell counting
            oor_mask = (vals < lo) | (vals > hi)
            n_oor = int(np.sum(oor_mask))
            oor_rate = float(n_oor / max(1, len(vals)))
            total_cells += len(vals)
            oor_cells += n_oor

            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals))
            max_z = float(np.max(np.abs((vals - pf["mean"]) / pf["std"]))) if col not in DISCRETE_SENSORS else (
                0.0 if (s6_lo <= float(np.min(vals)) and float(np.max(vals)) <= s6_hi) else 99.0
            )
            mean_z = float((mean_v - pf["mean"]) / pf["std"]) if col not in DISCRETE_SENSORS else 0.0

            sp = FEATURE_SPECS[col]
            row_comp = {
                "feature": col,
                "symbol": sp["symbol"],
                "unit": sp["unit"],
                "input_min": round(float(np.min(vals)), 4),
                "input_mean": round(mean_v, 4),
                "input_max": round(float(np.max(vals)), 4),
                "input_std": round(std_v, 4),
                "train_min": round(lo, 4),
                "train_mean": round(pf["mean"], 4),
                "train_max": round(hi, 4),
                "train_std": round(pf["std"], 4),
                "oor_fraction": round(oor_rate, 4),
                "mean_z_shift": round(mean_z, 2),
                "max_abs_z": round(max_z, 2),
            }
            dist_comp.append(row_comp)
            if oor_rate > 0.05 or max_z > 6.0:
                deviating.append(row_comp)

        oor_frac = float(oor_cells / max(1, total_cells))
        if oor_frac > th["oor_frac_ood"]:
            triggers_ood.append(
                f"Out-of-training-range fraction = {oor_frac*100:.1f}% exceeds OOD limit ({th['oor_frac_ood']*100:.0f}%)."
            )
        elif oor_frac > th["oor_frac_in_dist"]:
            triggers_warn.append(
                f"Out-of-training-range fraction = {oor_frac*100:.1f}% exceeds in-distribution threshold ({th['oor_frac_in_dist']*100:.0f}%)."
            )

        deviating.sort(key=lambda r: (r["oor_fraction"], r["max_abs_z"]), reverse=True)

        # Final 3-tier classification
        if triggers_ood:
            status = "OUT_OF_DISTRIBUTION"
            allowed = False
            summary = (
                "Input data differs substantially from the NASA C-MAPSS FD001 training distribution. "
                "RUL prediction is withheld to avoid generating unreliable/unsupported numbers."
            )
            all_reasons = triggers_ood + triggers_warn
        elif triggers_warn:
            status = "BORDERLINE_SHIFT"
            allowed = True
            summary = (
                "Input data is structurally compatible but exhibits moderate statistical shift "
                "relative to the FD001 training distribution. Interpret any predicted RUL cautiously."
            )
            all_reasons = triggers_warn
        else:
            status = "IN_DISTRIBUTION"
            allowed = True
            summary = (
                "Input data is statistically consistent with the NASA C-MAPSS FD001 training "
                "distribution (operating conditions, feature ranges, and multivariate Mahalanobis distance)."
            )
            all_reasons = []

        return DistributionAssessment(
            status=status,
            prediction_allowed=allowed,
            summary=summary,
            operating_condition_compatible=op_compat,
            maha_mean=round(maha_mean, 3),
            maha_p95=round(maha_p95, 3),
            cont_max_abs_z=round(cont_max_z, 3),
            out_of_range_fraction=round(oor_frac, 4),
            thresholds_used=th,
            trigger_reasons=all_reasons,
            deviating_features=deviating[:6],
            sensor_distribution_comparison=dist_comp,
        )
