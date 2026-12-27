#!/opt/anaconda3/bin/python3
"""
tcn_xai.py — Explainable AI (XAI) Attribution Suite for the Optimized TCN Ensemble
===================================================================================
Evaluates and provides real, non-fabricated feature and temporal attribution for
the retained Phase 2 Multi-Window TCN Ensemble (`fd001_ensemble_v2`:
TCN-40 [0.3458] + TCN-60 [0.6542], 17 base features + 17 causal `ema_10`
features = 34 channels, saved `StandardScaler` per member).

Implemented XAI Methods (Task 5):
  1. Integrated Gradients (IG) — Exact PyTorch autograd path integral with
     completeness axiom verification (`|sum(IG) - (f(x) - f(x_base))|`),
     summing paired raw + EMA-10 attributions cleanly back to each physical
     sensor and extracting aligned cycle-level temporal importance.
  2. Coupled Sensor-Wise Feature Ablation (Pipeline-Faithful) — Replaces each
     raw sensor trajectory with its healthy baseline BEFORE recomputing causal
     `ema_10` and scaling, strictly preserving the raw<->EMA mathematical coupling.
  3. Temporal Occlusion Analysis — Slides a contiguous temporal occlusion window
     over the 60-cycle lookback history (recomputing causal `ema_10`) and
     compares true perturbation sensitivity against TCN `TemporalAttention`.
  4. Grouped Sensor KernelSHAP — Uses `shap.KernelExplainer` over the 15 active
     FD001 sensors (with coupled raw+EMA recomputation per coalition) to evaluate
     Shapley attribution accuracy vs. latency tradeoffs.

Strict Epistemic Rule:
  - Model-derived feature attribution measures mathematical sensitivity of the
    TCN ensemble to input perturbations; it is NOT physical proof of a component
    fault, and it may differ substantially from raw statistical sensor drift.
  - NEVER fabricates importance scores; raises/returns unavailable if telemetry
    or model checkpoints are absent.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
torch.set_num_threads(1)

import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, ".."))
_TCN_OPT = os.path.join(_PROJ, "tcn_optimized")
for _p in (_HERE, _TCN_OPT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from custom_engine_inference import CHECKPOINT_REGISTRY, CustomEngineInferencePipeline
from sensor_mapping import FEATURE_SPECS, REQUIRED_BASE_COLS
from tcn_core import apply_causal_features, build_window_at_cycle
from tcn_predictor import FD001_ACTIVE_SENSORS


XAI_DISCLAIMER = (
    "Model-derived XAI attribution quantifies how much each sensor or cycle interval "
    "mathematically shifts the TCN ensemble's RUL estimate on FD001 features; it is NOT "
    "causal proof of a physical engine fault and may differ from raw statistical sensor drift."
)


class TCNEnsembleExplainer:
    """
    Real XAI attribution engine attached to `CustomEngineInferencePipeline`.
    Supports `fd001_ensemble_v2` (default) as well as single-window checkpoints.
    """

    def __init__(self, inference_pipeline: Optional[CustomEngineInferencePipeline] = None):
        self.pipe = inference_pipeline or CustomEngineInferencePipeline()
        self.base_cols: List[str] = list(self.pipe.base_cols)
        self.feature_cols: List[str] = list(self.pipe.feature_cols)
        self.device = self.pipe.device

    def _get_members(self, checkpoint_id: str = "fd001_ensemble_v2"):
        if checkpoint_id not in CHECKPOINT_REGISTRY:
            raise ValueError(f"Unknown checkpoint_id '{checkpoint_id}'")
        ckpt_meta = CHECKPOINT_REGISTRY[checkpoint_id]
        members = []
        for mspec in ckpt_meta["members"]:
            model, scaler = self.pipe._get_member(mspec)
            model.eval()
            members.append({
                "model": model,
                "scaler": scaler,
                "window_size": int(mspec["window_size"]),
                "weight": float(mspec["weight"]),
                "name": f"TCN_{mspec['window_size']}",
            })
        return members

    def _predict_df_batch(
        self,
        dfs: List[pd.DataFrame],
        members: List[Dict[str, Any]],
    ) -> np.ndarray:
        """Run exact pipeline-faithful `ema_10` + `StandardScaler` + ensemble forward pass on a list of engine DataFrames."""
        n_batch = len(dfs)
        out = np.zeros(n_batch, dtype=np.float64)
        # Precompute engineered feature matrices once per df
        fe_mats: List[np.ndarray] = []
        for df_i in dfs:
            df_fe, _ = apply_causal_features(df_i, self.base_cols, feature_mode="ema_10")
            fe_mats.append(df_fe[self.feature_cols].values.astype(np.float64))

        for m in members:
            w = m["window_size"]
            wt = m["weight"]
            scaler = m["scaler"]
            model = m["model"]
            X_arr = np.empty((n_batch, w, len(self.feature_cols)), dtype=np.float32)
            for idx, mat in enumerate(fe_mats):
                scaled = scaler.transform(pd.DataFrame(mat, columns=self.feature_cols)).astype(np.float32)
                X_arr[idx] = build_window_at_cycle(scaled, len(scaled), w)
            with torch.no_grad():
                preds, _ = model(torch.tensor(X_arr, dtype=torch.float32, device=self.device))
                p_np = np.clip(preds.squeeze(-1).cpu().numpy(), 0.0, None)
            out += wt * p_np
        return out

    def _healthy_baseline_values(self, df_clean: pd.DataFrame, n_init: int = 5) -> Dict[str, float]:
        """Compute each feature's initial healthy mean from the engine's first <= n_init cycles."""
        k = min(n_init, len(df_clean))
        return {col: float(df_clean[col].iloc[:k].mean()) for col in self.base_cols}

    def _feature_meta(self, col: str) -> Dict[str, str]:
        spec = FEATURE_SPECS.get(col, {})
        return {
            "feature": col,
            "symbol": spec.get("symbol", col),
            "description": spec.get("description", col),
            "subsystem": spec.get("subsystem", "Unknown"),
            "is_sensor": col.startswith("sensor_"),
        }

    # ── Method 1: Integrated Gradients (Exact PyTorch Autograd) ──────────────

    def compute_integrated_gradients(
        self,
        df_clean: pd.DataFrame,
        checkpoint_id: str = "fd001_ensemble_v2",
        baseline_mode: str = "initial_healthy",
        n_steps: int = 50,
    ) -> Dict[str, Any]:
        """
        Compute exact Integrated Gradients across all ensemble members using
        midpoint Riemann quadrature over `n_steps`. Verifies the completeness
        axiom `|sum(IG) - (f(x) - f(x_base))|` and sums each base feature's raw
        and `ema_10` channel attributions cleanly into one sensor-level score.
        """
        t0 = time.perf_counter()
        members = self._get_members(checkpoint_id)
        df_sorted = df_clean.sort_values("cycle").reset_index(drop=True)
        for _c in self.base_cols:
            df_sorted[_c] = df_sorted[_c].astype(np.float64)
        cycles = df_sorted["cycle"].values
        n_rows = len(df_sorted)
        max_w = max(m["window_size"] for m in members)

        df_fe, _ = apply_causal_features(df_sorted.copy(), self.base_cols, feature_mode="ema_10")

        # Build baseline DataFrame if using initial_healthy
        if baseline_mode == "initial_healthy":
            base_vals = self._healthy_baseline_values(df_sorted, n_init=5)
            df_base = df_sorted.copy()
            for c, v in base_vals.items():
                df_base[c] = v
            df_base_fe, _ = apply_causal_features(df_base, self.base_cols, feature_mode="ema_10")
        elif baseline_mode == "training_mean":
            df_base_fe = None
        else:
            raise ValueError(f"Unsupported baseline_mode '{baseline_mode}'")

        n_base = len(self.base_cols)
        sensor_ig_signed = np.zeros(n_base, dtype=np.float64)
        sensor_ig_raw_part = np.zeros(n_base, dtype=np.float64)
        sensor_ig_ema_part = np.zeros(n_base, dtype=np.float64)
        temporal_ig_signed = np.zeros(max_w, dtype=np.float64)
        temporal_ig_abs = np.zeros(max_w, dtype=np.float64)
        pred_input_total = 0.0
        pred_base_total = 0.0
        attn_by_member: Dict[str, List[float]] = {}

        # Midpoint quadrature alphas in (0, 1)
        alphas = torch.linspace(0.5 / n_steps, 1.0 - 0.5 / n_steps, n_steps, device=self.device).view(-1, 1, 1)

        for m in members:
            model = m["model"]
            scaler = m["scaler"]
            w = m["window_size"]
            wt = m["weight"]

            scaled_x = scaler.transform(df_fe[self.feature_cols]).astype(np.float32)
            x_np = build_window_at_cycle(scaled_x, n_rows, w)
            x_t = torch.tensor(x_np, dtype=torch.float32, device=self.device)  # (W, 34)

            if df_base_fe is not None:
                scaled_b = scaler.transform(df_base_fe[self.feature_cols]).astype(np.float32)
                b_np = build_window_at_cycle(scaled_b, n_rows, w)
                b_t = torch.tensor(b_np, dtype=torch.float32, device=self.device)
            else:
                b_t = torch.zeros_like(x_t)

            with torch.no_grad():
                p_x, attn_x = model(x_t.unsqueeze(0))
                p_b, _ = model(b_t.unsqueeze(0))
                pred_input_total += wt * float(p_x.item())
                pred_base_total += wt * float(p_b.item())
                attn_by_member[m["name"]] = [round(float(v), 5) for v in attn_x.squeeze(0).cpu().numpy()]

            diff = x_t - b_t  # (W, 34)
            interp = (b_t.unsqueeze(0) + alphas * diff.unsqueeze(0)).detach().requires_grad_(True)  # (S, W, 34)
            preds_s, _ = model(interp)  # (S, 1)
            grads = torch.autograd.grad(preds_s.sum(), interp, retain_graph=False, create_graph=False)[0]  # (S, W, 34)
            avg_grads = grads.mean(dim=0)  # (W, 34)
            ig_mat = (diff * avg_grads).detach().cpu().numpy().astype(np.float64)  # (W, 34)

            # Aggregate raw [0..16] + ema10 [17..33] per base feature
            raw_sum = ig_mat[:, :n_base].sum(axis=0)
            ema_sum = ig_mat[:, n_base:].sum(axis=0)
            sensor_ig_raw_part += wt * raw_sum
            sensor_ig_ema_part += wt * ema_sum
            sensor_ig_signed += wt * (raw_sum + ema_sum)

            # Align temporal profile right-justified to the last w cycles of max_w
            offset = max_w - w
            t_signed = ig_mat.sum(axis=1)
            t_abs = np.abs(ig_mat).sum(axis=1)
            temporal_ig_signed[offset:] += wt * t_signed
            temporal_ig_abs[offset:] += wt * t_abs

        delta_f = pred_input_total - pred_base_total
        sum_ig = float(sensor_ig_signed.sum())
        completeness_abs_err = abs(sum_ig - delta_f)
        completeness_rel_err = completeness_abs_err / max(abs(delta_f), 1e-6)

        # Map max_w timeline positions to actual cycle numbers (or pre-padded cycle 1)
        end_cycle = int(cycles[-1])
        win_cycles = [
            int(cycles[max(0, n_rows - max_w + idx)]) if (n_rows - max_w + idx) >= 0 else int(cycles[0])
            for idx in range(max_w)
        ]

        feature_rows: List[Dict[str, Any]] = []
        total_abs_sensor = float(np.sum([abs(sensor_ig_signed[i]) for i, c in enumerate(self.base_cols) if c.startswith("sensor_")]))
        for i, col in enumerate(self.base_cols):
            meta = self._feature_meta(col)
            val = float(sensor_ig_signed[i])
            feature_rows.append({
                **meta,
                "attribution_signed": round(val, 4),
                "attribution_abs": round(abs(val), 4),
                "raw_channel_part": round(float(sensor_ig_raw_part[i]), 4),
                "ema10_channel_part": round(float(sensor_ig_ema_part[i]), 4),
                "relative_share_pct": round(100.0 * abs(val) / max(total_abs_sensor, 1e-9), 2) if meta["is_sensor"] else 0.0,
            })

        sensor_ranked = sorted([r for r in feature_rows if r["is_sensor"]], key=lambda r: r["attribution_abs"], reverse=True)
        pct_sum = round(sum(r["relative_share_pct"] for r in sensor_ranked), 2)
        temporal_profile = [
            {
                "window_pos": idx,
                "cycles_ago": (max_w - 1) - idx,
                "cycle": win_cycles[idx],
                "ig_signed": round(float(temporal_ig_signed[idx]), 4),
                "ig_abs_magnitude": round(float(temporal_ig_abs[idx]), 4),
            }
            for idx in range(max_w)
        ]

        return {
            "method": "integrated_gradients",
            "checkpoint_id": checkpoint_id,
            "baseline_mode": baseline_mode,
            "n_steps": n_steps,
            "current_cycle": end_cycle,
            "pred_rul_input": round(pred_input_total, 4),
            "pred_rul_baseline": round(pred_base_total, 4),
            "delta_rul_from_baseline": round(delta_f, 4),
            "sum_of_attributions": round(sum_ig, 4),
            "completeness_abs_error": round(completeness_abs_err, 5),
            "completeness_rel_error": round(completeness_rel_err, 5),
            "percentage_sum_check": {
                "n_sensors": len(sensor_ranked),
                "sum_pct": pct_sum,
                "abs_error_from_100": round(abs(pct_sum - 100.0), 3) if total_abs_sensor > 1e-9 else 0.0,
                "valid": (abs(pct_sum - 100.0) <= 0.15) if total_abs_sensor > 1e-9 else True,
                "interpretation": "Share of sum(|attribution|) across 15 active sensors — NOT physical fault probability.",
            },
            "sensor_rankings": sensor_ranked,
            "all_features": feature_rows,
            "temporal_profile": temporal_profile,
            "attention_weights": attn_by_member,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "disclaimer": XAI_DISCLAIMER,
        }

    # ── Method 2: Pipeline-Faithful Coupled Sensor-Wise Ablation ─────────────

    def compute_coupled_sensor_ablation(
        self,
        df_clean: pd.DataFrame,
        checkpoint_id: str = "fd001_ensemble_v2",
        baseline_mode: str = "initial_healthy",
    ) -> Dict[str, Any]:
        """
        Replace each raw feature's full sequence with its baseline value BEFORE
        recomputing causal `ema_10` and scaling, ensuring 100% consistency between
        raw sensor channels and their `ema_10` counterparts.
        `delta_rul = pred_orig - pred_ablated` (negative => this sensor's drift
        pulled predicted RUL downward).
        """
        t0 = time.perf_counter()
        members = self._get_members(checkpoint_id)
        df_sorted = df_clean.sort_values("cycle").reset_index(drop=True)
        for _c in self.base_cols:
            df_sorted[_c] = df_sorted[_c].astype(np.float64)

        if baseline_mode == "initial_healthy":
            base_vals = self._healthy_baseline_values(df_sorted, n_init=5)
        elif baseline_mode == "training_mean":
            # Read exact training mean from the TCN-60 (or first member) saved scaler
            sc = members[-1]["scaler"]
            base_vals = {col: float(sc.mean_[i]) for i, col in enumerate(self.base_cols)}
        else:
            raise ValueError(f"Unsupported baseline_mode '{baseline_mode}'")

        dfs_batch: List[pd.DataFrame] = [df_sorted]
        for col in self.base_cols:
            df_mod = df_sorted.copy()
            df_mod[col] = base_vals[col]
            dfs_batch.append(df_mod)

        preds = self._predict_df_batch(dfs_batch, members)
        pred_orig = float(preds[0])

        rows: List[Dict[str, Any]] = []
        raw_abs_sensors = [abs(pred_orig - float(preds[i + 1])) for i, c in enumerate(self.base_cols) if c.startswith("sensor_")]
        total_abs_sensor = float(sum(raw_abs_sensors))

        for i, col in enumerate(self.base_cols):
            meta = self._feature_meta(col)
            pred_ab = float(preds[i + 1])
            delta = pred_orig - pred_ab
            rows.append({
                **meta,
                "baseline_value": round(base_vals[col], 4),
                "pred_when_ablated": round(pred_ab, 4),
                "attribution_signed": round(delta, 4),
                "attribution_abs": round(abs(delta), 4),
                "relative_share_pct": round(100.0 * abs(delta) / max(total_abs_sensor, 1e-9), 2) if meta["is_sensor"] else 0.0,
            })

        sensor_ranked = sorted([r for r in rows if r["is_sensor"]], key=lambda r: r["attribution_abs"], reverse=True)
        pct_sum = round(sum(r["relative_share_pct"] for r in sensor_ranked), 2)
        return {
            "method": "coupled_sensor_ablation",
            "checkpoint_id": checkpoint_id,
            "baseline_mode": baseline_mode,
            "current_cycle": int(df_sorted["cycle"].iloc[-1]),
            "pred_rul_input": round(pred_orig, 4),
            "percentage_sum_check": {
                "n_sensors": len(sensor_ranked),
                "sum_pct": pct_sum,
                "abs_error_from_100": round(abs(pct_sum - 100.0), 3) if total_abs_sensor > 1e-9 else 0.0,
                "valid": (abs(pct_sum - 100.0) <= 0.15) if total_abs_sensor > 1e-9 else True,
                "interpretation": "Share of sum(|ΔRUL|) across 15 active sensors — NOT physical fault probability.",
            },
            "sensor_rankings": sensor_ranked,
            "all_features": rows,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "disclaimer": XAI_DISCLAIMER,
        }

    # ── Method 3: Sliding Temporal Occlusion Analysis ────────────────────────

    def compute_temporal_occlusion(
        self,
        df_clean: pd.DataFrame,
        checkpoint_id: str = "fd001_ensemble_v2",
        block_size: int = 5,
        stride: int = 2,
    ) -> Dict[str, Any]:
        """
        Slide a contiguous occlusion window of `block_size` cycles across the
        active lookback window (last 60 cycles), replacing all active sensors in
        that window with the engine's initial healthy 5-cycle mean BEFORE
        recomputing causal `ema_10`. Measures `delta_rul = pred_orig - pred_occ`.
        """
        t0 = time.perf_counter()
        members = self._get_members(checkpoint_id)
        df_sorted = df_clean.sort_values("cycle").reset_index(drop=True)
        for _c in self.base_cols:
            df_sorted[_c] = df_sorted[_c].astype(np.float64)
        n_rows = len(df_sorted)
        max_w = max(m["window_size"] for m in members)
        base_vals = self._healthy_baseline_values(df_sorted, n_init=5)
        sensor_cols = [c for c in self.base_cols if c.startswith("sensor_")]

        win_start_row = max(0, n_rows - max_w)
        dfs_batch: List[pd.DataFrame] = [df_sorted]
        windows_meta: List[Dict[str, Any]] = []

        for s_row in range(win_start_row, n_rows, stride):
            e_row = min(n_rows, s_row + block_size)
            if e_row <= s_row:
                continue
            df_occ = df_sorted.copy()
            for col in sensor_cols:
                df_occ.loc[s_row : e_row - 1, col] = base_vals[col]
            dfs_batch.append(df_occ)
            c_start = int(df_sorted["cycle"].iloc[s_row])
            c_end = int(df_sorted["cycle"].iloc[e_row - 1])
            windows_meta.append({
                "start_cycle": c_start,
                "end_cycle": c_end,
                "mid_cycle": round(0.5 * (c_start + c_end), 1),
                "cycles_ago_mid": round(int(df_sorted["cycle"].iloc[-1]) - 0.5 * (c_start + c_end), 1),
            })

        preds = self._predict_df_batch(dfs_batch, members)
        pred_orig = float(preds[0])

        profile: List[Dict[str, Any]] = []
        for idx, wm in enumerate(windows_meta):
            p_occ = float(preds[idx + 1])
            delta = pred_orig - p_occ
            profile.append({
                **wm,
                "pred_when_occluded": round(p_occ, 4),
                "delta_rul_signed": round(delta, 4),
                "delta_rul_abs": round(abs(delta), 4),
            })

        # Summarize early vs middle vs recent sensitivity thirds
        n_p = len(profile)
        third = max(1, n_p // 3)
        early_mean = float(np.mean([p["delta_rul_abs"] for p in profile[:third]])) if profile else 0.0
        mid_mean = float(np.mean([p["delta_rul_abs"] for p in profile[third : 2 * third]])) if n_p >= 2 else 0.0
        recent_mean = float(np.mean([p["delta_rul_abs"] for p in profile[2 * third :]])) if n_p >= 3 else early_mean
        peak = max(profile, key=lambda p: p["delta_rul_abs"]) if profile else None

        return {
            "method": "temporal_occlusion",
            "checkpoint_id": checkpoint_id,
            "block_size": block_size,
            "stride": stride,
            "current_cycle": int(df_sorted["cycle"].iloc[-1]),
            "pred_rul_input": round(pred_orig, 4),
            "occlusion_profile": profile,
            "peak_sensitivity_window": peak,
            "regime_mean_abs_delta": {
                "early_window_third": round(early_mean, 4),
                "middle_window_third": round(mid_mean, 4),
                "recent_window_third": round(recent_mean, 4),
            },
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "disclaimer": XAI_DISCLAIMER,
        }

    # ── Method 4: Pipeline-Faithful Grouped Sensor KernelSHAP ────────────────

    def compute_grouped_shap(
        self,
        df_clean: pd.DataFrame,
        checkpoint_id: str = "fd001_ensemble_v2",
        nsamples: int = 128,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Evaluate grouped KernelSHAP over the 15 active FD001 sensors where each
        coalition toggles a sensor together with its causal `ema_10` channel
        (recomputed faithfully from raw telemetry before scaling).
        """
        import shap

        t0 = time.perf_counter()
        members = self._get_members(checkpoint_id)
        df_sorted = df_clean.sort_values("cycle").reset_index(drop=True)
        for _c in self.base_cols:
            df_sorted[_c] = df_sorted[_c].astype(np.float64)
        base_vals = self._healthy_baseline_values(df_sorted, n_init=5)
        active_sensors = [c for c in self.base_cols if c.startswith("sensor_")]
        n_players = len(active_sensors)

        def _predict_coalitions(Z: np.ndarray) -> np.ndarray:
            dfs = []
            for mask in Z:
                df_m = df_sorted.copy()
                for j, col in enumerate(active_sensors):
                    if mask[j] < 0.5:
                        df_m[col] = base_vals[col]
                dfs.append(df_m)
            return self._predict_df_batch(dfs, members)

        np.random.seed(seed)
        bg = np.zeros((1, n_players), dtype=np.float64)
        fg = np.ones((1, n_players), dtype=np.float64)
        explainer = shap.KernelExplainer(_predict_coalitions, bg)
        shap_vals = explainer.shap_values(fg, nsamples=nsamples, silent=True)
        sv = np.asarray(shap_vals, dtype=np.float64).reshape(-1)

        pred_base = float(_predict_coalitions(bg)[0])
        pred_input = float(_predict_coalitions(fg)[0])
        total_abs = float(np.sum(np.abs(sv)))

        rows: List[Dict[str, Any]] = []
        for j, col in enumerate(active_sensors):
            meta = self._feature_meta(col)
            v = float(sv[j])
            rows.append({
                **meta,
                "attribution_signed": round(v, 4),
                "attribution_abs": round(abs(v), 4),
                "relative_share_pct": round(100.0 * abs(v) / max(total_abs, 1e-9), 2),
            })

        sensor_ranked = sorted(rows, key=lambda r: r["attribution_abs"], reverse=True)
        return {
            "method": "grouped_kernel_shap",
            "checkpoint_id": checkpoint_id,
            "nsamples": nsamples,
            "current_cycle": int(df_sorted["cycle"].iloc[-1]),
            "pred_rul_input": round(pred_input, 4),
            "pred_rul_baseline": round(pred_base, 4),
            "sum_of_shap_values": round(float(sv.sum()), 4),
            "efficiency_abs_error": round(abs(float(sv.sum()) - (pred_input - pred_base)), 5),
            "sensor_rankings": sensor_ranked,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "disclaimer": XAI_DISCLAIMER,
        }

    # ── Stability Validation & Fast Production Summary ───────────────────────

    @staticmethod
    def _rank_vector(sensor_rankings: List[Dict[str, Any]], key: str = "attribution_abs") -> np.ndarray:
        by_s = {r["feature"]: float(r[key]) for r in sensor_rankings}
        return np.array([by_s.get(s, 0.0) for s in FD001_ACTIVE_SENSORS], dtype=np.float64)

    @staticmethod
    def _spearman_safe(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0
        rho, _ = spearmanr(a, b)
        return 0.0 if np.isnan(rho) else round(float(rho), 4)

    def validate_stability(
        self,
        df_clean: pd.DataFrame,
        checkpoint_id: str = "fd001_ensemble_v2",
        noise_trials: int = 4,
        noise_scale: float = 0.02,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Quantitatively validate stability of Integrated Gradients and Coupled
        Sensor Ablation:
          1. IG step-convergence stability (30 vs 50 vs 100 steps)
          2. Small Gaussian sensor-noise perturbation stability (mean Spearman rho
             & Top-5 Jaccard overlap across `noise_trials` perturbed copies)
          3. Completeness axiom verification
        """
        ig_30 = self.compute_integrated_gradients(df_clean, checkpoint_id=checkpoint_id, n_steps=30)
        ig_50 = self.compute_integrated_gradients(df_clean, checkpoint_id=checkpoint_id, n_steps=50)
        ig_100 = self.compute_integrated_gradients(df_clean, checkpoint_id=checkpoint_id, n_steps=100)
        ab_ref = self.compute_coupled_sensor_ablation(df_clean, checkpoint_id=checkpoint_id)

        v_ig30 = self._rank_vector(ig_30["sensor_rankings"])
        v_ig50 = self._rank_vector(ig_50["sensor_rankings"])
        v_ig100 = self._rank_vector(ig_100["sensor_rankings"])
        v_ab = self._rank_vector(ab_ref["sensor_rankings"])

        top5_ig_ref = {r["feature"] for r in ig_50["sensor_rankings"][:5]}
        top5_ab_ref = {r["feature"] for r in ab_ref["sensor_rankings"][:5]}

        # Sensor std from saved TCN-60 scaler for calibrated small noise
        members = self._get_members(checkpoint_id)
        sc = members[-1]["scaler"]
        rng = np.random.default_rng(seed)

        ig_noise_rhos, ig_noise_jacc = [], []
        ab_noise_rhos, ab_noise_jacc = [], []

        for _ in range(noise_trials):
            df_n = df_clean.copy()
            for idx, col in enumerate(self.base_cols):
                if col.startswith("sensor_"):
                    sigma = float(sc.scale_[idx]) * noise_scale
                    df_n[col] = df_n[col].values + rng.normal(0.0, sigma, size=len(df_n))
            ig_n = self.compute_integrated_gradients(df_n, checkpoint_id=checkpoint_id, n_steps=50)
            ab_n = self.compute_coupled_sensor_ablation(df_n, checkpoint_id=checkpoint_id)

            ig_noise_rhos.append(self._spearman_safe(v_ig50, self._rank_vector(ig_n["sensor_rankings"])))
            ab_noise_rhos.append(self._spearman_safe(v_ab, self._rank_vector(ab_n["sensor_rankings"])))

            t5_ig_n = {r["feature"] for r in ig_n["sensor_rankings"][:5]}
            t5_ab_n = {r["feature"] for r in ab_n["sensor_rankings"][:5]}
            ig_noise_jacc.append(len(top5_ig_ref & t5_ig_n) / max(1, len(top5_ig_ref | t5_ig_n)))
            ab_noise_jacc.append(len(top5_ab_ref & t5_ab_n) / max(1, len(top5_ab_ref | t5_ab_n)))

        return {
            "ig_step_convergence": {
                "rho_30_vs_50": self._spearman_safe(v_ig30, v_ig50),
                "rho_50_vs_100": self._spearman_safe(v_ig50, v_ig100),
                "completeness_abs_err_50": ig_50["completeness_abs_error"],
                "completeness_rel_err_50": ig_50["completeness_rel_error"],
            },
            "noise_perturbation_stability": {
                "noise_scale_std_frac": noise_scale,
                "n_trials": noise_trials,
                "ig_mean_spearman_rho": round(float(np.mean(ig_noise_rhos)), 4),
                "ig_mean_top5_jaccard": round(float(np.mean(ig_noise_jacc)), 4),
                "ablation_mean_spearman_rho": round(float(np.mean(ab_noise_rhos)), 4),
                "ablation_mean_top5_jaccard": round(float(np.mean(ab_noise_jacc)), 4),
            },
            "ig_vs_coupled_ablation_spearman_rho": self._spearman_safe(v_ig50, v_ab),
        }

    def evaluate_baseline_sensitivity(
        self,
        df_clean: pd.DataFrame,
        checkpoint_id: str = "fd001_ensemble_v2",
        n_steps: int = 50,
    ) -> Dict[str, Any]:
        """
        Quantify sensitivity of both Integrated Gradients and Coupled Sensor-Wise
        Ablation to baseline selection: `initial_healthy` (engine's own first 5 cycles)
        vs. `training_mean` (FD001 saved training scaler mean / standardized zero).
        """
        ig_init = self.compute_integrated_gradients(df_clean, checkpoint_id=checkpoint_id, baseline_mode="initial_healthy", n_steps=n_steps)
        ig_mean = self.compute_integrated_gradients(df_clean, checkpoint_id=checkpoint_id, baseline_mode="training_mean", n_steps=n_steps)
        ab_init = self.compute_coupled_sensor_ablation(df_clean, checkpoint_id=checkpoint_id, baseline_mode="initial_healthy")
        ab_mean = self.compute_coupled_sensor_ablation(df_clean, checkpoint_id=checkpoint_id, baseline_mode="training_mean")

        v_ig_i = self._rank_vector(ig_init["sensor_rankings"])
        v_ig_m = self._rank_vector(ig_mean["sensor_rankings"])
        v_ab_i = self._rank_vector(ab_init["sensor_rankings"])
        v_ab_m = self._rank_vector(ab_mean["sensor_rankings"])

        t5_ig_i = {r["feature"] for r in ig_init["sensor_rankings"][:5]}
        t5_ig_m = {r["feature"] for r in ig_mean["sensor_rankings"][:5]}
        t5_ab_i = {r["feature"] for r in ab_init["sensor_rankings"][:5]}
        t5_ab_m = {r["feature"] for r in ab_mean["sensor_rankings"][:5]}

        return {
            "ig_baseline_spearman_rho": self._spearman_safe(v_ig_i, v_ig_m),
            "ig_baseline_top5_jaccard": round(len(t5_ig_i & t5_ig_m) / max(1, len(t5_ig_i | t5_ig_m)), 4),
            "ablation_baseline_spearman_rho": self._spearman_safe(v_ab_i, v_ab_m),
            "ablation_baseline_top5_jaccard": round(len(t5_ab_i & t5_ab_m) / max(1, len(t5_ab_i | t5_ab_m)), 4),
            "ablation_vs_ig_rho_initial_healthy": self._spearman_safe(v_ab_i, v_ig_i),
            "ablation_vs_ig_rho_training_mean": self._spearman_safe(v_ab_m, v_ig_m),
            "percentage_checks_all_valid": all([
                ig_init["percentage_sum_check"]["valid"],
                ig_mean["percentage_sum_check"]["valid"],
                ab_init["percentage_sum_check"]["valid"],
                ab_mean["percentage_sum_check"]["valid"],
            ]),
            "ig_init_pct_sum": ig_init["percentage_sum_check"]["sum_pct"],
            "ab_init_pct_sum": ab_init["percentage_sum_check"]["sum_pct"],
            "ig_mean_pct_sum": ig_mean["percentage_sum_check"]["sum_pct"],
            "ab_mean_pct_sum": ab_mean["percentage_sum_check"]["sum_pct"],
        }

    def compute_fast_engine_attribution(
        self,
        df_clean: pd.DataFrame,
        checkpoint_id: str = "fd001_ensemble_v2",
        sensor_trends: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Fast (~60–110 ms), real, pipeline-faithful XAI summary suitable for
        attaching to saved EngineContext metadata so Gemini can report real
        Category #3 ("Model-Derived Feature Importance") honestly alongside
        raw statistical drift without ever fabricating scores.
        """
        ab = self.compute_coupled_sensor_ablation(df_clean, checkpoint_id=checkpoint_id, baseline_mode="initial_healthy")
        ig = self.compute_integrated_gradients(df_clean, checkpoint_id=checkpoint_id, baseline_mode="initial_healthy", n_steps=30)
        occ = self.compute_temporal_occlusion(df_clean, checkpoint_id=checkpoint_id, block_size=6, stride=6)

        v_ab = self._rank_vector(ab["sensor_rankings"])
        v_ig = self._rank_vector(ig["sensor_rankings"])
        agreement_rho = self._spearman_safe(v_ab, v_ig)

        # Explicitly compare #1 statistical drift sensor vs #1 TCN XAI sensor
        top_drift_sensor = sensor_trends[0]["sensor"] if sensor_trends else None
        top_xai_sensor = ab["sensor_rankings"][0]["feature"] if ab["sensor_rankings"] else None
        drift_vs_xai_rho = None
        if sensor_trends:
            drift_map = {t["sensor"]: abs(float(t.get("z_drift", 0.0))) for t in sensor_trends}
            v_drift = np.array([drift_map.get(s, 0.0) for s in FD001_ACTIVE_SENSORS], dtype=np.float64)
            drift_vs_xai_rho = self._spearman_safe(v_ab, v_drift)

        return {
            "primary_method": "coupled_sensor_ablation",
            "cross_check_method": "integrated_gradients_30steps",
            "checkpoint_id": checkpoint_id,
            "baseline": "engine_initial_5cycle_healthy_mean",
            "top_sensors_ablation": ab["sensor_rankings"][:5],
            "top_sensors_ig": ig["sensor_rankings"][:5],
            "ig_completeness_abs_error": ig["completeness_abs_error"],
            "ablation_vs_ig_spearman_rho": agreement_rho,
            "top_drift_sensor": top_drift_sensor,
            "top_xai_sensor": top_xai_sensor,
            "top_drift_matches_top_xai": (top_drift_sensor == top_xai_sensor) if (top_drift_sensor and top_xai_sensor) else None,
            "drift_vs_xai_spearman_rho": drift_vs_xai_rho,
            "temporal_sensitivity": occ["regime_mean_abs_delta"],
            "peak_temporal_window": occ["peak_sensitivity_window"],
            "total_latency_ms": round(ab["latency_ms"] + ig["latency_ms"] + occ["latency_ms"], 2),
            "disclaimer": XAI_DISCLAIMER,
        }
